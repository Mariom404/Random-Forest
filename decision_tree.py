import numpy as np

# impurity measures___________________________________________________________

def gini(labels):
    if len(labels) == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / len(labels)
    return 1.0 - float(np.sum(probs ** 2))

def entropy(labels):
    if len(labels) == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / len(labels)
    probs = probs[probs > 0]  # avoid log(0)
    return float(-np.sum(probs * np.log2(probs)))

def impurity_score(labels, criterion="gini"):
    return gini(labels) if criterion == "gini" else entropy(labels)

# node________________________________________________________________________

class Node:

    def __init__(self):
        # split info (only filled if this is a decision node, not a leaf)
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.gain = 0.0

        # leaf info
        self.is_leaf = False
        self.prediction = None
        self.probs = {}
        self.n_samples = 0

# decision tree_______________________________________________________________

class DecisionTreeClassifier:
    # max_features limits how many features are considered at each split
    # the random forest uses this to inject randomness across trees

    def __init__(self,max_depth=None,min_samples_split=2,criterion="gini",max_features=None,random_state=None,):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.max_features = max_features
        self.rng = np.random.default_rng(random_state)

        self.root = None
        self.classes_ = None
        self.n_features_ = None
        self._importances = None

    def fit(self, features, labels):
        self.n_features_ = features.shape[1]
        self.classes_ = np.unique(labels)
        self._importances = np.zeros(self.n_features_)

        self.root = self.build(features, labels, depth=0)

        # normalise so importances sum to 1
        total = self._importances.sum()
        if total > 0:
            self._importances /= total
        return self

    def predict(self, features):
        return np.array([self.walk(row, self.root) for row in features])

    def predict_proba(self, features):
        rows = []
        for row in features:
            leaf = self.find_leaf(row, self.root)
            rows.append([leaf.probs.get(c, 0.0) for c in self.classes_])
        return np.array(rows)

    @property
    def feature_importances_(self):
        return self._importances

    def get_depth(self):
        return self.tree_depth(self.root)

    def get_n_leaves(self):
        return self.count_leaves(self.root)

    # building the tree_______________________________________________________

    def build(self, features, labels, depth):
        node = Node()
        node.n_samples = len(labels)

        # stop early if we hit a limit or the node is already pure
        if (
            len(labels) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
            or len(np.unique(labels)) == 1
        ):
            return self.make_leaf(node, labels)

        split = self.find_best_split(features, labels)
        if split is None:
            return self.make_leaf(node, labels)

        feat, thresh, gain = split
        goes_left = features[:, feat] <= thresh

        node.feature = feat
        node.threshold = thresh
        node.gain = gain
        self._importances[feat] += gain * len(labels)  # weighted by node size

        node.left = self.build(features[goes_left],  labels[goes_left],  depth + 1)
        node.right = self.build(features[~goes_left], labels[~goes_left], depth + 1)
        return node

    def make_leaf(self, node, labels):
        node.is_leaf = True
        classes, counts = np.unique(labels, return_counts=True)
        node.prediction = int(classes[np.argmax(counts)])
        node.probs = {int(c): cnt / len(labels) for c, cnt in zip(classes, counts)}
        return node

    def find_best_split(self, features, labels):
        n_passengers, n_features = features.shape
        current_score = impurity_score(labels, self.criterion)

        # only consider a random subset of features if max_features is set
        n_try = min(self.max_features or n_features, n_features)
        candidates = self.rng.choice(n_features, size=n_try, replace=False)

        best_gain = -np.inf
        best_feat = None
        best_thresh = None

        for feat in candidates:
            values = features[:, feat]
            split_points = np.unique(values)
            if len(split_points) == 1:
                continue

            # try midpoints between each pair of adjacent values
            split_points = (split_points[:-1] + split_points[1:]) / 2

            for thresh in split_points:
                left_labels = labels[values <= thresh]
                right_labels = labels[values >  thresh]

                if len(left_labels) == 0 or len(right_labels) == 0:
                    continue

                gain = current_score - (
                    len(left_labels) / n_passengers * impurity_score(left_labels,  self.criterion) +
                    len(right_labels) / n_passengers * impurity_score(right_labels, self.criterion)
                )

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh

        if best_feat is None or best_gain <= 0:
            return None
        return best_feat, best_thresh, best_gain

    # traversal _______________________________________________________________

    def walk(self, passenger, node):
        if node.is_leaf:
            return node.prediction
        if passenger[node.feature] <= node.threshold:
            return self.walk(passenger, node.left)
        return self.walk(passenger, node.right)

    def find_leaf(self, passenger, node):
        if node.is_leaf:
            return node
        if passenger[node.feature] <= node.threshold:
            return self.find_leaf(passenger, node.left)
        return self.find_leaf(passenger, node.right)

    # utility_________________________________________________________________

    def tree_depth(self, node):
        if node is None or node.is_leaf:
            return 0
        return 1 + max(self.tree_depth(node.left), self.tree_depth(node.right))

    def count_leaves(self, node):
        if node is None:
            return 0
        if node.is_leaf:
            return 1
        return self.count_leaves(node.left) + self.count_leaves(node.right)