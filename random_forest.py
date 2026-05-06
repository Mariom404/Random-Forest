import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.colors as mcolors
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

from decision_tree import DecisionTreeClassifier

# colours_____________________________________________________________________________

deep     = "#0a1628"
navy     = "#0d2444"
ocean    = "#0e4d8a"
wave     = "#1a7fc4"
foam     = "#5bc4e8"
aqua     = "#7ee8fa"
gold     = "#e8c46a"
offwhite = "#e8f4f8"
danger   = "#e05454"
success  = "#4ecdc4"


# random forest_____________________________________________________________________________

class RandomForest:

    def __init__(self,n_trees=100,max_depth=None,min_samples_split=2,criterion="gini",max_features="sqrt",oob_score=True,seed=42,):
        self.n_trees=n_trees
        self.max_depth=max_depth
        self.min_samples_split=min_samples_split
        self.criterion=criterion
        self.max_features=max_features
        self.oob_score=oob_score
        self.seed=seed

        self.trees=[]
        self.oob_accuracy = None
        self.importances = None
        self.classes = None
        self.n_features = None

    def fit(self, features, labels):
        n_passengers, n_features = features.shape
        self.n_features = n_features
        self.classes = np.unique(labels)
        rng=np.random.default_rng(self.seed)

        # how many features to consider at each split
        if self.max_features == "sqrt":
            n_try = max(1, int(np.sqrt(n_features)))
        elif self.max_features == "log2":
            n_try = max(1, int(np.log2(n_features)))
        elif isinstance(self.max_features, int):
            n_try = self.max_features
        else:
            n_try = n_features

        self.trees = []
        oob_votes  = np.full((n_passengers, len(self.classes)), 0.0)
        oob_counts = np.zeros(n_passengers, dtype=int)

        for _ in range(self.n_trees):
            tree_seed = int(rng.integers(0, 1000000))

            # bagging: bootstrap sample + track left-out rows
            bag = rng.choice(n_passengers, size=n_passengers, replace=True)
            oob = np.array(list(set(range(n_passengers)) - set(bag)))

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                criterion=self.criterion,
                max_features=n_try,
                random_state=tree_seed,
            )
            tree.fit(features[bag], labels[bag])
            self.trees.append(tree)

            # accumulate oob predictions for rows this tree never saw
            if self.oob_score and len(oob) > 0:
                proba = tree.predict_proba(features[oob])
                for j, idx in enumerate(oob):
                    for ci, c in enumerate(tree.classes_):
                        gi = np.where(self.classes == c)[0][0]
                        oob_votes[idx, gi] += proba[j, ci]
                    oob_counts[idx] += 1

        if self.oob_score:
            mask = oob_counts > 0
            predicted = self.classes[np.argmax(oob_votes[mask], axis=1)]
            self.oob_accuracy = float(np.mean(predicted == labels[mask]))

        # average importances across trees
        fi = np.zeros(n_features)
        for tree in self.trees:
            fi += tree.feature_importances_
        self.importances = fi / self.n_trees

        return self

    def predict(self, features):
        all_votes = np.array([tree.predict(features) for tree in self.trees])
        result = []
        for col in all_votes.T:
            counts = Counter(col.tolist())
            result.append(max(counts, key=counts.get))
        return np.array(result)

    def predict_proba(self, features):
        avg = np.zeros((len(features), len(self.classes)))
        for tree in self.trees:
            proba = tree.predict_proba(features)
            for ci, c in enumerate(tree.classes_):
                gi = np.where(self.classes == c)[0][0]
                avg[:, gi] += proba[:, ci]
        avg /= self.n_trees
        return avg


# data_____________________________________________________________________________

@st.cache_data(show_spinner=False)
def load_data():
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    return pd.read_csv(url)


@st.cache_data(show_spinner=False)
def preprocess(df):
    df = df.copy()
    df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], inplace=True)

    total_missing = int(df.isnull().sum().sum())

    df["Sex"] = (df["Sex"] == "male").astype(int)
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(0, inplace=True)
    df["Fare"].fillna(df["Fare"].median(), inplace=True)
    df.dropna(subset=["Survived"], inplace=True)

    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    feature_data = df[features].values.astype(float)
    survival = df["Survived"].values.astype(int)
    return df, feature_data, survival, features, total_missing


@st.cache_resource(show_spinner=False)
def train_model(n_trees, max_depth, criterion, _feature_data, _survival):
    from sklearn.model_selection import train_test_split
    features_train, features_test, labels_train, labels_test = train_test_split(_feature_data, _survival, test_size=0.2, random_state=42)

    model = RandomForest(
        n_trees=n_trees,
        max_depth=max_depth if max_depth > 0 else None,
        criterion=criterion,
        oob_score=True,
        seed=42,
    )
    model.fit(features_train, labels_train)
    predictions = model.predict(features_test)
    accuracy    = float(np.mean(predictions == labels_test))

    cm = np.zeros((2, 2), dtype=int)
    for true, pred in zip(labels_test, predictions):
        cm[int(true), int(pred)] += 1

    return model, features_train, features_test, labels_train, labels_test, predictions, accuracy, cm


# plots_____________________________________________________________________________

def base_fig(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(navy)
    ax.set_facecolor(deep)
    for spine in ax.spines.values():
        spine.set_edgecolor(wave)
    ax.tick_params(colors=foam, labelsize=9)
    ax.xaxis.label.set_color(foam)
    ax.yaxis.label.set_color(foam)
    return fig, ax


def draw_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    fig.patch.set_facecolor(navy)
    ax.set_facecolor(navy)
    ax.axis("off")

    cell_colors = [[deep, "#5a1a2a"], ["#1a3a2a", success]]
    labels = [["TN", "FP"], ["FN", "TP"]]

    for i in range(2):
        for j in range(2):
            rect = FancyBboxPatch(
                (j * 0.5 + 0.03, (1 - i) * 0.5 - 0.44), 0.44, 0.42,
                boxstyle="round,pad=0.02",
                facecolor=cell_colors[i][j], edgecolor=wave, linewidth=1.5,
            )
            ax.add_patch(rect)
            ax.text(j * 0.5 + 0.25, (1 - i) * 0.5 - 0.23,
                    str(cm[i][j]), ha="center", va="center",
                    fontsize=22, fontweight="bold", color=offwhite)
            ax.text(j * 0.5 + 0.25, (1 - i) * 0.5 - 0.38,
                    labels[i][j], ha="center", va="center", fontsize=9, color=foam)

    for j, lbl in enumerate(["Pred: Died", "Pred: Survived"]):
        ax.text(j * 0.5 + 0.25, 0.63, lbl, ha="center",
                fontsize=9, color=aqua, fontweight="bold")
    for i, lbl in enumerate(["Died (0)", "Survived (1)"]):
        ax.text(-0.09, (1 - i) * 0.5 - 0.23, lbl, ha="center",
                fontsize=9, color=aqua, fontweight="bold", rotation=90)

    ax.set_xlim(-0.15, 1.05)
    ax.set_ylim(-0.5, 0.72)
    ax.set_title("Confusion Matrix", color=gold, fontsize=13, fontweight="bold", pad=8)
    fig.tight_layout()
    return fig


def draw_feature_importance(importances, feature_names):
    fig, ax = base_fig(6, 4)
    order = np.argsort(importances)
    colors = [gold if i == order[-1] else wave for i in order]

    bars = ax.barh(
        [feature_names[i] for i in order], importances[order],
        color=colors, edgecolor=deep, linewidth=1.2, height=0.55,
    )
    for bar, val in zip(bars, importances[order]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8, color=gold, fontweight="bold")

    ax.set_xlim(0, max(importances) * 1.25)
    ax.set_title("Feature Importance", color=gold, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def draw_correlation_heatmap(df, feature_names):
    cols = feature_names + ["Survived"]
    corr = df[cols].corr()
    n = len(cols)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(navy)
    ax.set_facecolor(navy)

    cmap = mcolors.LinearSegmentedColormap.from_list("ocean", [danger, deep, ocean, foam, aqua])
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=9, color=foam)
    ax.set_yticklabels(cols, fontsize=9, color=foam)

    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=7.5, color=offwhite if abs(v) > 0.3 else foam)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=foam, labelcolor=foam)
    for spine in ax.spines.values():
        spine.set_edgecolor(wave)
    ax.set_title("Feature Correlation Heatmap", color=gold, fontsize=13, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def draw_oob_curve(features_train, labels_train, max_n, criterion, max_depth):
    steps  = list(range(5, max_n + 1, max(1, max_n // 20)))
    scores = []
    for n in steps:
        m = RandomForest(
            n_trees=n,
            max_depth=max_depth if max_depth > 0 else None,
            criterion=criterion,
            oob_score=True,
            seed=42,
        )
        m.fit(features_train, labels_train)
        scores.append(m.oob_accuracy * 100)

    fig, ax = base_fig(9, 3.5)
    ax.plot(steps, scores, color=foam, lw=2.2, marker="o", markersize=5,
            markerfacecolor=deep, markeredgecolor=foam)
    ax.fill_between(steps, scores, alpha=0.15, color=wave)
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("OOB accuracy (%)")
    ax.set_title("OOB Accuracy vs Number of Trees", color=gold, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def draw_depth_curve(features_train, features_test, labels_train, labels_test, criterion, current_depth):
    depths = list(range(1, 16))
    scores = []
    for d in depths:
        m = RandomForest(n_trees=30, max_depth=d, criterion=criterion, oob_score=False, seed=42)
        m.fit(features_train, labels_train)
        scores.append(np.mean(m.predict(features_test) == labels_test) * 100)

    fig, ax = base_fig(6, 4)
    ax.plot(depths, scores, color=foam, lw=2.2, marker="o", markersize=5,
            markerfacecolor=deep, markeredgecolor=foam)
    ax.axvline(current_depth if current_depth > 0 else int(np.argmax(scores)) + 1,
               color=gold, ls="--", lw=1.5, label="current depth")
    ax.fill_between(depths, scores, alpha=0.12, color=wave)
    ax.set_xlabel("Max depth")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("How Depth Affects Accuracy", color=gold, fontsize=12, fontweight="bold")
    ax.legend(labelcolor=offwhite, facecolor=navy, edgecolor=wave)
    fig.tight_layout()
    return fig


def draw_survival_charts(df):
    data = df.copy()
    data["Sex"] = data["Sex"].map({0: "Female", 1: "Male"})
    data["Embarked"] = data["Embarked"].map({0: "Southampton", 1: "Cherbourg", 2: "Queenstown"})
    data["Age group"] = pd.cut(data["Age"], bins=[0, 12, 17, 60, 200],
        labels=["Child\n(0-12)", "Teen\n(13-17)", "Adult\n(18-60)", "Senior\n(61+)"]
    )
    data["Fare range"] = pd.cut(data["Fare"], bins=[0, 15, 31, 100, 10000],
        labels=["Budget\n(0-15)", "Mid\n(15-31)", "High\n(31-100)", "Luxury\n(100+)"]
    )

    charts = [
        ("By sex","Sex",None),
        ("By ticket class","Pclass",["1st", "2nd", "3rd"]),
        ("By port of embarkation","Embarked",None),
        ("By age group","Age group",None),
        ("By siblings / spouses","SibSp",None),
        ("By parents / children","Parch",None),
        ("By fare range","Fare range",None),
    ]

    ncols = 4
    nrows = int(np.ceil(len(charts) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))
    fig.patch.set_facecolor(navy)
    flat = axes.flatten()

    for ax, (title, col, custom_labels) in zip(flat, charts):
        ax.set_facecolor(deep)
        for spine in ax.spines.values():
            spine.set_edgecolor(wave)

        grouped = data.groupby([col, "Survived"]).size().unstack(fill_value=0)
        for c in [0, 1]:
            if c not in grouped.columns:
                grouped[c] = 0

        x = np.arange(len(grouped))
        w = 0.35
        ax.bar(x - w/2, grouped[0], width=w, color=danger, edgecolor=deep, linewidth=0.8, label="Died")
        ax.bar(x + w/2, grouped[1], width=w, color=success, edgecolor=deep, linewidth=0.8, label="Survived")

        xlabels = custom_labels if custom_labels else [str(v) for v in grouped.index]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels[:len(grouped)], color=foam, fontsize=8)
        ax.tick_params(colors=foam, labelsize=8)
        ax.set_title(title, color=gold, fontweight="bold", fontsize=10, pad=6)
        ax.legend(fontsize=7, labelcolor=offwhite, facecolor=navy, edgecolor=wave)

    for ax in flat[len(charts):]:
        ax.set_visible(False)

    fig.tight_layout(pad=2.0)
    return fig


# page config and css___________________________________________________________________

st.set_page_config(page_title="Titanic Random Forest",page_icon=None,layout="wide",initial_sidebar_state="expanded",)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;700&family=Raleway:wght@300;400;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'Raleway', sans-serif;
    color: {offwhite};
}}
.stApp {{
    background: linear-gradient(160deg, {deep} 0%, {navy} 60%, #0a2a50 100%);
}}
#MainMenu, footer, header {{ visibility: hidden; }}

.hero {{
    background: linear-gradient(120deg, {ocean} 0%, {navy} 70%, {deep} 100%);
    border: 1px solid {wave};
    border-radius: 20px;
    padding: 2.4rem 3rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 8px 40px rgba(10,22,40,0.7);
}}
.hero h1 {{
    font-family: 'Cinzel', serif;
    color: {gold};
    font-size: 2.5rem;
    margin: 0 0 0.4rem 0;
    letter-spacing: 0.04em;
    text-shadow: 0 2px 12px rgba(0,0,0,0.5);
}}
.hero p {{ color: {foam}; font-size: 1rem; margin: 0; font-weight: 300; }}

.metric-row {{ display:flex; gap:0.9rem; margin-bottom:1.6rem; flex-wrap:wrap; }}
.metric-card {{
    background: linear-gradient(135deg, {navy}, {deep});
    border: 1px solid {wave};
    border-radius: 16px;
    padding: 1rem 1.4rem;
    flex: 1; min-width: 120px;
    text-align: center;
    box-shadow: 0 4px 16px rgba(0,0,0,0.4);
}}
.metric-card .val {{
    font-family: 'Cinzel', serif;
    font-size: 1.9rem; font-weight: 700;
    color: {gold};
}}
.metric-card .lbl {{
    font-size: 0.72rem; color: {foam};
    letter-spacing: 0.05em; margin-top: 0.2rem;
}}

.sec-title {{
    font-family: 'Cinzel', serif;
    font-size: 1.3rem; color: {gold};
    margin: 1.4rem 0 0.7rem 0;
    border-bottom: 1px solid {ocean};
    padding-bottom: 0.3rem;
}}

.sea-box {{
    background: rgba(13,36,68,0.85);
    border: 1px solid {ocean};
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.9rem;
    color: {foam};
    line-height: 1.7;
}}

.pred-survived {{
    background: linear-gradient(135deg,rgba(78,205,196,0.18),rgba(78,205,196,0.08));
    border: 2px solid {success};
    border-radius: 16px; padding: 1.5rem;
    text-align: center; margin-top: 1rem;
}}
.pred-died {{
    background: linear-gradient(135deg,rgba(224,84,84,0.18),rgba(224,84,84,0.08));
    border: 2px solid {danger};
    border-radius: 16px; padding: 1.5rem;
    text-align: center; margin-top: 1rem;
}}
.pred-emoji {{ font-size: 3.2rem; }}
.pred-label {{
    font-family: 'Cinzel', serif;
    font-size: 1.5rem; font-weight: 700;
    margin: 0.3rem 0 0.2rem 0;
}}
.pred-prob {{ font-size: 0.9rem; color: {foam}; }}

[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {navy} 0%, {deep} 100%);
    border-right: 1px solid {ocean};
    min-width: 280px !important;
    max-width: 320px !important;
    transform: none !important;
    visibility: visible !important;
    display: block !important;
}}
[data-testid="stSidebar"] label {{
    color: {aqua} !important;
    font-weight: 600;
    font-size: 0.9rem;
}}
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"],
button[data-testid="stSidebarCollapseButton"],
section[data-testid="stSidebar"] > div:first-child > div > button {{
    display: none !important;
}}

.stButton > button {{
    background: linear-gradient(135deg, {ocean}, {wave}) !important;
    color: {offwhite} !important;
    border: 1px solid {foam} !important;
    border-radius: 50px !important;
    padding: 0.5rem 1.8rem !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(0,0,0,0.4) !important;
}}
.stButton > button:hover {{
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5) !important;
}}

.stTabs [data-baseweb="tab-list"] {{
    background: transparent;
    border-bottom: 2px solid {ocean};
    gap: 0.5rem;
    padding-bottom: 0;
}}
.stTabs [data-baseweb="tab"] {{
    background: {navy} !important;
    border: 1px solid {ocean} !important;
    border-radius: 10px 10px 0 0 !important;
    color: {foam} !important;
    font-weight: 600;
    padding: 0.5rem 1.2rem !important;
    margin-bottom: -2px;
}}
.stTabs [data-baseweb="tab"]:hover {{
    background: {ocean} !important;
    color: {offwhite} !important;
}}
.stTabs [aria-selected="true"] {{
    background: linear-gradient(180deg, {ocean}, {wave}) !important;
    color: {offwhite} !important;
    border-color: {wave} !important;
    border-bottom-color: transparent !important;
}}
</style>
""", unsafe_allow_html=True)


# sidebar_____________________________________________________________________________

with st.sidebar:
    st.markdown("## Controls")
    st.markdown("---")
    st.markdown("### Forest settings")
    n_trees = st.slider("Number of trees", 10, 200, 50, step=10)
    max_depth = st.slider("Max tree depth (0 = unlimited)", 0, 15, 5)
    criterion = st.selectbox("Split criterion", ["gini", "entropy"])

    st.markdown("---")
    st.markdown("### Predict a passenger")
    p_class = st.selectbox("Ticket class", [1, 2, 3], index=2)
    p_sex = st.selectbox("Sex", ["female", "male"])
    p_age = st.slider("Age", 1, 80, 28)
    p_siblings = st.number_input("Siblings / spouses aboard", 0, 8, 0)
    p_parents = st.number_input("Parents / children aboard", 0, 6, 0)
    p_fare = st.number_input("Fare paid (£)", 0.0, 600.0, 32.0, step=1.0)
    p_port = st.selectbox("Port of embarkation", ["S", "C", "Q"])
    predict_btn = st.button("Predict survival", width="stretch")


# load and train________________________________________________________________

with st.spinner("Loading data..."):
    raw_df = load_data()

with st.spinner("Preprocessing..."):
    df, feature_data, survival, feature_names, total_missing = preprocess(raw_df)

with st.spinner(f"Growing {n_trees} trees..."):
    model, features_train, features_test, labels_train, labels_test, predictions, accuracy, conf_matrix = train_model(
        n_trees, max_depth, criterion, feature_data, survival
    )


# hero and metrics_____________________________________________________________________________

st.markdown(f"""
<div class="hero">
  <h1>Titanic Random Forest</h1>
  <p>
    Random Forest &nbsp;·&nbsp;
    {n_trees} trees &nbsp;·&nbsp;
    criterion: <strong>{criterion}</strong> &nbsp;·&nbsp;
    depth: <strong>{'unlimited' if max_depth == 0 else max_depth}</strong>
  </p>
</div>
""", unsafe_allow_html=True)

oob_label = f"{model.oob_accuracy * 100:.1f}%" if model.oob_accuracy else "n/a"
st.markdown(f"""
<div class="metric-row">
  <div class="metric-card"><div class="val">{len(df)}</div><div class="lbl">Passengers</div></div>
  <div class="metric-card"><div class="val">{int(survival.sum())}</div><div class="lbl">Survived</div></div>
  <div class="metric-card"><div class="val">{len(survival) - int(survival.sum())}</div><div class="lbl">Perished</div></div>
  <div class="metric-card"><div class="val">{accuracy * 100:.1f}%</div><div class="lbl">Test accuracy</div></div>
  <div class="metric-card"><div class="val">{oob_label}</div><div class="lbl">OOB accuracy</div></div>
  <div class="metric-card"><div class="val">{n_trees}</div><div class="lbl">Trees</div></div>
  <div class="metric-card"><div class="val">{total_missing}</div><div class="lbl">Values imputed</div></div>
</div>
""", unsafe_allow_html=True)

# prediction result
if predict_btn:
    sex_enc = 1 if p_sex == "male" else 0
    port_enc = {"S": 0, "C": 1, "Q": 2}[p_port]
    passenger = np.array([[p_class, sex_enc, p_age, p_siblings, p_parents, p_fare, port_enc]])

    pred = model.predict(passenger)[0]
    proba = model.predict_proba(passenger)[0]
    surv_prob = proba[np.where(model.classes == 1)[0][0]] * 100

    if pred == 1:
        st.markdown(f"""
        <div class="pred-survived">
          <div class="pred-emoji">&#x1F6DF;</div>
          <div class="pred-label" style="color:{success};">Your passenger survived!</div>
          <div class="pred-prob">Survival probability: <strong>{surv_prob:.1f}%</strong>
          &nbsp;·&nbsp; {n_trees} trees voted</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="pred-died">
          <div class="pred-emoji">&#x1F30A;</div>
          <div class="pred-label" style="color:{danger};">Your passenger did not survive.</div>
          <div class="pred-prob">Survival probability: <strong>{surv_prob:.1f}%</strong>
          &nbsp;·&nbsp; {n_trees} trees voted</div>
        </div>""", unsafe_allow_html=True)


# tabs_____________________________________________________________________________

tab1, tab2, tab3, tab4 = st.tabs([
    "Forest overview",
    "Model performance",
    "Correlations",
    "Dataset explorer",
])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="sec-title">Feature importance</div>', unsafe_allow_html=True)
        st.pyplot(draw_feature_importance(model.importances, feature_names), width="stretch")
    with col2:
        st.markdown('<div class="sec-title">OOB accuracy vs trees</div>', unsafe_allow_html=True)
        st.pyplot(draw_oob_curve(features_train, labels_train, n_trees, criterion, max_depth), width="stretch")

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="sec-title">Confusion matrix</div>', unsafe_allow_html=True)
        st.pyplot(draw_confusion_matrix(conf_matrix), width="stretch")

        tn, fp, fn, tp = conf_matrix.ravel()
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

        st.markdown(f"""
        <div class="sea-box">
          <b>Precision:</b> {precision:.3f} &nbsp;·&nbsp;
          <b>Recall:</b> {recall:.3f} &nbsp;·&nbsp;
          <b>F1:</b> {f1:.3f}<br>
          <b>Test accuracy:</b> {accuracy * 100:.1f}% &nbsp;·&nbsp;
          <b>OOB accuracy:</b> {model.oob_accuracy * 100:.1f}%
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="sec-title">Depth vs accuracy</div>', unsafe_allow_html=True)
        st.pyplot(draw_depth_curve(features_train, features_test, labels_train, labels_test, criterion, max_depth), width="stretch")

with tab3:
    st.markdown('<div class="sec-title">Feature correlation heatmap</div>', unsafe_allow_html=True)
    st.pyplot(draw_correlation_heatmap(df, feature_names), width="stretch")

with tab4:
    st.markdown('<div class="sec-title">Survival breakdown</div>', unsafe_allow_html=True)
    st.pyplot(draw_survival_charts(df), width="stretch")

    st.markdown('<div class="sec-title">Raw data (first 100 rows)</div>', unsafe_allow_html=True)
    cols_to_show = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    styled = raw_df[cols_to_show].head(100).style.map(
        lambda v: f"background-color:{success};color:{deep}" if v == 1
             else f"background-color:{danger};color:{offwhite}" if v == 0
             else "",
        subset=["Survived"]
    )
    st.dataframe(styled, width="stretch", height=340)