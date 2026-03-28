# ============================================================
# AI-Powered Fake News Detector - Streamlit Web App
# Run: streamlit run app.py
# ============================================================

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f1a; }
    .block-container { padding-top: 2rem; }
    .title-text {
        font-size: 2.5rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #00c6ff, #0072ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .result-real {
        background: linear-gradient(135deg, #1a472a, #2d6a4f);
        border-left: 5px solid #52b788;
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        font-size: 1.4rem;
        font-weight: 700;
        color: #b7e4c7;
        margin-top: 1rem;
    }
    .result-fake {
        background: linear-gradient(135deg, #4a0e0e, #7b2d2d);
        border-left: 5px solid #e63946;
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        font-size: 1.4rem;
        font-weight: 700;
        color: #ffb3b3;
        margin-top: 1rem;
    }
    .metric-card {
        background: #1a1a2e;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #333;
    }
    .stButton > button {
        background: linear-gradient(90deg, #0072ff, #00c6ff);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #00c6ff, #0072ff);
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TRAIN MODEL (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def train_model():
    real_headlines = [
        "Government announces new budget plan for 2025",
        "Scientists discover new treatment for cancer",
        "Stock market reaches all-time high this quarter",
        "NASA successfully launches new satellite",
        "WHO reports decline in global malaria cases",
        "New climate agreement signed by 50 countries",
        "Election results declared after recount",
        "Tech giant releases quarterly earnings report",
        "Doctors warn about rising flu cases this winter",
        "City council approves new public transport plan",
        "University researchers publish AI breakthrough study",
        "Central bank raises interest rates by 0.5 percent",
        "Prime minister holds press conference on economy",
        "New renewable energy project launched in rural areas",
        "Hospital opens new wing for cancer treatment",
        "Government to build 1000 new affordable homes",
        "Scientists confirm water found on distant moon",
        "National cricket team wins championship title",
        "Flood relief funds distributed to affected families",
        "Court rules in favor of environmental protection law",
        "New AI tool helps doctors detect disease early",
        "Students score highest marks in national exam",
        "Local farmers benefit from new irrigation scheme",
        "Railway announces new high speed train route",
        "International summit addresses climate change crisis",
    ]
    fake_headlines = [
        "Drinking bleach cures all diseases doctors hide this",
        "Aliens landed in USA government covering it up",
        "Eating onions daily makes you immortal secret revealed",
        "5G towers spread virus shocking truth exposed",
        "Famous celebrity secretly controls world economy",
        "Moon landing was filmed in Hollywood studio proof",
        "Miracle pill dissolves fat in 24 hours no exercise",
        "Government putting mind control chips in vaccines",
        "Ancient pyramid found on Mars NASA hiding evidence",
        "Eating chocolate for breakfast boosts IQ by 50 percent",
        "Secret society runs all world governments exposed",
        "Birds are not real they are government drones truth",
        "Scientist who found cancer cure murdered by pharma",
        "Drinking lemon water reverses aging scientists shocked",
        "Time traveler warns of earthquake next week proof",
        "Wi-Fi signals causing mass memory loss cover-up",
        "Reptile humanoids secretly running major corporations",
        "Zero gravity discovered in basement of White House",
        "Underground tunnel connects all world capitals exposed",
        "Politician admits to controlling weather machines",
        "Bananas can charge your phone if you know the trick",
        "Scientists say sleeping more than 6 hours causes cancer",
        "Drinking hot water with turmeric cures coronavirus",
        "New pill makes you genius overnight doctors shocked",
        "Sun is actually cold scientists hiding the truth",
    ]

    texts = real_headlines + fake_headlines
    labels = ["REAL"] * len(real_headlines) + ["FAKE"] * len(fake_headlines)

    le = LabelEncoder()
    y = le.fit_transform(labels)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
    X = vectorizer.fit_transform(texts)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    nb_acc = accuracy_score(y_test, nb.predict(X_test))

    svm = LinearSVC(random_state=42)
    svm.fit(X_train, y_train)
    svm_acc = accuracy_score(y_test, svm.predict(X_test))

    # PCA + KMeans for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X.toarray())
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_pca)

    return vectorizer, svm, nb, le, nb_acc, svm_acc, X_pca, clusters, kmeans, labels

vectorizer, svm_model, nb_model, le, nb_acc, svm_acc, X_pca, clusters, kmeans, all_labels = train_model()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="title-text">📰 AI-Powered Fake News Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Using SVM · Naive Bayes · PCA · K-Means Clustering</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MODEL METRICS ROW
# ─────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("🤖 SVM Accuracy", f"{svm_acc*100:.1f}%")
with col2:
    st.metric("📊 Naive Bayes Accuracy", f"{nb_acc*100:.1f}%")
with col3:
    st.metric("📰 Training Samples", "50")
with col4:
    st.metric("🔍 Features (TF-IDF)", "500")

st.markdown("---")

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Detect Single Headline", "📂 Upload CSV File", "📊 Model Visualizations"])

# ══════════════════════════════════════════════
# TAB 1: Single Headline Detection
# ══════════════════════════════════════════════
with tab1:
    st.subheader("Type a news headline below")
    headline = st.text_area(
        "Enter headline:",
        placeholder="e.g. Scientists discover new vaccine for malaria...",
        height=100,
        label_visibility="collapsed"
    )

    model_choice = st.radio(
        "Choose Model:",
        ["SVM (Recommended)", "Naive Bayes"],
        horizontal=True
    )

    if st.button("🔍 Detect Now", key="single"):
        if headline.strip() == "":
            st.warning("⚠️ Please enter a headline first!")
        else:
            vec = vectorizer.transform([headline])
            model = svm_model if "SVM" in model_choice else nb_model
            pred = model.predict(vec)[0]
            label = le.inverse_transform([pred])[0]

            if label == "REAL":
                st.markdown(f'<div class="result-real">✅ REAL NEWS &nbsp;|&nbsp; This headline appears to be <b>genuine</b>.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-fake">❌ FAKE NEWS &nbsp;|&nbsp; This headline appears to be <b>fabricated</b>.</div>', unsafe_allow_html=True)

            st.markdown("#### 🔎 Analyzed Headline:")
            st.info(f'"{headline}"')

# ══════════════════════════════════════════════
# TAB 2: CSV Upload
# ══════════════════════════════════════════════
with tab2:
    st.subheader("Upload a CSV file with headlines")
    st.markdown("Your CSV must have a column named **`text`** containing the headlines.")

    # Download sample CSV
    sample_df = pd.DataFrame({
        "text": [
            "Government launches new education policy",
            "Drinking salt water gives you superpowers",
            "Scientists develop faster EV battery",
            "Aliens secretly living among us exposed",
            "New hospital opens in rural district",
        ]
    })
    st.download_button(
        "⬇️ Download Sample CSV",
        sample_df.to_csv(index=False),
        file_name="sample_headlines.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Upload your CSV", type=["csv"])

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            if "text" not in df.columns:
                st.error("❌ CSV must have a column named 'text'")
            else:
                st.success(f"✅ Loaded {len(df)} headlines!")
                vecs = vectorizer.transform(df["text"])
                preds = svm_model.predict(vecs)
                df["Prediction"] = le.inverse_transform(preds)
                df["Result"] = df["Prediction"].apply(
                    lambda x: "✅ REAL" if x == "REAL" else "❌ FAKE"
                )

                # Summary
                real_count = sum(df["Prediction"] == "REAL")
                fake_count = sum(df["Prediction"] == "FAKE")
                c1, c2 = st.columns(2)
                c1.metric("✅ Real Headlines", real_count)
                c2.metric("❌ Fake Headlines", fake_count)

                st.dataframe(
                    df[["text", "Result"]].rename(columns={"text": "Headline"}),
                    use_container_width=True
                )

                # Download results
                st.download_button(
                    "⬇️ Download Results CSV",
                    df[["text", "Prediction"]].to_csv(index=False),
                    file_name="detection_results.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error reading file: {e}")

# ══════════════════════════════════════════════
# TAB 3: Visualizations
# ══════════════════════════════════════════════
with tab3:
    st.subheader("📊 Model Performance Visualizations")

    col_a, col_b = st.columns(2)

    # Accuracy Bar Chart
    with col_a:
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig1.patch.set_facecolor("#1a1a2e")
        ax1.set_facecolor("#1a1a2e")
        bars = ax1.bar(["Naive Bayes", "SVM"],
                       [nb_acc*100, svm_acc*100],
                       color=["#0072ff", "#00c6ff"],
                       edgecolor="white", width=0.4)
        for bar, acc in zip(bars, [nb_acc*100, svm_acc*100]):
            ax1.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 1,
                     f"{acc:.1f}%", ha="center",
                     color="white", fontweight="bold")
        ax1.set_title("Model Accuracy", color="white")
        ax1.set_ylabel("Accuracy (%)", color="white")
        ax1.set_ylim(0, 115)
        ax1.tick_params(colors="white")
        for spine in ax1.spines.values():
            spine.set_edgecolor("#333")
        st.pyplot(fig1)

    # PCA Cluster Chart
    with col_b:
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig2.patch.set_facecolor("#1a1a2e")
        ax2.set_facecolor("#1a1a2e")
        colors = ["#e63946" if c == 0 else "#52b788" for c in clusters]
        ax2.scatter(X_pca[:, 0], X_pca[:, 1],
                    c=colors, alpha=0.8, edgecolors="white", s=70)
        ax2.scatter(kmeans.cluster_centers_[:, 0],
                    kmeans.cluster_centers_[:, 1],
                    c="yellow", marker="X", s=200, zorder=5)
        ax2.set_title("K-Means Clusters (PCA 2D)", color="white")
        ax2.set_xlabel("PCA Component 1", color="white")
        ax2.set_ylabel("PCA Component 2", color="white")
        ax2.tick_params(colors="white")
        for spine in ax2.spines.values():
            spine.set_edgecolor("#333")
        from matplotlib.patches import Patch
        legend = [Patch(facecolor="#e63946", label="Cluster 0"),
                  Patch(facecolor="#52b788", label="Cluster 1")]
        ax2.legend(handles=legend, facecolor="#1a1a2e",
                   labelcolor="white", edgecolor="#333")
        st.pyplot(fig2)

    # Label Distribution Pie
    st.subheader("Dataset Label Distribution")
    fig3, ax3 = plt.subplots(figsize=(4, 4))
    fig3.patch.set_facecolor("#1a1a2e")
    ax3.set_facecolor("#1a1a2e")
    real_n = all_labels.count("REAL")
    fake_n = all_labels.count("FAKE")
    ax3.pie([real_n, fake_n],
            labels=["REAL", "FAKE"],
            colors=["#52b788", "#e63946"],
            autopct="%1.0f%%",
            textprops={"color": "white"},
            startangle=90)
    ax3.set_title("Real vs Fake Distribution", color="white")
    st.pyplot(fig3)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>Built with ❤️ using Streamlit · scikit-learn · Python &nbsp;|&nbsp; "
    "B.Tech AI&DS Mini Project</small></center>",
    unsafe_allow_html=True
)
