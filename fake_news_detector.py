# ============================================================
# AI-Powered Fake News Detector
# Algorithms: Naive Bayes, SVM, K-Means, PCA
# Dataset: Auto-downloaded from Kaggle OR uses sample data
# Run: python fake_news_detector.py
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────
# STEP 1: Load or Generate Dataset
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("   AI-Powered Fake News Detector")
print("="*55)

# --- Sample dataset (no download needed) ---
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
]

texts = real_headlines + fake_headlines
labels = ["REAL"] * len(real_headlines) + ["FAKE"] * len(fake_headlines)

df = pd.DataFrame({"text": texts, "label": labels})
print(f"\n✅ Dataset Ready: {len(df)} samples")
print(f"   Real: {sum(df.label == 'REAL')}  |  Fake: {sum(df.label == 'FAKE')}")


# ─────────────────────────────────────────────
# STEP 2: TF-IDF Vectorization
# ─────────────────────────────────────────────
print("\n📌 Step 2: TF-IDF Vectorization...")

vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
X = vectorizer.fit_transform(df["text"])

le = LabelEncoder()
y = le.fit_transform(df["label"])  # FAKE=0, REAL=1

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
print(f"   Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")


# ─────────────────────────────────────────────
# STEP 3: Naive Bayes Classifier (CO5)
# ─────────────────────────────────────────────
print("\n📌 Step 3: Training Naive Bayes Classifier...")

nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)
nb_acc = accuracy_score(y_test, nb_pred)
print(f"   ✅ Naive Bayes Accuracy: {nb_acc * 100:.2f}%")


# ─────────────────────────────────────────────
# STEP 4: SVM Classifier (CO2)
# ─────────────────────────────────────────────
print("\n📌 Step 4: Training SVM Classifier...")

svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)
print(f"   ✅ SVM Accuracy: {svm_acc * 100:.2f}%")


# ─────────────────────────────────────────────
# STEP 5: PCA - Dimensionality Reduction (CO4)
# ─────────────────────────────────────────────
print("\n📌 Step 5: Applying PCA (Dimensionality Reduction)...")

pca = PCA(n_components=2)
X_dense = X.toarray()
X_pca = pca.fit_transform(X_dense)
print(f"   ✅ Reduced from {X_dense.shape[1]} features → 2 components")
print(f"   Variance Explained: {sum(pca.explained_variance_ratio_)*100:.2f}%")


# ─────────────────────────────────────────────
# STEP 6: K-Means Clustering (CO3)
# ─────────────────────────────────────────────
print("\n📌 Step 6: K-Means Clustering...")

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_pca)
print(f"   ✅ Articles grouped into 2 clusters")


# ─────────────────────────────────────────────
# STEP 7: Visualizations
# ─────────────────────────────────────────────
print("\n📌 Step 7: Generating Visualizations...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("AI-Powered Fake News Detector - Results", fontsize=14, fontweight="bold")

# --- Plot 1: Accuracy Comparison ---
ax1 = axes[0]
models = ["Naive Bayes", "SVM"]
accuracies = [nb_acc * 100, svm_acc * 100]
bars = ax1.bar(models, accuracies, color=["#4C72B0", "#DD8452"], width=0.4, edgecolor="black")
ax1.set_title("Model Accuracy Comparison")
ax1.set_ylabel("Accuracy (%)")
ax1.set_ylim(0, 110)
for bar, acc in zip(bars, accuracies):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f"{acc:.1f}%", ha="center", fontweight="bold")

# --- Plot 2: PCA + Clustering ---
ax2 = axes[1]
colors = ["#e74c3c" if c == 0 else "#2ecc71" for c in clusters]
ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.8, edgecolors="black", s=80)
ax2.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            c="black", marker="X", s=200, zorder=5, label="Centroids")
ax2.set_title("K-Means Clustering (PCA 2D)")
ax2.set_xlabel("PCA Component 1")
ax2.set_ylabel("PCA Component 2")
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#e74c3c", label="Cluster 0"),
                   Patch(facecolor="#2ecc71", label="Cluster 1")]
ax2.legend(handles=legend_elements)

# --- Plot 3: Confusion Matrix (SVM) ---
ax3 = axes[2]
cm = confusion_matrix(y_test, svm_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax3, colorbar=False, cmap="Blues")
ax3.set_title("SVM Confusion Matrix")

plt.tight_layout()
plt.savefig("fake_news_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("   ✅ Plot saved as 'fake_news_results.png'")


# ─────────────────────────────────────────────
# STEP 8: Live Predictor (CO8)
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("   LIVE FAKE NEWS DETECTOR")
print("="*55)

best_model = svm_model  # SVM usually wins

test_headlines = [
    "President signs new law to improve healthcare",
    "Drinking salt water gives you superpowers revealed",
    "Scientists develop faster electric vehicle battery",
]

print("\n🔍 Testing on new headlines:\n")
for headline in test_headlines:
    vec = vectorizer.transform([headline])
    pred = best_model.predict(vec)[0]
    label = le.inverse_transform([pred])[0]
    emoji = "✅ REAL" if label == "REAL" else "❌ FAKE"
    print(f"  Headline : {headline}")
    print(f"  Result   : {emoji}\n")


# ─────────────────────────────────────────────
# STEP 9: Classification Report
# ─────────────────────────────────────────────
print("="*55)
print("   CLASSIFICATION REPORT (SVM)")
print("="*55)
print(classification_report(y_test, svm_pred, target_names=le.classes_))

print("\n🎉 Project Complete! Check 'fake_news_results.png' for graphs.")
