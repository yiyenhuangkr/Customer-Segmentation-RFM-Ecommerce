# =============================================================================
# README charts for Customer-Segmentation-RFM-Ecommerce
# Paste this into a new cell at the END of the notebook (or run it as a script
# from the repo root). It only needs `cleaned_sales_data.csv` and rebuilds RFM +
# K-means (k=4, random_state=42, n_init=10), the same settings as the notebook,
# then saves 8 PNGs into images/.
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA

# ---- settings ---------------------------------------------------------------
DATA_PATH = "cleaned_sales_data.csv"   # change to "data/cleaned_sales_data.csv" if you move it
OUT_DIR = "images"
K = 4
SEED = 42
os.makedirs(OUT_DIR, exist_ok=True)

# Fixed segment order + colors (validated colorblind-safe palette, fixed order)
SEGMENTS = ["High-Value Active", "High-Value At-Risk", "Dormant Mid-Value", "Low-Value Dormant"]
COLORS = {
    "High-Value Active":  "#257de0",  # blue
    "High-Value At-Risk": "#f47230",  # orange
    "Dormant Mid-Value":  "#00b894",  # aqua
    "Low-Value Dormant":  "#f2a600",  # yellow
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlesize": 14,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
})

def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)

# ---- 1. Build RFM -------------------------------------------------------------
df = pd.read_csv(DATA_PATH, parse_dates=["OrderDate"])
snapshot = df["OrderDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg(
    Recency=("OrderDate", lambda s: (snapshot - s.max()).days),
    Frequency=("OrderID", "nunique"),
    Monetary=("TotalAmount", "sum"),
)
X = StandardScaler().fit_transform(np.log1p(rfm[["Recency", "Frequency", "Monetary"]]))
X_df = pd.DataFrame(X, columns=["Recency", "Frequency", "Monetary"], index=rfm.index)

km = KMeans(n_clusters=K, random_state=SEED, n_init=10).fit(X)
rfm["Cluster"] = km.labels_

# ---- 2. Name segments BY RULE (not hard-coded cluster IDs) -------------------
# lowest Monetary -> Low-Value Dormant; next lowest -> Dormant Mid-Value;
# of the two high-spend clusters, lower Recency -> Active, higher -> At-Risk.
prof = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
by_money = prof.sort_values("Monetary").index.tolist()
high = prof.loc[by_money[2:]].sort_values("Recency").index.tolist()
name_map = {by_money[0]: "Low-Value Dormant", by_money[1]: "Dormant Mid-Value",
            high[0]: "High-Value Active", high[1]: "High-Value At-Risk"}
rfm["Segment"] = pd.Categorical(rfm["Cluster"].map(name_map), categories=SEGMENTS, ordered=True)

# If the notebook's saved segments exist, use them so every chart matches the README exactly
# (re-fitting K-means on another sklearn version can move ~20 boundary customers).
SEG_PATH = "customer_segments.csv"
if os.path.exists(SEG_PATH):
    saved = pd.read_csv(SEG_PATH).set_index("CustomerID")["ClusterName"].str.replace(" Customers", "", regex=False)
    rfm["Segment"] = pd.Categorical(saved.reindex(rfm.index), categories=SEGMENTS, ordered=True)
    print("Using saved segment labels from", SEG_PATH)
seg_code = rfm["Segment"].cat.codes.values  # 0..3 in SEGMENTS order
X_df["Segment"] = rfm["Segment"]

summary = rfm.groupby("Segment", observed=True).agg(
    Customers=("Recency", "size"), Recency=("Recency", "mean"),
    Frequency=("Frequency", "mean"), Monetary=("Monetary", "mean"),
    Revenue=("Monetary", "sum"),
)
summary["Customer %"] = summary["Customers"] / summary["Customers"].sum() * 100
summary["Revenue %"] = summary["Revenue"] / summary["Revenue"].sum() * 100
print(summary.round(2))

# ---- Chart 1: customer share vs revenue share --------------------------------
fig, ax = plt.subplots(figsize=(10, 5))
y = np.arange(len(SEGMENTS))
h = 0.36
for i, seg in enumerate(SEGMENTS):
    c, r = summary.loc[seg, "Customer %"], summary.loc[seg, "Revenue %"]
    ax.barh(i - h/2 - 0.01, c, height=h, color=COLORS[seg], alpha=0.45)
    ax.barh(i + h/2 + 0.01, r, height=h, color=COLORS[seg])
    ax.text(c + 0.6, i - h/2 - 0.01, f"{c:.1f}% of customers", va="center", fontsize=10, color=TEXT2)
    ax.text(r + 0.6, i + h/2 + 0.01, f"{r:.1f}% of revenue", va="center", fontsize=10, color=TEXT, weight="bold")
ax.set_yticks(y, SEGMENTS)
ax.invert_yaxis()
ax.set_xlabel("Share (%)")
ax.set_xlim(0, max(summary["Customer %"].max(), summary["Revenue %"].max()) * 1.35)
ax.grid(axis="y", visible=False)
ax.set_title("Customer share vs revenue share by segment")
save(fig, "segment_customer_vs_revenue_share.png")

# ---- Chart 2: RFM distributions, raw vs log1p --------------------------------
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
for j, col in enumerate(["Recency", "Frequency", "Monetary"]):
    axes[0, j].hist(rfm[col], bins=40, color="#257de0", edgecolor="white", linewidth=0.5)
    axes[0, j].set_title(f"{col} (raw)", fontsize=12)
    axes[1, j].hist(np.log1p(rfm[col]), bins=40, color="#257de0", edgecolor="white", linewidth=0.5)
    axes[1, j].set_title(f"{col} (log1p)", fontsize=12)
    for a in axes[:, j]:
        a.set_ylabel("Customers")
        a.grid(axis="x", visible=False)
fig.suptitle("RFM distributions before and after log transform", x=0.01, ha="left",
             fontsize=14, weight="bold", color=TEXT)
fig.tight_layout()
save(fig, "rfm_distributions.png")

# ---- Chart 3: elbow + silhouette ---------------------------------------------
# silhouette on a 10k sample keeps this fast; values may differ by ~0.01 from a full run
ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    m = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X)
    inertia.append(m.inertia_)
    sil.append(silhouette_score(X, m.labels_, sample_size=min(10000, len(X)), random_state=SEED))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
for a, vals, lab in [(a1, inertia, "Inertia (within-cluster SS)"), (a2, sil, "Silhouette score")]:
    a.plot(list(ks), vals, color="#257de0", linewidth=2, marker="o", markersize=8,
           markeredgecolor="white", markeredgewidth=2)
    a.axvline(K, color=TEXT2, linestyle="--", linewidth=1)
    a.set_xlabel("k (number of clusters)")
    a.set_ylabel(lab)
    a.set_xticks(list(ks))
a2.annotate(f"chosen k={K} ({sil[K-2]:.3f})", xy=(K, sil[K-2]), xytext=(10, 14),
            textcoords="offset points", color=TEXT, fontsize=10)
a1.set_title("Elbow method")
a2.set_title("Silhouette score by k")
fig.tight_layout()
save(fig, "elbow_silhouette.png")

# ---- Chart 4: per-sample silhouette plot, k=3 vs k=4 -------------------------
rng = np.random.RandomState(SEED)
idx = rng.choice(len(X), size=min(6000, len(X)), replace=False)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True)
for a, k in zip(axes, [3, 4]):
    if k == K:
        lab = seg_code[idx]
    else:
        lab = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X)[idx]
    s = silhouette_samples(X[idx], lab)
    y0 = 0
    for c in range(k):
        vals = np.sort(s[lab == c])
        if k == K:
            nm = SEGMENTS[c]
            col = COLORS[nm]
        else:
            nm, col = f"Cluster {c}", ["#257de0", "#f47230", "#00b894"][c]
        a.fill_betweenx(np.arange(y0, y0 + len(vals)), 0, vals, color=col, linewidth=0)
        a.text(-0.01, y0 + len(vals) / 2, nm, ha="right", va="center", fontsize=9, color=TEXT,
               transform=a.get_yaxis_transform())  # label sits just outside the left axis
        y0 += len(vals) + 80
    a.axvline(s.mean(), color=TEXT, linestyle="--", linewidth=1)
    a.text(s.mean() + 0.01, y0 * 0.98, f"mean {s.mean():.3f}", fontsize=10, color=TEXT, va="top")
    a.set_yticks([])
    a.grid(axis="y", visible=False)
    a.set_xlabel("Silhouette coefficient")
    a.set_title(f"k = {k}")
fig.suptitle("Per-customer silhouette (6,000-customer sample)", x=0.01, ha="left",
             fontsize=14, weight="bold", color=TEXT)
fig.tight_layout()
save(fig, "silhouette_plot_k3_k4.png")

# ---- Chart 5: segment x top category heatmap (row %) -------------------------
top_cat = (df.groupby(["CustomerID", "Category"]).size().reset_index(name="n")
             .sort_values(["CustomerID", "n", "Category"], ascending=[True, False, True])
             .drop_duplicates("CustomerID").set_index("CustomerID")["Category"])
ct = pd.crosstab(rfm["Segment"], top_cat.reindex(rfm.index), normalize="index") * 100
ct = ct.reindex(SEGMENTS)
fig, ax = plt.subplots(figsize=(1.1 * ct.shape[1] + 3, 4))
sns.heatmap(ct, annot=True, fmt=".1f", cmap="Blues", linewidths=2, linecolor="white",
            cbar_kws={"label": "% of segment"}, ax=ax, annot_kws={"fontsize": 10})
ax.set_xticklabels([t.get_text().replace(" & ", " &\n") for t in ax.get_xticklabels()], rotation=0)
ax.set_xlabel("Top product category")
ax.set_ylabel("")
ax.grid(False)
ax.set_title("Top product category mix by segment (row %)")
save(fig, "segment_category_heatmap.png")

# ---- Chart 6: snake plot of standardized RFM ---------------------------------
snake = X_df.groupby("Segment", observed=True)[["Recency", "Frequency", "Monetary"]].mean().reindex(SEGMENTS)
fig, ax = plt.subplots(figsize=(9, 5))
xs = np.arange(3)
for seg in SEGMENTS:
    ax.plot(xs, snake.loc[seg], color=COLORS[seg], linewidth=2, marker="o", markersize=9,
            markeredgecolor="white", markeredgewidth=2, label=seg)
# end labels, nudged apart so close lines don't overlap
ends = snake["Monetary"].sort_values()
gap = (snake.values.max() - snake.values.min()) * 0.07
placed = []
for seg, yv in ends.items():
    yl = max(yv, placed[-1] + gap) if placed else yv
    placed.append(yl)
    ax.text(2.08, yl, seg, va="center", fontsize=10, color=TEXT)
ax.axhline(0, color=TEXT2, linewidth=1)
ax.set_xticks(xs, ["Recency\n(higher = longer ago)", "Frequency", "Monetary"])
ax.set_xlim(-0.2, 2.9)
ax.set_ylabel("Mean standardized value (z)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=4, fontsize=9)
ax.set_title("RFM profile by segment (snake plot)")
save(fig, "rfm_snake_plot.png")

# ---- Chart 7: recency distribution by segment --------------------------------
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=rfm, y="Segment", x="Recency", order=SEGMENTS, hue="Segment",
            palette=COLORS, legend=False, width=0.55, fliersize=2, linewidth=1.2, ax=ax)
for i, seg in enumerate(SEGMENTS):
    med = rfm.loc[rfm["Segment"] == seg, "Recency"].median()
    ax.text(rfm["Recency"].max() * 1.02, i, f"median {med:.0f} days", va="center", fontsize=10, color=TEXT)
ax.set_xlim(0, rfm["Recency"].max() * 1.25)
ax.set_xlabel("Days since last delivered order")
ax.set_ylabel("")
ax.grid(axis="y", visible=False)
ax.set_title("Recency is what separates Active from At-Risk")
save(fig, "recency_by_segment.png")

# ---- Chart 8: PCA 2D projection ----------------------------------------------
pca = PCA(n_components=2, random_state=SEED)
P = pca.fit_transform(X)
sub = rng.choice(len(P), size=min(8000, len(P)), replace=False)
fig, ax = plt.subplots(figsize=(9, 7))
for seg in SEGMENTS:
    m = (rfm["Segment"].values[sub] == seg)
    ax.scatter(P[sub][m, 0], P[sub][m, 1], s=10, color=COLORS[seg], alpha=0.55,
               edgecolors="none", label=seg)
    cx, cy = P[rfm["Segment"].values == seg].mean(axis=0)
    ax.text(cx, cy, seg, ha="center", va="center", fontsize=10, weight="bold", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLORS[seg], lw=1.5))
ev = pca.explained_variance_ratio_ * 100
ax.set_xlabel(f"PC1 ({ev[0]:.0f}% of variance)")
ax.set_ylabel(f"PC2 ({ev[1]:.0f}% of variance)")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=2.5, fontsize=9)
ax.set_title("Customer segments in 2D (PCA of scaled RFM, 8,000-customer sample)")
save(fig, "pca_segments.png")

print("\nDone. All charts are in", os.path.abspath(OUT_DIR))
