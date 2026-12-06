# Customer Segmentation & Targeted Marketing Strategy
### RFM-Based Clustering Analysis on E-Commerce Transaction Data

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-KMeans-orange) ![Status](https://img.shields.io/badge/status-complete-green)

> **TL;DR** — I segmented 38,772 customers into 4 behavioral groups using RFM + K-means. The largest group, High-Value At-Risk, is **40.8% of customers but 57% of delivered revenue**. They spend as much as the best customers but haven't ordered in a median of 577 days, which makes them the top priority for a win-back test.

![Customer share vs revenue share by segment](images/segment_customer_vs_revenue_share.png)

---

## Table of Contents
1. [Business Problem](#1-business-problem)
2. [Data](#2-data)
3. [Methodology](#3-methodology)
4. [Results](#4-results)
5. [Business Recommendations](#5-business-recommendations)
6. [Limitations](#6-limitations)
7. [Next Steps](#7-next-steps)
8. [How to Run](#8-how-to-run)
9. [Repository Structure](#9-repository-structure)

---

## 1. Business Problem

The company has no systematic way to rank customers by value and engagement, so every customer receives the same marketing. This leads to two problems:

- **Wasted budget** on customers with low value.
- **Under-investment** in high-value customers who are drifting toward churn, even though they are the most expensive to lose.

**Core question:** Which customers should marketing prioritize, and with what strategy?

## 2. Data

| Item | Value |
|---|---|
| Source | Synthetic Amazon-style sales dataset (`Amazon_Sales.csv`) |
| Raw size | 100,000 transactions × 20 columns |
| Period | 2020-01-01 to 2024-12-29 |
| Kept for analysis | 74,628 `Delivered` orders (74.6%) |
| Customers segmented | 38,772 (out of 43,233 total customers) |

> ⚠️ The data is synthetic. Dollar figures show the method and are **not** real company results.

## 3. Methodology

### 3.1 Data Cleaning & Validation
- Checked for missing values, duplicate orders, and invalid dates. None were found.
- **Pricing validation:** I rebuilt `TotalAmount` from unit price, quantity, discount, tax, and shipping. My first formula treated discount as a flat amount instead of a percentage, so 59.6% of records were flagged as mismatched. After I corrected the formula, almost no records were flagged.
- Kept only `Delivered` orders so cancelled and returned transactions don't inflate customer value. As a result, **4,461 customers with only cancelled or returned orders are excluded** (see [Limitations](#6-limitations)).

### 3.2 RFM Feature Engineering
| Feature | Definition |
|---|---|
| **Recency** | Days from the snapshot date (2024-12-30) back to the customer's last delivered order |
| **Frequency** | Number of distinct delivered orders |
| **Monetary** | Total spend (`TotalAmount`) across delivered orders |

All three features are right-skewed. I applied `log1p` and then `StandardScaler`, so Monetary doesn't dominate the distance metric.

![RFM distributions before and after log transform](images/rfm_distributions.png)

### 3.3 Choosing k
I tested k = 2–10 with the elbow method and the silhouette score (`random_state=42`, `n_init=10`).

![Elbow and silhouette scores](images/elbow_silhouette.png)

- The silhouette score is highest at k=2 (0.374) and k=3 (0.359).
- **At k=3, two groups with a ~4.8× spending gap ($1,262 vs $264) merge into one cluster.** These groups need very different marketing budgets.
- **I chose k=4** (silhouette 0.3265). I accepted slightly weaker separation in exchange for a split that matters for the business.
- Note: silhouette scores of 0.33–0.37 show moderate separation. The segments are useful groupings, not sharply distinct populations.

![Per-sample silhouette plot, k=3 vs k=4](images/silhouette_plot_k3_k4.png)

### 3.4 Do Product Category Preferences Explain the Segments?
- Chi-square test of segment × top product category: χ² = 891.88, p < 0.001. The result is statistically significant.
- **Cramér's V = 0.088.** The effect size is negligible in practice. The large sample makes even tiny differences "significant".
- Geography was not used. The City / State / Country fields in this synthetic dataset are internally inconsistent (e.g., a US city listed under India), so they are not reliable.

![Segment × category heatmap (row %)](images/segment_category_heatmap.png)

**Conclusion:** Purchasing behavior (RFM) is the lever to act on, not product category.

## 4. Results

![Standardized RFM profile by segment (snake plot)](images/rfm_snake_plot.png)

| Segment | Customers | Avg. Recency | Avg. Frequency | Avg. Monetary |
|---|---|---|---|---|
| 🔵 High-Value Active | 5,889 (15.2%) | 85 days | 2.65 orders | $2,455 |
| 🟠 High-Value At-Risk | 15,812 (40.8%) | 656 days | 2.59 orders | $2,466 |
| 🟢 Dormant Mid-Value | 10,433 (26.9%) | 995 days | 1.03 orders | $1,262 |
| 🟡 Low-Value Dormant | 6,638 (17.1%) | 859 days | 1.11 orders | $264 |

**Key observation:** *High-Value Active* and *High-Value At-Risk* have nearly identical frequency and spend. **Recency is the only thing that separates them.** At-Risk customers were once as valuable as the best customers. Together they account for **$39.0M (57%)** of historical delivered revenue, compared with 21% from High-Value Active customers.

![Recency distribution by segment](images/recency_by_segment.png)

![Segments in 2D (PCA projection)](images/pca_segments.png)

## 5. Business Recommendations

| Segment | Priority | Strategy |
|---|---|---|
| 🟠 High-Value At-Risk | **1 — Highest** | Time-limited win-back offers. They have the strongest spending history, so they are the highest-return re-engagement target. |
| 🔵 High-Value Active | 2 | VIP perks, early access to new products, and loyalty program enrollment to keep them from becoming At-Risk. |
| 🟢 Dormant Mid-Value | 3 | Repurchase incentives to turn one-time buyers into repeat customers. |
| 🟡 Low-Value Dormant | 4 — Low | Low-cost automated email nurturing only. |

> 💡 With an average inactivity of ~656 days (median 577), many At-Risk customers may already be lost. The win-back budget should be validated with a small pilot before a full rollout (see Next Steps).

## 6. Limitations

- **Synthetic data:** patterns such as the even spread of product categories may not reflect real customer behavior.
- **Delivered-only filter:** 4,461 customers with only cancelled or returned orders are excluded. Customers with high return rates could be a useful segment of their own.
- **Moderate cluster separation:** silhouette ≈ 0.33. Customers near segment boundaries could reasonably belong to either neighboring segment.
- **Snapshot dependence:** Recency is measured from the dataset's last date, so segments will shift when new data is added.
- **Segment names** are assigned from cluster profiles. If the clustering is re-run, the names must be re-mapped by rule, for example by ranking clusters on Monetary and Recency.

## 7. Next Steps

1. **Pilot a win-back campaign** for High-Value At-Risk customers. A/B test 2–3 incentive types: percentage discounts, free shipping, and loyalty points.
2. **Churn-prediction model** to flag High-Value Active customers before they become At-Risk.
3. **CRM integration:** push segment labels into the marketing automation platform.
4. **Quarterly re-segmentation** to track how customers move between segments and to measure campaign impact.
5. **Customer Lifetime Value (CLV) modeling** to prioritize retention spend by projected future value.
6. **Baseline comparison:** compare the K-means segments with classic RFM quintile scoring (1–5).

## 8. How to Run

```bash
git clone https://github.com/yiyenhuangkr/Customer-Segmentation-RFM-Ecommerce.git
cd Customer-Segmentation-RFM-Ecommerce
pip install -r requirements.txt
jupyter notebook "Amazon Sales Data Analysis.ipynb"   # full analysis
python make_readme_charts.py                          # regenerates the charts in images/
```

**Main libraries:** pandas, numpy, scikit-learn, scipy, matplotlib, seaborn.

## 9. Repository Structure

```
├── Amazon Sales Data Analysis.ipynb   # cleaning, RFM, clustering, statistical tests
├── make_readme_charts.py              # builds every chart in images/
├── Amazon_Sales.csv                   # raw synthetic transactions
├── cleaned_sales_data.csv             # delivered orders only
├── customer_segments.csv              # RFM values + segment label per customer
├── images/                            # charts used in this README
├── requirements.txt
└── README.md
```

## Skills Demonstrated

| Category | Tools & Techniques |
|---|---|
| Data manipulation | Python, pandas, numpy |
| Machine learning | scikit-learn: K-means, StandardScaler, silhouette analysis |
| Statistical testing | scipy: chi-square test of independence, Cramér's V |
| Visualization | matplotlib, seaborn |
| Analytical practice | Validating data by reverse-calculation, handling skew, separating statistical from practical significance, balancing model metrics against business interpretability |

---
*Author: [Iris Huang] · [GitHub](https://github.com/yiyenhuangkr) · [LinkedIn](https://www.linkedin.com/in/yiyen-huang/)
