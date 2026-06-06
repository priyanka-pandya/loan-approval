import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

import sys
import os

# Works whether eda.py is in root or src/ folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocess import load_and_preprocess

# ─── CONFIG ───────────────────────────────────────────────────────────────────
PLOT_DIR  = "plots/eda"
DATA_PATH = os.path.join("data", "Loan Approval Prediction.csv")
os.makedirs(PLOT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
APPROVED_COLOR = "#2ecc71"
REJECTED_COLOR = "#e74c3c"

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
X, y = load_and_preprocess(DATA_PATH)
df   = X.copy()
df["loan_status"] = y

print("=" * 55)
print("  EXPLORATORY DATA ANALYSIS")
print("=" * 55)

# ─── 1. DATASET OVERVIEW ──────────────────────────────────────────────────────
print(f"\n[1] Dataset shape     : {df.shape}")
print(f"[1] Features          : {X.shape[1]}")
print(f"[1] Total samples     : {len(df)}\n")
print("[1] Data types:\n",    df.dtypes)
print("\n[1] Basic statistics:\n", df.describe().round(2))
print("\n[1] Missing values:\n",   df.isnull().sum()[df.isnull().sum() > 0])

# ─── 2. TARGET DISTRIBUTION (Class Imbalance Check) ───────────────────────────
print("\n[2] Plotting target distribution...")

counts = df["loan_status"].value_counts()
labels = ["Rejected (0)", "Approved (1)"]
colors = [REJECTED_COLOR, APPROVED_COLOR]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Bar chart
axes[0].bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 20, str(v), ha="center", fontweight="bold")
axes[0].set_title("Loan Status Count")
axes[0].set_ylabel("Number of Applications")

# Pie chart
axes[1].pie(counts.values, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2})
axes[1].set_title("Loan Status Distribution (%)")

plt.suptitle("Target Variable — Loan Status", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
path = os.path.join(PLOT_DIR, "01_target_distribution.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved → {path}")

# ─── 3. NUMERICAL FEATURES DISTRIBUTION ───────────────────────────────────────
print("\n[3] Plotting numerical distributions...")

num_cols = ["person_age", "person_income", "person_emp_exp",
            "loan_amnt", "loan_int_rate", "credit_score",
            "loan_percent_income", "loan_income_ratio"]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    if col not in df.columns:
        continue
    axes[i].hist(df[col], bins=30, color="#4C72B0", edgecolor="white", alpha=0.85)
    axes[i].set_title(col.replace("_", " ").title())
    axes[i].set_xlabel("Value")
    axes[i].set_ylabel("Count")
    axes[i].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
    )

plt.suptitle("Numerical Features — Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
path = os.path.join(PLOT_DIR, "02_numerical_distributions.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved → {path}")

# ─── 4. NUMERICAL FEATURES BY LOAN STATUS ─────────────────────────────────────
print("\n[4] Plotting numerical features vs loan status...")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    if col not in df.columns:
        continue
    approved = df[df["loan_status"] == 1][col]
    rejected = df[df["loan_status"] == 0][col]

    axes[i].hist(rejected, bins=25, alpha=0.65, color=REJECTED_COLOR,
                 label="Rejected", edgecolor="white")
    axes[i].hist(approved, bins=25, alpha=0.65, color=APPROVED_COLOR,
                 label="Approved", edgecolor="white")
    axes[i].set_title(col.replace("_", " ").title())
    axes[i].set_xlabel("Value")
    axes[i].set_ylabel("Count")
    axes[i].legend(fontsize=8)
    axes[i].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
    )

plt.suptitle("Numerical Features — Approved vs Rejected", fontsize=14, fontweight="bold")
plt.tight_layout()
path = os.path.join(PLOT_DIR, "03_numerical_by_loan_status.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved → {path}")

# ─── 5. BOXPLOTS — OUTLIER DETECTION ──────────────────────────────────────────
print("\n[5] Plotting boxplots for outlier detection...")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    if col not in df.columns:
        continue
    data_approved = df[df["loan_status"] == 1][col]
    data_rejected = df[df["loan_status"] == 0][col]

    bp = axes[i].boxplot(
        [data_rejected, data_approved],
        labels=["Rejected", "Approved"],
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 2}
    )
    bp["boxes"][0].set_facecolor(REJECTED_COLOR)
    bp["boxes"][0].set_alpha(0.7)
    bp["boxes"][1].set_facecolor(APPROVED_COLOR)
    bp["boxes"][1].set_alpha(0.7)

    axes[i].set_title(col.replace("_", " ").title())
    axes[i].set_ylabel("Value")

plt.suptitle("Boxplots — Outlier Detection by Loan Status",
             fontsize=14, fontweight="bold")
plt.tight_layout()
path = os.path.join(PLOT_DIR, "04_boxplots_outliers.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved → {path}")

# ─── 6. CORRELATION HEATMAP ───────────────────────────────────────────────────
print("\n[6] Plotting correlation heatmap...")

corr = df[num_cols + ["loan_status"]].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))   # show lower triangle only
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, vmin=-1, vmax=1,
            linewidths=0.5, ax=ax,
            annot_kws={"size": 9})
ax.set_title("Correlation Heatmap — Numerical Features + Target",
             fontsize=13, fontweight="bold")
plt.tight_layout()
path = os.path.join(PLOT_DIR, "05_correlation_heatmap.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved → {path}")

# ─── 7. CATEGORICAL FEATURES ANALYSIS ────────────────────────────────────────
print("\n[7] Plotting categorical features...")

# Reconstruct readable categorical columns from one-hot encoded columns
def decode_onehot(df, prefix, labels):
    """Return a Series with the category name for each row."""
    cols = {f"{prefix}_{lbl}": lbl for lbl in labels}
    available = {k: v for k, v in cols.items() if k in df.columns}
    result = pd.Series(["Unknown"] * len(df), index=df.index)
    for col, label in available.items():
        result[df[col] == 1] = label
    return result

df["Education"]      = decode_onehot(df, "person_education",
                                      ["Bachelor", "Doctorate",
                                       "High_School", "Master"])
df["Home Ownership"] = decode_onehot(df, "person_home_ownership",
                                      ["OTHER", "OWN", "RENT"])
df["Loan Intent"]    = decode_onehot(df, "loan_intent",
                                      ["EDUCATION", "HOMEIMPROVEMENT",
                                       "MEDICAL", "PERSONAL", "VENTURE"])
df["Gender"]         = df["person_gender_male"].map({1: "Male", 0: "Female"})
df["Prev Default"]   = df["previous_loan_defaults_on_file_Yes"].map(
                            {1: "Yes", 0: "No"})

cat_cols = ["Education", "Home Ownership", "Loan Intent",
            "Gender", "Prev Default"]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    ct = pd.crosstab(df[col], df["loan_status"])
    ct.columns = ["Rejected", "Approved"]
    ct.plot(kind="bar", ax=axes[i], color=[REJECTED_COLOR, APPROVED_COLOR],
            edgecolor="white", alpha=0.85)
    axes[i].set_title(col)
    axes[i].set_xlabel("")
    axes[i].set_ylabel("Count")
    axes[i].tick_params(axis="x", rotation=30)
    axes[i].legend(title="Loan Status")

# Hide unused subplot
axes[-1].set_visible(False)

plt.suptitle("Categorical Features — Approved vs Rejected",
             fontsize=14, fontweight="bold")
plt.tight_layout()
path = os.path.join(PLOT_DIR, "06_categorical_by_loan_status.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved → {path}")

# ─── 8. CREDIT SCORE DEEP DIVE ────────────────────────────────────────────────
print("\n[8] Plotting credit score deep dive...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# KDE plot
for status, color, label in [(0, REJECTED_COLOR, "Rejected"),
                               (1, APPROVED_COLOR, "Approved")]:
    subset = df[df["loan_status"] == status]["credit_score"]
    axes[0].hist(subset, bins=30, alpha=0.6, color=color,
                 label=label, edgecolor="white", density=True)
axes[0].set_title("Credit Score Distribution by Loan Status")
axes[0].set_xlabel("Credit Score")
axes[0].set_ylabel("Density")
axes[0].legend()

# Credit score buckets
bins   = [300, 580, 670, 740, 800, 900]
labels_cs = ["Poor\n(<580)", "Fair\n(580-669)",
              "Good\n(670-739)", "Very Good\n(740-799)", "Excellent\n(800+)"]
df["Score Band"] = pd.cut(df["credit_score"], bins=bins,
                           labels=labels_cs, right=False)
ct = pd.crosstab(df["Score Band"], df["loan_status"])
ct.columns = ["Rejected", "Approved"]
ct.plot(kind="bar", ax=axes[1], color=[REJECTED_COLOR, APPROVED_COLOR],
        edgecolor="white", alpha=0.85)
axes[1].set_title("Approval Rate by Credit Score Band")
axes[1].set_xlabel("Credit Score Band")
axes[1].set_ylabel("Count")
axes[1].tick_params(axis="x", rotation=0)
axes[1].legend(title="Loan Status")

plt.suptitle("Credit Score Analysis", fontsize=14, fontweight="bold")
plt.tight_layout()
path = os.path.join(PLOT_DIR, "07_credit_score_analysis.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved → {path}")

# ─── 9. LOAN AMOUNT VS INCOME SCATTER ────────────────────────────────────────
print("\n[9] Plotting loan amount vs income scatter...")

fig, ax = plt.subplots(figsize=(9, 6))

for status, color, label in [(0, REJECTED_COLOR, "Rejected"),
                               (1, APPROVED_COLOR, "Approved")]:
    subset = df[df["loan_status"] == status]
    # Cap income at 99th percentile for readability
    cap = df["person_income"].quantile(0.99)
    subset = subset[subset["person_income"] <= cap]
    ax.scatter(subset["person_income"], subset["loan_amnt"],
               alpha=0.3, color=color, label=label, s=15)

ax.set_title("Loan Amount vs Annual Income", fontsize=13, fontweight="bold")
ax.set_xlabel("Annual Income")
ax.set_ylabel("Loan Amount")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{x/1000:.0f}K"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{x/1000:.0f}K"))
ax.legend(title="Loan Status")
plt.tight_layout()
path = os.path.join(PLOT_DIR, "08_loan_amount_vs_income.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved → {path}")

# ─── SUMMARY ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  EDA COMPLETE — KEY FINDINGS")
print("=" * 55)

approved_pct = round(df["loan_status"].mean() * 100, 1)
print(f"\n  Approval rate          : {approved_pct}%")
print(f"  Rejection rate         : {100 - approved_pct}%")

for col in ["credit_score", "loan_amnt", "person_income"]:
    if col in df.columns:
        m_app = df[df["loan_status"] == 1][col].mean()
        m_rej = df[df["loan_status"] == 0][col].mean()
        print(f"\n  Avg {col.replace('_',' '):<22}"
              f" Approved: {m_app:>10,.1f}  |  Rejected: {m_rej:>10,.1f}")

default_rate = df[df["previous_loan_defaults_on_file_Yes"] == 1]["loan_status"].mean()
print(f"\n  Approval rate WITH prior default  : {round(default_rate*100,1)}%")
no_default_rate = df[df["previous_loan_defaults_on_file_Yes"] == 0]["loan_status"].mean()
print(f"  Approval rate WITHOUT prior default: {round(no_default_rate*100,1)}%")

print(f"\n  All EDA plots saved in: {PLOT_DIR}/")
print("=" * 55)