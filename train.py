import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report
)

from preprocess import load_and_preprocess

# ─── PATHS ────────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join("data", "Loan Approval Prediction.csv")
MODEL_PATH = os.path.join("model", "loan_model.pkl")
PLOT_DIR   = "plots"
os.makedirs("model", exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

# ─── 1. LOAD & PREPROCESS ─────────────────────────────────────────────────────
# preprocess.py now returns X, y directly — no manual drop needed
X, y = load_and_preprocess(DATA_PATH)

print("=" * 55)
print("  TRAINING PIPELINE")
print("=" * 55)
print(f"\nFeatures used ({len(X.columns)}):")
for col in X.columns:
    print(f"  - {col}")

# ─── 2. TRAIN / TEST SPLIT ────────────────────────────────────────────────────
# stratify=y ensures both splits have the same class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # critical for imbalanced loan data
)
print(f"\n[split] Train : {X_train.shape[0]} samples")
print(f"[split] Test  : {X_test.shape[0]} samples")
print(f"[split] Train class dist:\n{y_train.value_counts()}")
print(f"[split] Test  class dist:\n{y_test.value_counts()}\n")

# ─── 3. DEFINE MODELS ─────────────────────────────────────────────────────────
# class_weight='balanced' handles imbalanced loan approval data automatically
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        random_state=42,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    ),
}

# ─── 4. TRAIN & EVALUATE ALL MODELS ──────────────────────────────────────────
results = {}

print("=" * 55)
print("  MODEL COMPARISON")
print("=" * 55)

for name, model in models.items():

    # --- Train ---
    model.fit(X_train, y_train)

    # --- Predict ---
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # --- Metrics ---
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_proba)

    # --- Cross-validation (5-fold) for reliability ---
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="f1")

    results[name] = {
        "model":    model,
        "acc":      acc,
        "prec":     prec,
        "rec":      rec,
        "f1":       f1,
        "auc":      auc,
        "cv_mean":  cv_scores.mean(),
        "cv_std":   cv_scores.std(),
        "y_pred":   y_pred,
        "y_proba":  y_proba,
    }

    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"{'─'*40}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  CV F1 (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Rejected (0)", "Approved (1)"]))

# ─── 5. COMPARISON TABLE ──────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  SUMMARY TABLE")
print("=" * 55)
print(f"\n{'Model':<22} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}")
print("-" * 55)
for name, r in results.items():
    print(f"{name:<22} {r['acc']:>6.4f} {r['prec']:>6.4f} "
          f"{r['rec']:>6.4f} {r['f1']:>6.4f} {r['auc']:>6.4f}")

# ─── 6. SELECT BEST MODEL (by F1 — better than accuracy for imbalanced data) ──
best_name  = max(results, key=lambda k: results[k]["f1"])
best_result = results[best_name]
best_model  = best_result["model"]

print(f"\n[best] Best model: {best_name}")
print(f"[best] F1 Score  : {best_result['f1']:.4f}")
print(f"[best] ROC-AUC   : {best_result['auc']:.4f}")

# ─── 7. PLOT: CONFUSION MATRIX (best model) ───────────────────────────────────
cm = confusion_matrix(y_test, best_result["y_pred"])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Rejected", "Approved"],
            yticklabels=["Rejected", "Approved"])
plt.title(f"Confusion Matrix — {best_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
cm_path = os.path.join(PLOT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"\n[plot] Confusion matrix saved → {cm_path}")

# ─── 8. PLOT: ROC CURVES (all models) ────────────────────────────────────────
plt.figure(figsize=(7, 5))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {r['auc']:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — All Models")
plt.legend(loc="lower right")
plt.tight_layout()
roc_path = os.path.join(PLOT_DIR, "roc_curve.png")
plt.savefig(roc_path, dpi=150)
plt.close()
print(f"[plot] ROC curve saved      → {roc_path}")

# ─── 9. PLOT: FEATURE IMPORTANCE (Random Forest only) ────────────────────────
if "Random Forest" in results:
    rf_model     = results["Random Forest"]["model"]
    importances  = rf_model.feature_importances_
    feat_names   = X.columns.tolist()

    # Sort descending
    sorted_idx   = np.argsort(importances)[::-1]
    top_n        = min(15, len(feat_names))

    plt.figure(figsize=(8, 5))
    plt.bar(range(top_n),
            importances[sorted_idx[:top_n]],
            color="steelblue")
    plt.xticks(range(top_n),
               [feat_names[i] for i in sorted_idx[:top_n]],
               rotation=45, ha="right", fontsize=9)
    plt.title("Feature Importance — Random Forest (Top 15)")
    plt.ylabel("Importance Score")
    plt.tight_layout()
    fi_path = os.path.join(PLOT_DIR, "feature_importance.png")
    plt.savefig(fi_path, dpi=150)
    plt.close()
    print(f"[plot] Feature importance saved → {fi_path}")

    print("\n[feature] Top 10 most important features:")
    for i in sorted_idx[:10]:
        print(f"  {feat_names[i]:<45} {importances[i]:.4f}")

# ─── 10. PLOT: MODEL COMPARISON BAR CHART ────────────────────────────────────
metrics     = ["acc", "prec", "rec", "f1", "auc"]
metric_lbls = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
x           = np.arange(len(metrics))
width       = 0.25
colors      = ["#4C72B0", "#55A868", "#C44E52"]

fig, ax = plt.subplots(figsize=(9, 5))
for i, (name, r) in enumerate(results.items()):
    vals = [r[m] for m in metrics]
    ax.bar(x + i * width, vals, width, label=name, color=colors[i], alpha=0.85)

ax.set_xticks(x + width)
ax.set_xticklabels(metric_lbls)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")
ax.set_title("Model Comparison — All Metrics")
ax.legend()
ax.axhline(y=0.9, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
plt.tight_layout()
cmp_path = os.path.join(PLOT_DIR, "model_comparison.png")
plt.savefig(cmp_path, dpi=150)
plt.close()
print(f"[plot] Model comparison saved   → {cmp_path}")

# ─── 11. SAVE BEST MODEL ──────────────────────────────────────────────────────
with open(MODEL_PATH, "wb") as f:
    pickle.dump(best_model, f)

print(f"\n[save] Best model ({best_name}) saved → {MODEL_PATH}")
print("\n✅ Training pipeline complete.")
print(f"   Plots saved in: {PLOT_DIR}/")
print(f"   Model saved at: {MODEL_PATH}")