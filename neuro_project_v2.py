"""
NEURO PROJECT v2.0 — ITMO STARS EDITION
EEG Mental State Classification & Clinical Diagnostic Figures

Requirements:
    pip install pandas numpy matplotlib seaborn scikit-learn shap xgboost joblib

Usage:
    python neuro_project_v2.py
"""

import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from telemetry_style import (
    BORDER,
    CLASS_COLORS,
    DIVERGING,
    INTENSITY,
    PRIMARY,
    SERIES,
    SURFACE,
    TICKS,
    TRACE_NAVY,
    TRACE_SLATE,
    TRACE_TEAL,
    apply_plot_theme,
    style_calibration_axes,
)

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb

    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("[WARN] XGBoost not installed. Install: pip install xgboost")

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARN] SHAP not installed. Install: pip install shap")

# ============================
# CONFIGURATION
# ============================
DATA_PATH = "mental-state.csv"
TARGET_COL = "Label"
SUBJECT_COL = None
RANDOM_STATE = 42
N_SPLITS = 5

TARGET_NAMES = {0: "Relax/Neutral", 1: "Concentration", 2: "Mental Fatigue"}
SHORT_CLASS_NAMES = ["Relax", "Conc.", "Fatigue"]

apply_plot_theme()
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 9

# ============================
# 1. LOAD DATA
# ============================
print("=" * 70)
print("NEURO PROJECT v2.0 — ITMO STARS EDITION")
print("=" * 70)

print(f"\n[1] Loading data from {DATA_PATH}...")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"'{DATA_PATH}' not found. Please place your mental-state.csv in the same folder."
    )

df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")

subject_candidates = [
    c
    for c in df.columns
    if c.lower()
    in ["subject", "subject_id", "user", "user_id", "participant", "id", "subjectid", "subj"]
]
if subject_candidates:
    SUBJECT_COL = subject_candidates[0]
    print(f"Auto-detected subject column: '{SUBJECT_COL}'")
else:
    print("No subject column detected. Using standard StratifiedKFold.")

exclude_cols = [TARGET_COL, "State_Name", SUBJECT_COL] if SUBJECT_COL else [TARGET_COL, "State_Name"]
feature_cols = [c for c in df.columns if c not in exclude_cols and c != TARGET_COL]
print(f"Feature columns: {len(feature_cols)}")

X = df[feature_cols].copy()
y = df[TARGET_COL].astype(int).copy()
groups = df[SUBJECT_COL].copy() if SUBJECT_COL else None

X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())

print("\nTarget distribution:")
print(y.value_counts().sort_index())

# ============================
# 2. EDA & VISUALIZATIONS (01 & 02)
# ============================
print("\n[2] Generating EDA visualizations...")
os.makedirs("output", exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 11.5), layout="constrained")

top_var_features = X.var().nlargest(20).index.tolist()
corr = X[top_var_features].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr,
    mask=mask,
    annot=False,
    cmap=DIVERGING,
    center=0,
    vmin=-1,
    vmax=1,
    ax=axes[0, 0],
    square=True,
    linewidths=0.35,
    linecolor=BORDER,
    cbar_kws={"shrink": 0.82, "label": "Pearson r"},
)
axes[0, 0].set_title("Top 20 Features Correlation Matrix")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(StandardScaler().fit_transform(X))
class_cmap = ListedColormap(CLASS_COLORS[: len(TARGET_NAMES)])
class_norm = BoundaryNorm(np.arange(class_cmap.N + 1) - 0.5, class_cmap.N)

for cls_id, cls_name in TARGET_NAMES.items():
    cls_mask = y.to_numpy() == cls_id
    axes[0, 1].scatter(
        X_pca[cls_mask, 0],
        X_pca[cls_mask, 1],
        color=CLASS_COLORS[cls_id],
        label=cls_name,
        alpha=0.65,
        s=24,
        edgecolors=SURFACE,
        linewidth=0.35,
    )
style_calibration_axes(axes[0, 1])
axes[0, 1].set_title(
    f"PCA 2D Projection (explained variance: {pca.explained_variance_ratio_.sum() * 100:.1f}%)"
)
axes[0, 1].set_xlabel("PC1")
axes[0, 1].set_ylabel("PC2")
axes[0, 1].legend(title="Mental state", frameon=True)

rng = np.random.default_rng(RANDOM_STATE)
if len(X) > 500:
    idx = rng.choice(len(X), 500, replace=False)
    X_tsne_sample, y_tsne_sample = X.iloc[idx], y.iloc[idx]
else:
    X_tsne_sample, y_tsne_sample = X, y

tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=min(30, len(X_tsne_sample) - 1))
X_tsne = tsne.fit_transform(StandardScaler().fit_transform(X_tsne_sample))
for cls_id, cls_name in TARGET_NAMES.items():
    cls_mask = y_tsne_sample.to_numpy() == cls_id
    axes[1, 0].scatter(
        X_tsne[cls_mask, 0],
        X_tsne[cls_mask, 1],
        color=CLASS_COLORS[cls_id],
        label=cls_name,
        alpha=0.72,
        s=26,
        edgecolors=SURFACE,
        linewidth=0.35,
    )
style_calibration_axes(axes[1, 0])
axes[1, 0].set_title("t-SNE 2D Manifold (n = 500)")
axes[1, 0].set_xlabel("t-SNE 1")
axes[1, 0].set_ylabel("t-SNE 2")
axes[1, 0].legend(title="Mental state", frameon=True)

variance = X.var().sort_values(ascending=False)
axes[1, 1].bar(
    range(min(20, len(variance))),
    variance.values[:20],
    color=TRACE_NAVY,
    edgecolor=BORDER,
)
style_calibration_axes(axes[1, 1], minor_x=False, minor_y=True)
axes[1, 1].xaxis.grid(False)
axes[1, 1].set_xticks(range(min(20, len(variance))))
axes[1, 1].set_xticklabels(variance.index[:20], rotation=45, ha="right", fontsize=7.5)
axes[1, 1].set_title("Top 20 Feature Variances")
axes[1, 1].set_ylabel("Variance")

fig.suptitle("EEG Feature Space Overview", fontsize=12, fontweight="semibold", color=PRIMARY)
plt.savefig("output/01_eda_overview.png", bbox_inches="tight")
plt.close(fig)
print("  Saved: output/01_eda_overview.png")

top6 = X.var().nlargest(6).index
fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
axes = axes.flatten()
for idx, feat in enumerate(top6):
    ax = axes[idx]
    for cls in sorted(y.unique()):
        subset = X.loc[y == cls, feat]
        color = CLASS_COLORS[int(cls)]
        label = TARGET_NAMES.get(int(cls), f"Class {int(cls)}")
        ax.hist(subset, bins=30, alpha=0.25, color=color, density=False)
        ax.hist(subset, bins=30, histtype="step", linewidth=1.35, color=color, label=label)
    style_calibration_axes(ax)
    ax.set_title(feat, fontsize=10)
    ax.set_ylabel("Epoch count")
    ax.legend(fontsize=7.5, frameon=True)
fig.suptitle(
    "Feature Distributions by Mental State (Top 6 by Variance)",
    fontsize=12,
    fontweight="semibold",
    color=PRIMARY,
)
plt.savefig("output/02_feature_distributions.png", bbox_inches="tight")
plt.close(fig)
print("  Saved: output/02_feature_distributions.png")

# ============================
# 3. FEATURE ENGINEERING
# ============================
print("\n[3] Feature Engineering...")
X_fe = X.copy()

band_cols = {}
for band in ["alpha", "beta", "theta", "gamma", "delta"]:
    band_cols[band] = [c for c in feature_cols if f"_{band}" in c.lower()]

if band_cols["alpha"] and band_cols["beta"]:
    X_fe["alpha_beta_ratio"] = X_fe[band_cols["alpha"]].mean(axis=1) / (
        X_fe[band_cols["beta"]].mean(axis=1) + 1e-8
    )
if band_cols["theta"] and band_cols["beta"]:
    X_fe["theta_beta_ratio"] = X_fe[band_cols["theta"]].mean(axis=1) / (
        X_fe[band_cols["beta"]].mean(axis=1) + 1e-8
    )
if band_cols["alpha"] and band_cols["theta"]:
    X_fe["alpha_theta_ratio"] = X_fe[band_cols["alpha"]].mean(axis=1) / (
        X_fe[band_cols["theta"]].mean(axis=1) + 1e-8
    )

if band_cols["beta"] and band_cols["alpha"] and band_cols["theta"]:
    X_fe["engagement_index"] = X_fe[band_cols["beta"]].mean(axis=1) / (
        X_fe[band_cols["alpha"]].mean(axis=1) + X_fe[band_cols["theta"]].mean(axis=1) + 1e-8
    )

X_pos = np.maximum(X_fe[feature_cols].values, 0)
sums = X_pos.sum(axis=1, keepdims=True) + 1e-8
p = X_pos / sums
X_fe["spectral_entropy"] = -np.sum(p * np.log(p + 1e-8), axis=1)

print(f"  Features after engineering: {X_fe.shape[1]} (was {X.shape[1]})")

# ============================
# 4. CV SETUP
# ============================
print("\n[4] Setting up Cross-Validation...")
if groups is not None and groups.nunique() > 5:
    try:
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        print(f"  Using StratifiedGroupKFold (subjects={groups.nunique()})")
        cv_strategy = "group"
    except Exception:
        cv = GroupKFold(n_splits=N_SPLITS)
        print(f"  Using GroupKFold (subjects={groups.nunique()})")
        cv_strategy = "group"
else:
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    print("  Using StratifiedKFold (no subject info)")
    cv_strategy = "standard"

# ============================
# 5. MODELS DEFINITION
# ============================
print("\n[5] Defining Models...")
models = {}

models["LogisticRegression"] = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, C=1.0)),
])

models["RandomForest"] = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced",
)

if XGB_AVAILABLE:
    models["XGBoost"] = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="mlogloss",
    )

# ============================
# 6. CROSS-VALIDATION TRAINING
# ============================
print("\n[6] Running Cross-Validation...")
results = {}
all_predictions = {}

for name, model in models.items():
    print(f"\n  Training {name}...")
    fold_accs, fold_f1s, fold_kappas = [], [], []
    all_fold_preds, all_fold_true = [], []

    splits = cv.split(X_fe, y, groups) if cv_strategy == "group" else cv.split(X_fe, y)
    for fold_idx, (train_idx, val_idx) in enumerate(splits, 1):
        X_train, X_val = X_fe.iloc[train_idx], X_fe.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average="weighted")
        kappa = cohen_kappa_score(y_val, preds)

        fold_accs.append(acc)
        fold_f1s.append(f1)
        fold_kappas.append(kappa)
        all_fold_preds.extend(preds)
        all_fold_true.extend(y_val.values)

    results[name] = {
        "accuracy": np.mean(fold_accs),
        "f1": np.mean(fold_f1s),
        "kappa": np.mean(fold_kappas),
        "accuracy_std": np.std(fold_accs),
    }
    all_predictions[name] = (np.array(all_fold_true), np.array(all_fold_preds))
    print(
        f"  -> {name}: {results[name]['accuracy'] * 100:.2f}% "
        f"(+/- {results[name]['accuracy_std'] * 100:.2f}%)"
    )

# ============================
# 7. RESULTS SUMMARY & DIAGNOSTIC FIGURES (03, 04, 05, 06)
# ============================
print("\n" + "=" * 70)
print("FINAL CV RESULTS")
print("=" * 70)
for name, res in sorted(results.items(), key=lambda x: x[1]["accuracy"], reverse=True):
    print(
        f"{name:<20} Accuracy: {res['accuracy'] * 100:.2f}% | "
        f"F1: {res['f1'] * 100:.2f}% | Kappa: {res['kappa']:.4f}"
    )

best_model_name = max(results, key=lambda x: results[x]["accuracy"])
print(f"\nBest model by CV: {best_model_name} ({results[best_model_name]['accuracy'] * 100:.2f}%)")

print("\n[7] Generating model comparison, feature importance, and SHAP plots...")

# 03_model_comparison.png
fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5), layout="constrained")
model_names = list(results.keys())
model_colors = [
    TRACE_TEAL if n == best_model_name else (TRACE_NAVY if n == "RandomForest" else TRACE_SLATE)
    for n in model_names
]

ax_acc = axes[0, 0]
accs = [results[n]["accuracy"] * 100 for n in model_names]
stds = [results[n]["accuracy_std"] * 100 for n in model_names]
bars = ax_acc.bar(
    model_names,
    accs,
    yerr=stds,
    color=model_colors,
    edgecolor=BORDER,
    capsize=4,
    width=0.52,
    error_kw={"ecolor": TICKS, "elinewidth": 1.1},
)
style_calibration_axes(ax_acc, minor_x=False, minor_y=True)
ax_acc.xaxis.grid(False)
ax_acc.set_ylabel("Accuracy (%)")
ax_acc.set_ylim(88, 102)
ax_acc.set_title("5-Fold Stratified CV Accuracy")
for bar, acc, std in zip(bars, accs, stds):
    ax_acc.text(
        bar.get_x() + bar.get_width() / 2.0,
        acc + std + 0.35,
        f"{acc:.2f}%",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="semibold",
        color=PRIMARY,
    )

ax_fk = axes[0, 1]
f1s = [results[n]["f1"] * 100 for n in model_names]
kappas = [results[n]["kappa"] for n in model_names]
ax_fk.scatter(kappas, f1s, s=160, c=model_colors, edgecolors=PRIMARY, linewidth=0.9, zorder=5)
for i, mname in enumerate(model_names):
    offset_y = -13 if i == len(model_names) - 1 else 9
    ax_fk.annotate(
        f"{mname} ({f1s[i]:.2f}%)",
        (kappas[i], f1s[i]),
        textcoords="offset points",
        xytext=(0, offset_y),
        ha="center",
        fontsize=8.5,
        color=PRIMARY,
    )
style_calibration_axes(ax_fk)
ax_fk.set_xlabel("Cohen Kappa")
ax_fk.set_ylabel("Weighted F1-Score (%)")
ax_fk.set_xlim(min(kappas) - 0.015, max(kappas) + 0.015)
ax_fk.set_ylim(min(f1s) - 0.8, min(100.0, max(f1s) + 0.8))
ax_fk.set_title("F1-Score vs Cohen Kappa")

ax_metrics = axes[0, 2]
x_pos = np.arange(len(model_names))
width = 0.25
ax_metrics.bar(x_pos - width, accs, width, label="Accuracy (%)", color=TRACE_NAVY, edgecolor=BORDER)
ax_metrics.bar(x_pos, f1s, width, label="Weighted F1 (%)", color=TRACE_TEAL, edgecolor=BORDER)
ax_metrics.bar(
    x_pos + width,
    [k * 100 for k in kappas],
    width,
    label="Kappa × 100",
    color=TRACE_SLATE,
    edgecolor=BORDER,
)
style_calibration_axes(ax_metrics, minor_x=False, minor_y=True)
ax_metrics.xaxis.grid(False)
ax_metrics.set_xticks(x_pos)
ax_metrics.set_xticklabels(model_names)
ax_metrics.set_ylim(88, 103.5)
ax_metrics.set_ylabel("Score")
ax_metrics.set_title("Cross-Validation Metric Comparison")
ax_metrics.legend(fontsize=7.5, loc="upper left", ncol=3, frameon=True)

for idx, mname in enumerate(model_names[:3]):
    ax_cm = axes[1, idx]
    y_true, y_pred = all_predictions[mname]
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=INTENSITY,
        cbar=False,
        ax=ax_cm,
        linewidths=0.6,
        linecolor=BORDER,
        xticklabels=SHORT_CLASS_NAMES,
        yticklabels=SHORT_CLASS_NAMES,
        annot_kws={"size": 10},
    )
    ax_cm.set_title(f"{mname} · Acc {results[mname]['accuracy'] * 100:.2f}%")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")

fig.suptitle(
    "Row-Level 5-Fold Stratified CV Benchmark (seed = 42)",
    fontsize=12,
    fontweight="semibold",
    color=PRIMARY,
)
plt.savefig("output/03_model_comparison.png", bbox_inches="tight")
plt.close(fig)
print("  Saved: output/03_model_comparison.png")

# 04_feature_importance.png
fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
if "RandomForest" in models:
    rf_full = models["RandomForest"]
    rf_full.fit(X_fe, y)
    rf_imp = pd.Series(rf_full.feature_importances_, index=X_fe.columns).sort_values(ascending=False)
    top_rf = rf_imp.head(15)
    axes[0].barh(range(len(top_rf)), top_rf.values, color=TRACE_NAVY, edgecolor=BORDER, height=0.62)
    style_calibration_axes(axes[0], minor_x=True, minor_y=False)
    axes[0].yaxis.grid(False)
    axes[0].set_yticks(range(len(top_rf)))
    axes[0].set_yticklabels(top_rf.index, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_title("Random Forest Feature Importance (Top 15)")
    axes[0].set_xlabel("Mean decrease in impurity")

if XGB_AVAILABLE and "XGBoost" in models:
    xgb_imp_model = models["XGBoost"]
    xgb_imp_model.fit(X_fe, y)
    xgb_imp = pd.Series(xgb_imp_model.feature_importances_, index=X_fe.columns).sort_values(
        ascending=False
    )
    top_xgb = xgb_imp.head(15)
    axes[1].barh(range(len(top_xgb)), top_xgb.values, color=TRACE_TEAL, edgecolor=BORDER, height=0.62)
    style_calibration_axes(axes[1], minor_x=True, minor_y=False)
    axes[1].yaxis.grid(False)
    axes[1].set_yticks(range(len(top_xgb)))
    axes[1].set_yticklabels(top_xgb.index, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_title("XGBoost Feature Importance (Top 15)")
    axes[1].set_xlabel("Gain importance")

fig.suptitle("Ensemble Feature Importance Comparison", fontsize=12, fontweight="semibold", color=PRIMARY)
plt.savefig("output/04_feature_importance.png", bbox_inches="tight")
plt.close(fig)
print("  Saved: output/04_feature_importance.png")

# ============================
# 8. SAVING ARTIFACTS FOR FASTAPI
# ============================
print("\n[8] Training best model on FULL dataset & Exporting artifacts...")
os.makedirs("models", exist_ok=True)

final_scaler = StandardScaler()
X_fe_scaled = final_scaler.fit_transform(X_fe)

if best_model_name == "XGBoost":
    final_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    final_model.fit(X_fe, y)
elif best_model_name == "RandomForest":
    final_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    final_model.fit(X_fe, y)
else:
    final_model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    final_model.fit(X_fe_scaled, y)

# 05_shap_importance.png & 06_shap_summary.png
if SHAP_AVAILABLE and XGB_AVAILABLE and "XGBoost" in models:
    print("\n[9] Generating SHAP explainability figures...")
    shap_model = final_model if best_model_name == "XGBoost" else models["XGBoost"]
    X_sample = X_fe.iloc[:200]
    explainer = shap.TreeExplainer(shap_model)
    shap_values = np.asarray(explainer.shap_values(X_sample))

    # Normalize shape to (n_samples, n_features, n_classes)
    if shap_values.ndim == 2:
        shap_values = shap_values[:, :, np.newaxis]

    mean_abs_per_class = np.abs(shap_values).mean(axis=0)  # (n_features, n_classes)
    total_importance = mean_abs_per_class.sum(axis=1)
    top20_idx = np.argsort(total_importance)[::-1][:20]
    top20_names = [X_fe.columns[i] for i in top20_idx]

    fig, ax = plt.subplots(figsize=(10, 7.6), layout="constrained")
    y_pos = np.arange(len(top20_idx))
    left_accum = np.zeros(len(top20_idx))
    for cls_idx in range(mean_abs_per_class.shape[1]):
        vals = mean_abs_per_class[top20_idx, cls_idx]
        ax.barh(
            y_pos,
            vals,
            left=left_accum,
            color=CLASS_COLORS[cls_idx % len(CLASS_COLORS)],
            edgecolor=BORDER,
            linewidth=0.45,
            height=0.68,
            label=TARGET_NAMES.get(cls_idx, f"Class {cls_idx}"),
        )
        left_accum += vals
    style_calibration_axes(ax, minor_x=True, minor_y=False)
    ax.yaxis.grid(False)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top20_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("mean(|SHAP value|) — average impact on model output magnitude")
    ax.set_title("Global SHAP Feature Importance (XGBoost)")
    ax.legend(title="Mental state", loc="lower right", frameon=True)
    plt.savefig("output/05_shap_importance.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: output/05_shap_importance.png")

    # 06_shap_summary.png — 3-panel clinical beeswarm across all target classes
    fig = plt.figure(figsize=(16, 6.6))
    for cls_idx in range(min(3, shap_values.shape[2])):
        ax = fig.add_subplot(1, 3, cls_idx + 1)
        plt.sca(ax)
        shap.summary_plot(
            shap_values[:, :, cls_idx],
            X_sample,
            max_display=12,
            show=False,
            plot_size=None,
            color_bar=(cls_idx == min(3, shap_values.shape[2]) - 1),
            cmap=DIVERGING,
            axis_color=TICKS,
        )
        style_calibration_axes(ax, minor_x=True, minor_y=False)
        ax.axvline(0.0, color=TICKS, linewidth=0.9, linestyle="--", zorder=2)
        ax.set_title(TARGET_NAMES.get(cls_idx, f"Class {cls_idx}"), fontsize=10.5, pad=8)
        ax.set_xlabel("SHAP value (impact on class log-odds)", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(
        "SHAP Feature Polarity & Class Attribution (XGBoost)",
        fontsize=12.5,
        fontweight="semibold",
        color=PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.11, right=0.95, wspace=0.52)
    plt.savefig("output/06_shap_summary.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: output/06_shap_summary.png")

joblib.dump(final_model, "models/model.pkl")
joblib.dump(final_scaler, "models/scaler.pkl")

meta_data = {
    "best_model": best_model_name,
    "cv_accuracy": round(float(results[best_model_name]["accuracy"]), 4),
    "feature_names": list(X_fe.columns),
    "target_names": TARGET_NAMES,
}

with open("models/model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta_data, f, ensure_ascii=False, indent=2)

print("  Saved: models/model.pkl")
print("  Saved: models/scaler.pkl")
print("  Saved: models/model_meta.json")
print("\nModel artifacts saved. The API is ready for inference.")
