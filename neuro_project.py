import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from telemetry_style import (
    BORDER,
    INTENSITY,
    PRIMARY,
    SERIES,
    TRACE_NAVY,
    TRACE_TEAL,
    apply_plot_theme,
    style_calibration_axes,
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, accuracy_score

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

apply_plot_theme()

print("Loading dataset...")
try:
    df = pd.read_csv('mental-state.csv')
except FileNotFoundError:
    print("Error: 'mental-state.csv' not found in current directory.")
    exit()

print(f"Dataset shape: {df.shape[0]} samples, {df.shape[1] - 1} features.")

target_mapping = {0.0: 'Relax/Neutral', 1.0: 'Concentration', 2.0: 'Mental Fatigue'}
df['State_Name'] = df['Label'].map(target_mapping)

X = df.drop(columns=['Label', 'State_Name'])
y = df['Label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining models...")
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

if XGB_AVAILABLE:
    models["XGBoost"] = XGBClassifier(
        n_estimators=100, random_state=42, n_jobs=-1, eval_metric='mlogloss'
    )

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100
    results[name] = acc
    print(f"  {name} - Accuracy: {acc:.2f}%")

best_model_name = max(results, key=results.get)
best_accuracy = results[best_model_name]

print("-" * 40)
print(f"Best model: {best_model_name} ({best_accuracy:.2f}%)")
print("-" * 40)

print("\nFeature importance analysis...")
rf_model = models["Random Forest"]
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

print("Top 5 features:")
for i in range(5):
    col_name = X.columns[indices[i]]
    val = importances[indices[i]] * 100
    print(f"  {i+1}. {col_name}: {val:.2f}%")

print("\nSaving plots...")
try:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')

    bar_colors = [TRACE_TEAL if k == best_model_name else SERIES[i % len(SERIES)] for i, k in enumerate(results)]
    bars = axes[0].bar(
        list(results.keys()), list(results.values()),
        color=bar_colors, width=0.44, edgecolor=BORDER
    )
    style_calibration_axes(axes[0], minor_x=False, minor_y=True)
    axes[0].xaxis.grid(False)
    axes[0].set_title('Model Accuracy Comparison')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_ylim(0, 110)
    for bar in bars:
        height = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0, height + 1.5,
            f'{height:.2f}%', ha='center', va='bottom', fontsize=9, color=PRIMARY
        )

    top_k = 10
    top_indices = indices[:top_k][::-1]
    axes[1].barh(range(top_k), importances[top_indices], color=TRACE_NAVY, edgecolor=BORDER, height=0.6)
    style_calibration_axes(axes[1], minor_x=True, minor_y=False)
    axes[1].yaxis.grid(False)
    axes[1].set_yticks(range(top_k))
    axes[1].set_yticklabels([X.columns[i] for i in top_indices], fontsize=9)
    axes[1].set_xlabel('Importance score')
    axes[1].set_title('Top 10 Feature Importances')

    plt.savefig('itmo_neuro_report.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("Saved 'itmo_neuro_report.png'")

    fig_cm, ax_cm = plt.subplots(figsize=(7, 5), layout='constrained')
    best_model = models[best_model_name]
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap=INTENSITY, cbar=False, ax=ax_cm,
        linewidths=0.6, linecolor=BORDER,
        xticklabels=list(target_mapping.values()),
        yticklabels=list(target_mapping.values()),
        annot_kws={"size": 11}
    )
    ax_cm.set_title(f'Confusion Matrix ({best_model_name})')
    ax_cm.set_xlabel('Predicted')
    ax_cm.set_ylabel('Actual')
    plt.savefig('confusion_matrix_itmo.png', dpi=300, bbox_inches='tight')
    plt.close(fig_cm)
    print("Saved 'confusion_matrix_itmo.png'")

except Exception as e:
    print(f"Error during visualization: {e}")

print("\nProcess finished.")
