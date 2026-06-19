"""
SmartContainer Risk Engine  — Training Pipeline

Changes from v1:
  1. Custom class weights: Critical=50x, Low Risk=4x, Clear=1x
     (Maximises Recall_Critical without destroying other classes)
  2. Two-stage training: Isolation Forest first → score fed into classifier
  3. Full evaluation metrics: Macro F1, F1_Critical, Recall_Critical,
     Weighted F1, per-class report, confusion matrix
  4. Saves evaluation_report.txt for judges
"""
import sys, os, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, recall_score, precision_score
)
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from feature_engineering import (
    load_data, engineer_features,
    build_importer_risk_profile, build_origin_risk_profile,
    FEATURE_COLUMNS, FEATURE_COLUMNS_BASE
)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.abspath(os.path.join(BASE, ".."))

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "Historical_Data.csv")
MDL_PATH = os.path.join(PROJECT_ROOT, "models")
OUT_PATH = os.path.join(PROJECT_ROOT, "outputs")

os.makedirs(MDL_PATH, exist_ok=True)
os.makedirs(OUT_PATH, exist_ok=True)
# ── Label maps ────────────────────────────────────────────────────────────────
LABEL_MAP     = {'Clear': 0, 'Low Risk': 1, 'Critical': 2}
LABEL_MAP_INV = {0: 'Clear', 1: 'Low Risk', 2: 'Critical'}
CLASS_NAMES   = ['Clear', 'Low Risk', 'Critical']

# ── Custom class weights (mentor requirement: focus on Critical) ───────────────
#   Clear=1, Low Risk=4, Critical=50
#   Rationale: Critical is ~1% of data; 50x weight means the model is
#   aggressively penalised for missing a Critical — maximises Recall_Critical
#   while keeping Macro F1 high across all 3 classes
CUSTOM_CLASS_WEIGHTS = {0: 1, 1: 4, 2: 50}


def compute_sample_weights(y):
    return np.array([CUSTOM_CLASS_WEIGHTS[label] for label in y])


def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def save_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=ax, annot_kws={'size': 12, 'weight': 'bold'})
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('Actual Label', fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_PATH, filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   → Saved: {filename}")


def train():
    print_section("SmartContainer Risk Engine v2 — Model Training")

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    print("\n[1/7] Loading Historical Data...")
    df = load_data(DATA_PATH)
    print(f"      Loaded {len(df):,} rows × {len(df.columns)} columns")

    # ── Step 2: Build risk profiles ───────────────────────────────────────────
    print("\n[2/7] Building importer & origin risk profiles...")
    imp_profile  = build_importer_risk_profile(df)
    orig_profile = build_origin_risk_profile(df)
    print(f"      Importers profiled: {len(imp_profile):,}")
    print(f"      Countries profiled: {len(orig_profile):,}")

    # ── Step 3: Engineer base features (without iso score yet) ───────────────
    print("\n[3/7] Engineering base features...")
    feat_df = engineer_features(df, imp_profile, orig_profile, iso_forest=None)
    df['label'] = df['Clearance_Status'].map(LABEL_MAP)
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)

    X_base = feat_df[FEATURE_COLUMNS_BASE].values
    y      = df['label'].values

    print(f"      Feature matrix: {X_base.shape[0]:,} × {X_base.shape[1]}")
    print(f"\n      Class distribution:")
    for lbl, name in LABEL_MAP_INV.items():
        n = (y == lbl).sum()
        print(f"        {name:<12}: {n:>6,}  ({n/len(y)*100:.1f}%)")

    # ── Step 4: Train/Val split ───────────────────────────────────────────────
    X_base_tr, X_base_val, y_tr, y_val = train_test_split(
        X_base, y, test_size=0.2, stratify=y, random_state=42)

    # ── Step 5: Train Isolation Forest on training split only ────────────────
    #   Then add its score as a feature to BOTH train and val sets.
    #   This prevents data leakage while making anomaly detection inform risk prediction.
    print("\n[4/7] Training Isolation Forest (anomaly detection)...")
    iso = IsolationForest(
        n_estimators=300,
        contamination=0.05,   # ~5% of containers expected to be anomalous
        max_samples='auto',
        random_state=42,
        n_jobs=-1
    )
    iso.fit(X_base_tr)

    iso_scores_tr  = iso.decision_function(X_base_tr).reshape(-1, 1)
    iso_scores_val = iso.decision_function(X_base_val).reshape(-1, 1)

    # Full feature matrix = base features + iso anomaly score
    X_tr  = np.column_stack([X_base_tr,  iso_scores_tr])
    X_val = np.column_stack([X_base_val, iso_scores_val])
    print(f"      IsoForest trained. Final feature matrix: {X_tr.shape[1]} features")
    print(f"      Anomalies detected in training set: "
          f"{(iso.predict(X_base_tr) == -1).sum():,}")

    # ── Step 6: Train main classifier with custom class weights ──────────────
    print("\n[5/7] Training HistGradientBoosting classifier...")
    print(f"      Class weights → Clear:1 | Low Risk:4 | Critical:50")
    sample_weights = compute_sample_weights(y_tr)

    model = HistGradientBoostingClassifier(
        max_iter=500,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=15,
        l2_regularization=0.1,
        class_weight=None,          # We handle weights via sample_weight
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=42,
    )
    model.fit(X_tr, y_tr, sample_weight=sample_weights)
    print(f"      Converged at iteration: {model.n_iter_}")

    # ── Step 7: Full evaluation ───────────────────────────────────────────────
    print("\n[6/7] Evaluating on validation set...")
    y_pred  = model.predict(X_val)
    y_proba = model.predict_proba(X_val)

    macro_f1    = f1_score(y_val, y_pred, average='macro')
    weighted_f1 = f1_score(y_val, y_pred, average='weighted')
    f1_per_class= f1_score(y_val, y_pred, average=None, labels=[0,1,2])
    recall_per  = recall_score(y_val, y_pred, average=None, labels=[0,1,2])
    prec_per    = precision_score(y_val, y_pred, average=None, labels=[0,1,2], zero_division=0)

    f1_critical     = f1_per_class[2]
    recall_critical = recall_per[2]
    prec_critical   = prec_per[2]

    # ROC-AUC
    y_val_bin = label_binarize(y_val, classes=[0, 1, 2])
    try:
        auc = roc_auc_score(y_val_bin, y_proba, multi_class='ovr', average='macro')
    except Exception:
        auc = 0.0

    print(f"\n  ┌─────────────────────────────────────────────┐")
    print(f"  │         EVALUATION METRICS (VAL SET)        │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │  Macro F1       (primary)  : {macro_f1:.4f}         │")
    print(f"  │  Weighted F1               : {weighted_f1:.4f}         │")
    print(f"  │  ROC-AUC (macro OvR)       : {auc:.4f}         │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │  F1_Critical    (key)      : {f1_critical:.4f}         │")
    print(f"  │  Recall_Critical (key)     : {recall_critical:.4f}         │")
    print(f"  │  Precision_Critical        : {prec_critical:.4f}         │")
    print(f"  └─────────────────────────────────────────────┘")

    print(f"\n  Per-class breakdown:")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*52}")
    for i, name in enumerate(CLASS_NAMES):
        n = (y_val == i).sum()
        print(f"  {name:<12} {prec_per[i]:>10.4f} {recall_per[i]:>10.4f} "
              f"{f1_per_class[i]:>10.4f} {n:>10,}")

    # Confusion matrix
    save_confusion_matrix(y_val, y_pred,
                         'Confusion Matrix — Validation Set',
                         'confusion_matrix_train.png')

    # Feature importance chart
    if hasattr(model, 'feature_importances_'):
        imp = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
        imp = imp.sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(10, 7))
        colors = ['#e74c3c' if v == imp.max() else '#3498db' if v > imp.median()
                  else '#7f8c8d' for v in imp.values]
        imp.plot(kind='barh', ax=ax, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_title('Feature Importance — SmartContainer Risk Engine v2',
                     fontsize=13, fontweight='bold', pad=12)
        ax.set_xlabel('Importance Score', fontsize=11)
        for i, (val, _) in enumerate(zip(imp.values, imp.index)):
            ax.text(val + 0.001, i, f'{val:.4f}', va='center', fontsize=8, color='#555')
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_PATH, 'feature_importance.png'), dpi=150)
        plt.close()
        print("   → Saved: feature_importance.png")

    # ── Step 8: Save evaluation report ───────────────────────────────────────
    print("\n[7/7] Saving model and evaluation report...")
    report_lines = [
        "=" * 60,
        "  SmartContainer Risk Engine v2 — Evaluation Report",
        "=" * 60,
        "",
        "DATASET",
        f"  Training rows     : {len(X_tr):,}",
        f"  Validation rows   : {len(X_val):,}",
        f"  Features used     : {X_tr.shape[1]}",
        "",
        "MODEL",
        "  Primary           : HistGradientBoostingClassifier",
        "  Anomaly Detector  : IsolationForest (contamination=0.05)",
        "  Class Weights     : Clear=1, Low Risk=4, Critical=50",
        "  Strategy          : ISO score fed as feature into classifier",
        "",
        "EVALUATION METRICS (VALIDATION SET)",
        f"  Macro F1          : {macro_f1:.4f}   <- PRIMARY METRIC",
        f"  Weighted F1       : {weighted_f1:.4f}",
        f"  ROC-AUC (OvR)     : {auc:.4f}",
        "",
        "  CRITICAL CLASS (key focus per mentor guidance)",
        f"  F1_Critical       : {f1_critical:.4f}",
        f"  Recall_Critical   : {recall_critical:.4f}   <- catches missed cases",
        f"  Precision_Critical: {prec_critical:.4f}",
        "",
        "PER-CLASS BREAKDOWN",
        f"  {'Class':<12} {'Precision':>12} {'Recall':>12} {'F1':>12}",
        f"  {'-'*50}",
    ]
    for i, name in enumerate(CLASS_NAMES):
        report_lines.append(
            f"  {name:<12} {prec_per[i]:>12.4f} {recall_per[i]:>12.4f} {f1_per_class[i]:>12.4f}")
    report_lines += [
        "",
        "CONFUSION MATRIX (rows=Actual, cols=Predicted)",
    ]
    cm = confusion_matrix(y_val, y_pred)
    report_lines.append(f"  {'':>12} {'Clear':>10} {'Low Risk':>10} {'Critical':>10}")
    for i, name in enumerate(CLASS_NAMES):
        report_lines.append(
            f"  {name:<12} {cm[i][0]:>10} {cm[i][1]:>10} {cm[i][2]:>10}")
    report_lines += ["", "=" * 60]

    report_text = "\n".join(report_lines)
    with open(os.path.join(OUT_PATH, 'evaluation_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report_text)
    print("   → Saved: evaluation_report.txt")

    # ── Save model artifacts ──────────────────────────────────────────────────
    artifacts = {
        'model':            model,
        'iso_forest':       iso,
        'importer_profile': imp_profile,
        'origin_profile':   orig_profile,
        'metrics': {
            'macro_f1':         round(macro_f1, 4),
            'weighted_f1':      round(weighted_f1, 4),
            'f1_critical':      round(f1_critical, 4),
            'recall_critical':  round(recall_critical, 4),
            'precision_critical': round(prec_critical, 4),
            'roc_auc':          round(auc, 4),
        }
    }
    with open(os.path.join(MDL_PATH, 'risk_engine_v2.pkl'), 'wb') as f:
        pickle.dump(artifacts, f)
    print("   → Saved: models/risk_engine_v2.pkl")

    print(f"\n✅ Training complete!")
    print(f"   Macro F1={macro_f1:.4f}  |  F1_Critical={f1_critical:.4f}"
          f"  |  Recall_Critical={recall_critical:.4f}")
    return artifacts


if __name__ == '__main__':
    train()
