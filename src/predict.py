"""
SmartContainer Risk Engine v2 — Batch Prediction Engine
Now includes Origin_Country, Destination_Port, Destination_Country in output
for world map and port charts in the dashboard.
"""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from feature_engineering import (
    load_data, engineer_features, normalize_columns,
    FEATURE_COLUMNS, FEATURE_COLUMNS_BASE
)
from explainability import generate_explanation

BASE      = os.path.dirname(os.path.abspath(__file__))
MDL_PATH  = os.path.join(BASE, '../models/risk_engine_v2.pkl')
DATA_PATH = os.path.join(BASE, '../data/Real_Time_Data.csv')
OUT_PATH  = os.path.join(BASE, '../outputs/')
os.makedirs(OUT_PATH, exist_ok=True)

LABEL_MAP     = {'Clear': 0, 'Low Risk': 1, 'Critical': 2}
LABEL_MAP_INV = {0: 'Clear', 1: 'Low Risk', 2: 'Critical'}
CLASS_NAMES   = ['Clear', 'Low Risk', 'Critical']


def compute_risk_score(proba: np.ndarray) -> float:
    return float(np.clip(proba[2] * 100 + proba[1] * 30, 0, 100))


def save_confusion_matrix(y_true, y_pred, title, filename):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=ax, annot_kws={'size': 12, 'weight': 'bold'})
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('Actual Label', fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_PATH, filename), dpi=150, bbox_inches='tight')
    plt.close()


def predict(data_path=None):
    print("=" * 60)
    print("  SmartContainer Risk Engine v2 — Batch Prediction")
    print("=" * 60)

    print("\n[1/5] Loading model artifacts...")
    with open(MDL_PATH, 'rb') as f:
        art = pickle.load(f)
    model        = art['model']
    iso_forest   = art['iso_forest']
    imp_profile  = art['importer_profile']
    orig_profile = art['origin_profile']
    train_metrics= art.get('metrics', {})
    print(f"      Model loaded. Train Macro F1={train_metrics.get('macro_f1','?')}")

    path = data_path or DATA_PATH
    print(f"\n[2/5] Loading data: {os.path.basename(path)}...")
    df_raw = load_data(path)
    before = len(df_raw)
    df_raw = df_raw.dropna(how="all").reset_index(drop=True)
    dropped = before - len(df_raw)
    print(f"      {len(df_raw):,} containers to score (dropped {dropped} empty rows).")

    print("\n[3/5] Engineering features + computing anomaly scores...")
    feat_df = engineer_features(df_raw, imp_profile, orig_profile, iso_forest)
    X = feat_df[FEATURE_COLUMNS].values

    print("\n[4/5] Running ML predictions...")
    y_proba   = model.predict_proba(X)
    y_pred    = model.predict(X)
    iso_flags = iso_forest.predict(feat_df[FEATURE_COLUMNS_BASE].values)
    iso_scores= iso_forest.decision_function(feat_df[FEATURE_COLUMNS_BASE].values)

    results = []
    for i in range(len(df_raw)):
        risk_level   = LABEL_MAP_INV[int(y_pred[i])]
        risk_score   = compute_risk_score(y_proba[i])
        anomaly_flag = int(iso_flags[i] == -1)
        iso_score    = float(iso_scores[i])

        raw_row  = df_raw.iloc[i].to_dict()
        feat_row = feat_df.iloc[i].to_dict()

        explanation = generate_explanation(
            row=raw_row, feat_row=feat_row,
            risk_level=risk_level, risk_score=risk_score,
            anomaly_flag=anomaly_flag, iso_score=iso_score
        )

        results.append({
            'Container_ID':        df_raw.iloc[i].get('Container_ID', i),
            'Risk_Score':          round(risk_score, 2),
            'Risk_Level':          risk_level,
            'Anomaly_Flag':        anomaly_flag,
            'P_Clear':             round(float(y_proba[i][0]), 4),
            'P_Low_Risk':          round(float(y_proba[i][1]), 4),
            'P_Critical':          round(float(y_proba[i][2]), 4),
            'Explanation_Summary': explanation,
            # Extra columns for dashboard charts
            'Origin_Country':      str(raw_row.get('Origin_Country', '')),
            'Destination_Port':    str(raw_row.get('Destination_Port', '')),
            'Destination_Country': str(raw_row.get('Destination_Country', '')),
            'Trade_Regime':        str(raw_row.get('Trade_Regime', '')),
            'Shipping_Line':       str(raw_row.get('Shipping_Line', '')),
            'Declaration_Date':    str(raw_row.get('Declaration_Date', '')),
        })

    results_df = pd.DataFrame(results)

    print("\n[5/5] Evaluating against ground truth labels...")
    if 'Clearance_Status' in df_raw.columns:
        from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix
        y_true = df_raw['Clearance_Status'].map(LABEL_MAP).fillna(-1).astype(int)
        mask   = y_true >= 0
        yt, yp = y_true[mask].values, y_pred[mask]

        macro_f1        = f1_score(yt, yp, average='macro')
        weighted_f1     = f1_score(yt, yp, average='weighted')
        f1_per          = f1_score(yt, yp, average=None, labels=[0,1,2])
        recall_per      = recall_score(yt, yp, average=None, labels=[0,1,2])
        prec_per        = precision_score(yt, yp, average=None, labels=[0,1,2], zero_division=0)

        f1_critical     = f1_per[2]
        recall_critical = recall_per[2]
        prec_critical   = prec_per[2]

        print(f"\n  Macro F1={macro_f1:.4f} | F1_Critical={f1_critical:.4f} | Recall_Critical={recall_critical:.4f}")

        results_df['Ground_Truth'] = df_raw['Clearance_Status'].values
        results_df['Correct']      = (results_df['Risk_Level'] == results_df['Ground_Truth']).astype(int)

        save_confusion_matrix(yt, yp, 'Confusion Matrix — Real-Time Data', 'confusion_matrix_realtime.png')

        level_counts = results_df['Risk_Level'].value_counts()
        colors_pie = {'Critical': '#e74c3c', 'Low Risk': '#f39c12', 'Clear': '#27ae60'}
        fig, ax = plt.subplots(figsize=(6, 5))
        wedges, texts, autotexts = ax.pie(
            [level_counts.get(l, 0) for l in CLASS_NAMES],
            labels=CLASS_NAMES, autopct='%1.1f%%',
            colors=[colors_pie[l] for l in CLASS_NAMES],
            startangle=90, pctdistance=0.78,
            wedgeprops={'linewidth': 2.5, 'edgecolor': 'white'})
        for at in autotexts:
            at.set_fontweight('bold'); at.set_fontsize(10)
        ax.set_title(f'Risk Level Distribution\n({len(results_df):,} containers)', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_PATH, 'risk_distribution.png'), dpi=150)
        plt.close()

        report_lines = [
            "=" * 60,
            "  SmartContainer Risk Engine v2 — Real-Time Evaluation",
            "=" * 60, "",
            f"  Total containers scored : {len(results_df):,}", "",
            "  PRIMARY METRIC",
            f"  Macro F1                : {macro_f1:.4f}",
            f"  Weighted F1             : {weighted_f1:.4f}", "",
            "  CRITICAL CLASS (mentor focus)",
            f"  F1_Critical             : {f1_critical:.4f}",
            f"  Recall_Critical         : {recall_critical:.4f}",
            f"  Precision_Critical      : {prec_critical:.4f}", "",
            "  PER-CLASS BREAKDOWN",
            f"  {'Class':<12} {'Precision':>12} {'Recall':>12} {'F1':>12}",
            f"  {'-'*50}",
        ]
        for i, name in enumerate(CLASS_NAMES):
            report_lines.append(
                f"  {name:<12} {prec_per[i]:>12.4f} {recall_per[i]:>12.4f} {f1_per[i]:>12.4f}")
        cm = confusion_matrix(yt, yp)
        report_lines += ["", "  CONFUSION MATRIX (rows=Actual, cols=Predicted)",
                         f"  {'':>12} {'Clear':>10} {'Low Risk':>10} {'Critical':>10}"]
        for i, name in enumerate(CLASS_NAMES):
            report_lines.append(f"  {name:<12} {cm[i][0]:>10} {cm[i][1]:>10} {cm[i][2]:>10}")
        report_lines += ["", "=" * 60]

        with open(os.path.join(OUT_PATH, 'evaluation_report_realtime.txt'), 'w', encoding='utf-8') as f:
            f.write("\n".join(report_lines))

    out_csv = os.path.join(OUT_PATH, 'predictions.csv')
    results_df.to_csv(out_csv, index=False, encoding='utf-8')
    print(f"\n   -> predictions.csv saved ({len(results_df):,} rows)")

    print("\n-- Summary " + "-"*49)
    for level in CLASS_NAMES:
        n = (results_df['Risk_Level'] == level).sum()
        print(f"  {level:<12}: {n:>5,}  ({n/len(results_df)*100:.1f}%)")
    print(f"  {'Anomalies':<12}: {results_df['Anomaly_Flag'].sum():>5,}")
    print("=" * 60)
    return results_df, {}


if __name__ == '__main__':
    predict()
