"""
SmartContainer Risk Engine v2 — FastAPI REST API
Run: uvicorn api.main:app --reload --port 8000
"""
import os, sys, io, pickle, json
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src'))

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np

from feature_engineering import (
    engineer_features, normalize_columns,
    FEATURE_COLUMNS, FEATURE_COLUMNS_BASE
)
from predict import compute_risk_score
from explainability import generate_explanation

BASE      = os.path.dirname(os.path.abspath(__file__))
MDL_PATH  = os.path.join(BASE, '../models/risk_engine_v2.pkl')
OUT_PATH  = os.path.join(BASE, '../outputs')
META_PATH = os.path.join(OUT_PATH, 'upload_meta.json')
PTR_PATH  = os.path.join(OUT_PATH, 'current.txt')

app = FastAPI(
    title="SmartContainer Risk Engine API",
    description=(
        "AI/ML container shipment risk prediction system.\n\n"
        "- `/predict/batch` — Upload CSV → download predictions CSV\n"
        "- `/predict/json` — Upload CSV → JSON response\n"
        "- `/predict/live` ⭐ — Upload CSV → updates Flask dashboard on refresh\n"
        "  - `?format=csv` to also receive a CSV download\n\n"
        "Built for HackaMINeD-2026."
    ),
    version="2.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

LABEL_MAP_INV = {0: 'Clear', 1: 'Low Risk', 2: 'Critical'}
CLASS_NAMES   = ['Clear', 'Low Risk', 'Critical']
model = iso_forest = imp_profile = orig_profile = train_metrics = None


@app.on_event('startup')
def load_model():
    global model, iso_forest, imp_profile, orig_profile, train_metrics
    if not os.path.exists(MDL_PATH):
        print("WARNING: Model not found. Run src/train.py first.")
        return
    with open(MDL_PATH, 'rb') as f:
        art = pickle.load(f)
    model         = art['model']
    iso_forest    = art['iso_forest']
    imp_profile   = art['importer_profile']
    orig_profile  = art['origin_profile']
    train_metrics = art.get('metrics', {})
    print(f"Model loaded. Macro F1 = {train_metrics.get('macro_f1','?')}")


def _clean_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Strip blank/empty rows BEFORE prediction.

    Root cause of the 'all Critical' bug:
      Excel CSV exports often include thousands of empty trailing rows.
      pd.read_csv() reads them as rows filled with NaN.
      The model receives NaN features → predicts Critical for every blank row.
      Container_ID is also NaN so those rows are corrupted garbage.

    Fix: drop rows where Container_ID is NaN first (fastest check),
    then also drop any row where ALL values are NaN as a fallback.
    """
    # Primary filter: drop rows with no Container_ID (the unique row identifier)
    # First normalize columns so we can find 'Container_ID' regardless of spacing/BOM
    df_norm_check = normalize_columns(df_raw)
    if 'Container_ID' in df_norm_check.columns:
        valid_mask = df_norm_check['Container_ID'].notna()
        df_raw = df_raw.loc[valid_mask].reset_index(drop=True)

    # Secondary filter: drop any remaining all-NaN rows
    df_raw = df_raw.dropna(how='all').reset_index(drop=True)

    # Tertiary filter: drop rows with no weight data (can't compute weight discrepancy)
    df_norm_check = normalize_columns(df_raw)
    for col in ['Declared_Weight', 'Measured_Weight']:
        if col in df_norm_check.columns:
            valid_mask = df_norm_check[col].notna()
            df_raw = df_raw.loc[valid_mask.values].reset_index(drop=True)
            break

    return df_raw


def _run_predictions(df_raw: pd.DataFrame) -> list:
    """Run predictions on cleaned input dataframe."""
    df_raw  = _clean_dataframe(df_raw)
    df_norm = normalize_columns(df_raw)
    feat_df = engineer_features(df_raw, imp_profile, orig_profile, iso_forest)
    X        = feat_df[FEATURE_COLUMNS].values
    y_proba  = model.predict_proba(X)
    y_pred   = model.predict(X)
    iso_flags= iso_forest.predict(feat_df[FEATURE_COLUMNS_BASE].values)
    iso_scores=iso_forest.decision_function(feat_df[FEATURE_COLUMNS_BASE].values)

    results = []
    for i in range(len(df_norm)):
        risk_level   = LABEL_MAP_INV[int(y_pred[i])]
        risk_score   = compute_risk_score(y_proba[i])
        anomaly_flag = int(iso_flags[i] == -1)
        row          = df_norm.iloc[i]
        explanation  = generate_explanation(
            row=row.to_dict(), feat_row=feat_df.iloc[i].to_dict(),
            risk_level=risk_level, risk_score=risk_score,
            anomaly_flag=anomaly_flag, iso_score=float(iso_scores[i])
        )
        results.append({
            'Container_ID':        str(row.get('Container_ID', i)),
            'Risk_Score':          round(risk_score, 2),
            'Risk_Level':          risk_level,
            'Anomaly_Flag':        anomaly_flag,
            'P_Clear':             round(float(y_proba[i][0]), 4),
            'P_Low_Risk':          round(float(y_proba[i][1]), 4),
            'P_Critical':          round(float(y_proba[i][2]), 4),
            'Explanation_Summary': explanation,
            'Origin_Country':      str(row.get('Origin_Country', '')),
            'Destination_Port':    str(row.get('Destination_Port', '')),
            'Destination_Country': str(row.get('Destination_Country', '')),
            'Trade_Regime':        str(row.get('Trade_Regime', '')),
            'Shipping_Line':       str(row.get('Shipping_Line', '')),
            'Declaration_Date':    str(row.get('Declaration_Date', '')),
        })
    return results


def _build_summary(results):
    return {
        'total':     len(results),
        'critical':  sum(1 for r in results if r['Risk_Level'] == 'Critical'),
        'low_risk':  sum(1 for r in results if r['Risk_Level'] == 'Low Risk'),
        'clear':     sum(1 for r in results if r['Risk_Level'] == 'Clear'),
        'anomalies': sum(r['Anomaly_Flag'] for r in results),
    }


def _save_live(results: list, original_filename: str) -> str:
    """
    Write predictions to a NEW timestamped file. Never overwrite existing files.
    This completely avoids Windows file-locking issues.

    Strategy:
      1. Write to predictions_{timestamp}.csv (brand new file, no lock possible)
      2. Write current.txt pointing to that file (Flask reads this)
      3. Write upload_meta.json (filename, timestamp for dashboard header)
      4. NEVER touch predictions.csv (leave it for the initial pipeline run)
    """
    os.makedirs(OUT_PATH, exist_ok=True)
    ts          = datetime.now().strftime('%Y%m%d_%H%M%S')
    ts_filename = f'predictions_{ts}.csv'
    ts_path     = os.path.join(OUT_PATH, ts_filename)

    # Step 1 — Write to brand new timestamped file (can never be locked)
    pd.DataFrame(results).to_csv(ts_path, index=False, encoding='utf-8')

    # Step 2 — Update pointer (atomic write to a tiny file)
    ptr_tmp = PTR_PATH + '.tmp'
    with open(ptr_tmp, 'w', encoding='utf-8') as f:
        f.write(ts_filename)
    os.replace(ptr_tmp, PTR_PATH)   # tiny file, replaces in < 1ms, safe on Windows

    # Step 3 — Save upload metadata
    meta = {
        'original_filename': original_filename,
        'saved_as':          ts_filename,
        'uploaded_at':       datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'row_count':         len(results),
        'summary':           _build_summary(results),
    }
    meta_tmp = META_PATH + '.tmp'
    with open(meta_tmp, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_tmp, META_PATH)

    return ts_path


# ─────────────────────────────────────────────────────────────────────────────

@app.get('/')
def root():
    return {'status': 'ok', 'service': 'SmartContainer Risk Engine', 'version': '2.0.0'}


@app.get('/health')
def health():
    return {
        'status': 'healthy' if model else 'model_not_loaded',
        'model_loaded': model is not None,
    }


@app.post('/predict/batch', summary='Upload CSV → Download predictions CSV')
async def predict_batch(file: UploadFile = File(...)):
    if model is None: raise HTTPException(503, 'Model not loaded.')
    if not file.filename.lower().endswith('.csv'): raise HTTPException(400, 'CSV only.')
    contents = await file.read()
    df_raw = pd.read_csv(io.BytesIO(contents), encoding='utf-8-sig')
    try:
        results = _run_predictions(df_raw)
    except Exception as e:
        raise HTTPException(500, f'Prediction failed: {e}')
    csv_out = pd.DataFrame(results).to_csv(index=False).encode('utf-8')
    return StreamingResponse(io.BytesIO(csv_out), media_type='text/csv',
        headers={'Content-Disposition': 'attachment; filename=predictions.csv'})


@app.post('/predict/json', summary='Upload CSV → JSON response')
async def predict_json(file: UploadFile = File(...)):
    if model is None: raise HTTPException(503, 'Model not loaded.')
    if not file.filename.lower().endswith('.csv'): raise HTTPException(400, 'CSV only.')
    contents = await file.read()
    df_raw = pd.read_csv(io.BytesIO(contents), encoding='utf-8-sig')
    try:
        results = _run_predictions(df_raw)
    except Exception as e:
        raise HTTPException(500, f'Prediction failed: {e}')
    return JSONResponse({'summary': _build_summary(results), 'predictions': results})


@app.post('/predict/live',
    summary='⭐ Upload CSV → Updates Flask dashboard + returns results')
async def predict_live(
    file: UploadFile = File(...),
    format: str = Query(default='json', description='json or csv')
):
    if model is None: raise HTTPException(503, 'Model not loaded.')
    if not file.filename.lower().endswith('.csv'): raise HTTPException(400, 'CSV only.')
    if format not in ('json', 'csv'): raise HTTPException(400, 'format must be json or csv')

    original_filename = file.filename
    contents = await file.read()
    df_raw = pd.read_csv(io.BytesIO(contents), encoding='utf-8-sig')
    try:
        results = _run_predictions(df_raw)
    except Exception as e:
        raise HTTPException(500, f'Prediction failed: {e}')

    _save_live(results, original_filename)
    summary = _build_summary(results)

    if format == 'csv':
        csv_out = pd.DataFrame(results).to_csv(index=False).encode('utf-8')
        return StreamingResponse(io.BytesIO(csv_out), media_type='text/csv',
            headers={'Content-Disposition': f'attachment; filename=predictions_{original_filename}'})

    return JSONResponse({
        'status': 'success',
        'message': 'Dashboard updated. Refresh http://localhost:5000',
        'uploaded_file': original_filename,
        'uploaded_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'summary': summary,
        'predictions': results,
    })


@app.get('/model/info')
def model_info():
    return {
        'algorithm': 'HistGradientBoostingClassifier',
        'anomaly_model': 'IsolationForest',
        'features': FEATURE_COLUMNS,
        'classes': CLASS_NAMES,
        'training_metrics': train_metrics or {},
    }
