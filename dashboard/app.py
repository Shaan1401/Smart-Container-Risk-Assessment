"""
SmartContainer Risk Engine v2 — Flask Dashboard
"""
import os, sys, pickle, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src'))
from flask import Flask, render_template, jsonify, request, send_file, Response
import pandas as pd, io

BASE      = os.path.dirname(os.path.abspath(__file__))
OUT_PATH  = os.path.join(BASE, '../outputs')
MDL_PATH  = os.path.join(BASE, '../models/risk_engine_v2.pkl')
META_PATH = os.path.join(OUT_PATH, 'upload_meta.json')
PTR_PATH  = os.path.join(OUT_PATH, 'current.txt')

app = Flask(__name__)


def load_predictions():
    # Read pointer file to get latest timestamped predictions
    if os.path.exists(PTR_PATH):
        with open(PTR_PATH,'r',encoding='utf-8') as f:
            fname = f.read().strip()
        path = os.path.join(OUT_PATH, fname)
        if os.path.exists(path):
            return pd.read_csv(path)
    path = os.path.join(OUT_PATH, 'predictions.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def load_metrics():
    if os.path.exists(MDL_PATH):
        with open(MDL_PATH,'rb') as f:
            art = pickle.load(f)
        return art.get('metrics', {})
    return {}


def load_feature_importances():
    """
    HistGradientBoostingClassifier has no .feature_importances_ attribute.
    Importances are stored as art['feature_importances'] — a list of (name, score) tuples.
    """
    if not os.path.exists(MDL_PATH):
        return []
    with open(MDL_PATH,'rb') as f:
        art = pickle.load(f)
    fi = art.get('feature_importances', [])
    if not fi:
        return []
    # fi is a list of tuples: [(feature_name, importance_score), ...]
    # Filter to only positive scores (negative = hurts model) and take top 8
    if isinstance(fi, dict):
        items = list(fi.items())
    else:
        items = [(k, float(v)) for k, v in fi]
    positive = [(k, round(float(v), 4)) for k, v in items if float(v) > 0]
    return sorted(positive, key=lambda x: -x[1])[:8]


def load_meta():
    if os.path.exists(META_PATH):
        try:
            with open(META_PATH,'r',encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {'original_filename':'Real_Time_Data.csv (pipeline)','uploaded_at':'Pipeline run','row_count':0}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/stats')
def api_stats():
    df = load_predictions()
    metrics = load_metrics()
    meta = load_meta()
    if df.empty:
        return jsonify({'error':'No predictions found.'})
    t = len(df)
    return jsonify({
        'total':     t,
        'critical':  int((df['Risk_Level']=='Critical').sum()),
        'low_risk':  int((df['Risk_Level']=='Low Risk').sum()),
        'clear':     int((df['Risk_Level']=='Clear').sum()),
        'anomalies': int(df['Anomaly_Flag'].sum()),
        'macro_f1':        metrics.get('macro_f1','N/A'),
        'f1_critical':     metrics.get('f1_critical','N/A'),
        'recall_critical': metrics.get('recall_critical','N/A'),
        'weighted_f1':     metrics.get('weighted_f1','N/A'),
        'clear_anomaly': int(((df['Risk_Level']=='Clear')&(df['Anomaly_Flag']==1)).sum()),
        'crit_anomaly':  int(((df['Risk_Level']=='Critical')&(df['Anomaly_Flag']==1)).sum()),
        'uploaded_file': meta.get('original_filename','—'),
        'uploaded_at':   meta.get('uploaded_at','—'),
    })


@app.route('/api/feature_importance')
def api_feature_importance():
    imp = load_feature_importances()
    return jsonify(imp)


@app.route('/api/country_stats')
def api_country_stats():
    df = load_predictions()
    if df.empty or 'Origin_Country' not in df.columns:
        return jsonify([])
    grp = df.groupby('Origin_Country').agg(
        total=('Risk_Score','count'),
        critical=('Risk_Level', lambda x:(x=='Critical').sum()),
        low_risk=('Risk_Level', lambda x:(x=='Low Risk').sum()),
        clear=('Risk_Level', lambda x:(x=='Clear').sum()),
        avg_risk_score=('Risk_Score','mean'),
        anomalies=('Anomaly_Flag','sum'),
    ).reset_index()
    grp['critical_pct'] = (grp['critical']/grp['total']*100).round(1)
    grp['avg_risk_score'] = grp['avg_risk_score'].round(1)
    return jsonify(grp.to_dict(orient='records'))


@app.route('/api/port_stats')
def api_port_stats():
    df = load_predictions()
    if df.empty or 'Destination_Port' not in df.columns:
        return jsonify([])
    grp = df.groupby('Destination_Port').agg(
        total=('Risk_Score','count'),
        avg_risk_score=('Risk_Score','mean'),
        critical=('Risk_Level', lambda x:(x=='Critical').sum()),
        anomalies=('Anomaly_Flag','sum'),
    ).reset_index()
    grp['avg_risk_score'] = grp['avg_risk_score'].round(2)
    grp = grp.sort_values('avg_risk_score', ascending=False).head(20)
    return jsonify(grp.to_dict(orient='records'))


@app.route('/api/predictions')
def api_predictions():
    df = load_predictions()
    level  = request.args.get('level','all')
    search = request.args.get('search','').strip().lower()
    limit  = int(request.args.get('limit',200))
    if level != 'all':
        df = df[df['Risk_Level']==level]
    if search:
        mask = (df['Container_ID'].astype(str).str.contains(search,case=False)|
                df['Explanation_Summary'].str.lower().str.contains(search,case=False))
        df = df[mask]
    df = df.sort_values('Risk_Score',ascending=False).head(limit)
    return jsonify(df.fillna('').to_dict(orient='records'))


@app.route('/api/critical')
def api_critical():
    df = load_predictions()
    crit = df[df['Risk_Level']=='Critical'].sort_values('Risk_Score',ascending=False)
    return jsonify(crit.fillna('').to_dict(orient='records'))


@app.route('/api/upload_info')
def api_upload_info():
    meta = load_meta()
    return jsonify({'filename':meta.get('original_filename','—'),'uploaded_at':meta.get('uploaded_at','—'),'row_count':meta.get('row_count',0)})


@app.route('/download/predictions')
def download_predictions():
    # Respect the level filter and serve only that class
    level = request.args.get('level','all')
    df = load_predictions()
    if level != 'all':
        df = df[df['Risk_Level']==level]
    fname = f'predictions_{level}.csv' if level != 'all' else 'predictions.csv'
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    return Response(csv_bytes, mimetype='text/csv',
        headers={'Content-Disposition':f'attachment; filename={fname}'})


@app.route('/download/report')
def download_report():
    return send_file(os.path.join(OUT_PATH,'evaluation_report_realtime.txt'),
                     as_attachment=True, download_name='evaluation_report.txt')


if __name__ == '__main__':
    print("="*50)
    print("  SmartContainer Risk Engine v2")
    print("  http://localhost:8000")
    print("="*50)
    app.run(debug=True, port=8000)
