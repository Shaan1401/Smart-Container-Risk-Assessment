"""
SmartContainer Risk Engine v2 — Feature Engineering
Changes from v1:
  - normalize_columns() added — called inside engineer_features() automatically
    so column normalization works from ANY data source (file, API upload, etc.)
  - iso_anomaly_score added as feature (Isolation Forest score fed into classifier)
  - Dwell time confirmed available and used
  - 22 total features
"""
import pandas as pd
import numpy as np

# ── Country risk tiers ────────────────────────────────────────────────────────
HIGH_RISK_COUNTRIES = {
    'CN','RU','IR','KP','PK','AF','NG','VE','MM','SY','YE','SO','IQ','LY','SD','CU'
}
MEDIUM_RISK_COUNTRIES = {
    'VN','ID','TH','IN','BR','MX','TR','UA','EG','MA','GH','TZ','KE','ET','UZ','KZ','BD'
}

# ── High-scrutiny HS chapters ─────────────────────────────────────────────────
SENSITIVE_HS_CHAPTERS = {'93','28','29','36','88','84','85','27','30','71'}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names so they always match what engineer_features expects,
    regardless of how the DataFrame was loaded (file path, API upload, etc).

    Rules applied:
      - Strip BOM character on first column (common on Windows CSV exports)
      - Strip everything after '(' e.g. 'Declaration_Date (YYYY-MM-DD)' -> 'Declaration_Date'
      - Strip leading/trailing whitespace
      - Replace internal spaces with '_'

    This function is called automatically inside engineer_features(),
    so it protects against KeyError from any data source.
    """
    new_cols = []
    for i, c in enumerate(df.columns):
        c = str(c)
        if i == 0:
            c = c.lstrip('\ufeff')          # strip UTF-8 BOM if present
        c = c.split('(')[0].strip().replace(' ', '_')
        new_cols.append(c)
    df = df.copy()
    df.columns = new_cols
    return df


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV and normalize column names."""
    df = pd.read_csv(filepath, encoding='utf-8-sig')   # utf-8-sig strips BOM automatically
    df = normalize_columns(df)
    return df


def build_importer_risk_profile(df: pd.DataFrame) -> dict:
    """Historical risk rate per Importer_ID."""
    # Normalize first in case raw df is passed
    df = normalize_columns(df)
    profile = {}
    for imp_id, grp in df.groupby('Importer_ID'):
        total = len(grp)
        risky = grp['Clearance_Status'].isin(['Critical', 'Low Risk']).sum()
        profile[imp_id] = round(risky / total, 4) if total > 0 else 0.0
    return profile


def build_origin_risk_profile(df: pd.DataFrame) -> dict:
    """Historical risk rate per Origin_Country."""
    df = normalize_columns(df)
    profile = {}
    for country, grp in df.groupby('Origin_Country'):
        total = len(grp)
        risky = grp['Clearance_Status'].isin(['Critical', 'Low Risk']).sum()
        profile[country] = round(risky / total, 4) if total > 0 else 0.0
    return profile


def engineer_features(df: pd.DataFrame,
                      importer_profile: dict = None,
                      origin_profile: dict = None,
                      iso_forest=None) -> pd.DataFrame:
    """
    Builds feature matrix from raw dataframe.
    If iso_forest is provided, its anomaly score is added as a feature.

    Column normalization is applied FIRST inside this function, so it works
    correctly whether data comes from load_data(), FastAPI upload, Flask,
    direct pd.read_csv(), or any other source. No KeyError from column names.
    """
    # ── Always normalize columns first — single source of truth ──────────────
    df = normalize_columns(df)

    feat = pd.DataFrame(index=df.index)

    # ── 1. Weight features ────────────────────────────────────────────────────
    declared = pd.to_numeric(df['Declared_Weight'], errors='coerce').fillna(0)
    measured = pd.to_numeric(df['Measured_Weight'], errors='coerce').fillna(0)

    feat['weight_discrepancy_pct'] = np.where(
        declared > 0,
        (measured - declared).abs() / declared * 100, 0.0)
    feat['weight_discrepancy_raw']  = (measured - declared).abs()
    feat['weight_over_declared']    = (measured > declared).astype(int)

    # ── 2. Value features ─────────────────────────────────────────────────────
    value = pd.to_numeric(df['Declared_Value'], errors='coerce').fillna(0)
    feat['value_per_kg']        = np.where(declared > 0, value / declared, 0.0)
    feat['log_value_per_kg']    = np.log1p(feat['value_per_kg'])
    feat['log_declared_value']  = np.log1p(value)
    feat['log_declared_weight'] = np.log1p(declared)

    # ── 3. Dwell time features (confirmed available) ──────────────────────────
    dwell = pd.to_numeric(df['Dwell_Time_Hours'], errors='coerce').fillna(0)
    feat['dwell_time']        = dwell
    dwell_mean = dwell.mean()
    dwell_std  = dwell.std() + 1e-9
    feat['dwell_time_zscore'] = (dwell - dwell_mean) / dwell_std
    feat['high_dwell']        = (dwell > dwell_mean + 2 * dwell_std).astype(int)

    # ── 4. Declaration time features ─────────────────────────────────────────
    time_col = df['Declaration_Time'] if 'Declaration_Time' in df.columns \
               else pd.Series(['12:00:00'] * len(df), index=df.index)
    hours = pd.to_datetime(time_col, format='%H:%M:%S', errors='coerce') \
              .dt.hour.fillna(12)
    feat['declaration_hour']     = hours
    feat['is_night_declaration'] = ((hours >= 0) & (hours <= 5)).astype(int)

    date_cols = [c for c in df.columns if 'Declaration_Date' in c]
    if date_cols:
        dates = pd.to_datetime(df[date_cols[0]], errors='coerce')
        feat['is_weekend_declared'] = dates.dt.dayofweek.isin([5, 6]).astype(int)
        feat['declaration_month']   = dates.dt.month.fillna(6).astype(int)
    else:
        feat['is_weekend_declared'] = 0
        feat['declaration_month']   = 6

    # ── 5. Country & importer risk ────────────────────────────────────────────
    feat['is_high_risk_country'] = df['Origin_Country'] \
                                     .isin(HIGH_RISK_COUNTRIES).astype(int)
    if origin_profile:
        feat['origin_risk_rate'] = df['Origin_Country'] \
                                     .map(origin_profile).fillna(0.15)
    else:
        feat['origin_risk_rate'] = feat['is_high_risk_country'] * 0.30

    if importer_profile:
        feat['importer_risk_rate'] = df['Importer_ID'] \
                                       .map(importer_profile).fillna(0.10)
    else:
        feat['importer_risk_rate'] = 0.10

    # ── 6. HS Code ────────────────────────────────────────────────────────────
    hs = df['HS_Code'].astype(str).str[:2]
    feat['hs_chapter']      = pd.to_numeric(hs, errors='coerce').fillna(0).astype(int)
    feat['is_sensitive_hs'] = hs.isin(SENSITIVE_HS_CHAPTERS).astype(int)

    # ── 7. Trade regime ───────────────────────────────────────────────────────
    regime_cols = [c for c in df.columns if 'Trade_Regime' in c]
    if regime_cols:
        feat['is_transit'] = (df[regime_cols[0]] == 'Transit').astype(int)
    else:
        feat['is_transit'] = 0

    # ── 8. Composite anomaly score (rule-based hybrid) ────────────────────────
    feat['composite_anomaly'] = (
        (feat['weight_discrepancy_pct'] > 10).astype(int) * 2 +
        (feat['log_value_per_kg'] > feat['log_value_per_kg'].quantile(0.97)).astype(int) * 2 +
        feat['is_night_declaration'] +
        feat['is_high_risk_country'] +
        feat['is_sensitive_hs'] +
        feat['high_dwell']
    )

    # ── 9. Isolation Forest anomaly score (fed into classifier as feature) ────
    #   Lower score = more anomalous.
    #   Bridging ML anomaly detection with risk classification (hybrid approach).
    if iso_forest is not None:
        base_cols = [c for c in FEATURE_COLUMNS_BASE if c in feat.columns]
        X_base = feat[base_cols].values
        feat['iso_anomaly_score'] = iso_forest.decision_function(X_base)
    else:
        feat['iso_anomaly_score'] = 0.0

    return feat


# ── Base features (used to train Isolation Forest — no iso score leakage) ─────
FEATURE_COLUMNS_BASE = [
    'weight_discrepancy_pct', 'weight_discrepancy_raw', 'weight_over_declared',
    'value_per_kg', 'log_value_per_kg', 'log_declared_value', 'log_declared_weight',
    'dwell_time', 'dwell_time_zscore', 'high_dwell',
    'declaration_hour', 'is_night_declaration', 'is_weekend_declared',
    'declaration_month',
    'is_high_risk_country', 'origin_risk_rate',
    'hs_chapter', 'is_sensitive_hs',
    'importer_risk_rate',
    'is_transit',
    'composite_anomaly',
]

# ── Full feature set = base + Isolation Forest score ─────────────────────────
FEATURE_COLUMNS = FEATURE_COLUMNS_BASE + ['iso_anomaly_score']
