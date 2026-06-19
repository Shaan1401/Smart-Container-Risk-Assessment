"""
SmartContainer Risk Engine v2 — Explainability Engine

Bug fix from v1:
  - All 4 combinations of (Risk_Level × Anomaly_Flag) now handled correctly
  - Anomaly_Flag=1 + Risk_Level=Clear no longer says "no anomalies detected"
  - iso_anomaly_score threshold used to explain statistical anomaly cases
"""

def generate_explanation(row: dict,
                         feat_row: dict,
                         risk_level: str,
                         risk_score: float,
                         anomaly_flag: int,
                         iso_score: float = None) -> str:
    """
    Generates a 1–2 line human-readable explanation for each prediction.

    Handles all 4 valid combinations:
      Critical + Anomaly=1  →  CRITICAL with statistical anomaly note
      Critical + Anomaly=0  →  CRITICAL (pattern-based, not a statistical outlier)
      Clear    + Anomaly=1  →  STATISTICAL ANOMALY despite low risk score
      Clear    + Anomaly=0  →  Genuinely clear

    Parameters
    ----------
    row       : raw data row (dict)
    feat_row  : engineered feature row (dict)
    risk_level: "Critical" / "Low Risk" / "Clear"
    risk_score: 0–100 float
    anomaly_flag: 0 or 1 (from Isolation Forest)
    iso_score : raw Isolation Forest decision_function value
    """

    # ── Collect rule-based flags ──────────────────────────────────────────────
    flags = []

    wdp   = feat_row.get('weight_discrepancy_pct', 0)
    wod   = feat_row.get('weight_over_declared', 0)
    vpk   = feat_row.get('value_per_kg', 0)
    dt    = feat_row.get('dwell_time', 0)
    dz    = feat_row.get('dwell_time_zscore', 0)
    night = feat_row.get('is_night_declaration', 0)
    hrc   = feat_row.get('is_high_risk_country', 0)
    orig_r= feat_row.get('origin_risk_rate', 0)
    shs   = feat_row.get('is_sensitive_hs', 0)
    imp_r = feat_row.get('importer_risk_rate', 0)
    hr    = int(feat_row.get('declaration_hour', 12))
    transit = feat_row.get('is_transit', 0)

    # Weight discrepancy
    if wdp > 20:
        direction = "over-measured" if wod else "under-declared"
        flags.append(f"weight discrepancy of {wdp:.1f}% ({direction})")
    elif wdp > 10:
        flags.append(f"moderate weight mismatch of {wdp:.1f}%")

    # Value-to-weight ratio
    if vpk > 0 and vpk < 0.5:
        flags.append(f"suspiciously low value-per-kg (${vpk:.2f}/kg)")
    elif vpk > 10000:
        flags.append(f"unusually high value-per-kg (${vpk:,.0f}/kg)")

    # Dwell time
    if dz > 2.5:
        flags.append(f"excessive dwell time ({dt:.0f} hrs, z-score={dz:.1f})")
    elif dz > 1.5:
        flags.append(f"above-average dwell time ({dt:.0f} hrs)")

    # Declaration timing
    if night:
        flags.append(f"declared during off-hours ({hr:02d}:00)")

    # Country risk
    if hrc:
        flags.append("origin is a high-risk country")
    elif orig_r > 0.30:
        flags.append(f"origin country has elevated risk rate ({orig_r:.0%})")

    # HS code
    if shs:
        flags.append("HS code falls under sensitive/high-scrutiny category")

    # Importer history
    if imp_r > 0.40:
        flags.append(f"importer has high historical risk rate ({imp_r:.0%})")

    # Transit
    if transit:
        flags.append("transit shipment (elevated customs scrutiny)")

    # ── Build explanation based on ALL 4 combinations ─────────────────────────

    # ── CASE 1: Clear + No Anomaly → genuinely fine ───────────────────────────
    if risk_level == "Clear" and anomaly_flag == 0:
        if not flags:
            return "All declared parameters within normal range; no anomalies detected."
        # Has minor flags but model still says Clear
        minor = flags[0].capitalize()
        return f"Low concern: {minor}; overall shipment pattern consistent with normal trade."

    # ── CASE 2: Clear + Anomaly=1 → statistical anomaly despite low risk ──────
    #   This was the BUG in v1 — now handled correctly
    if risk_level == "Clear" and anomaly_flag == 1:
        if flags:
            flag_text = flags[0].capitalize()
            return (f"STATISTICAL ANOMALY: {flag_text}. "
                    f"Risk model scores this as Clear, but the overall shipment "
                    f"pattern is statistically unusual. Soft-watch recommended.")
        else:
            iso_note = f" (Isolation Forest score: {iso_score:.3f})" if iso_score is not None else ""
            return (f"STATISTICAL ANOMALY: No single rule triggered, but the combined "
                    f"shipment profile deviates significantly from normal patterns"
                    f"{iso_note}. No immediate action required, but recommend secondary review.")

    # ── CASE 3: Low Risk + Any Anomaly state ──────────────────────────────────
    if risk_level == "Low Risk":
        prefix = "LOW RISK"
        if anomaly_flag == 1 and not flags:
            return (f"{prefix}: Statistically unusual shipment profile detected by anomaly model. "
                    f"No single critical rule triggered, but pattern warrants monitoring.")
        if not flags:
            return f"{prefix}: Minor statistical deviation; risk score {risk_score:.1f}/100. Monitor."
        anom_suffix = " [⚠ Statistical anomaly]" if anomaly_flag == 1 else ""
        if len(flags) == 1:
            return f"{prefix}: {flags[0].capitalize()}.{anom_suffix}"
        elif len(flags) == 2:
            return f"{prefix}: {flags[0].capitalize()}; also {flags[1]}.{anom_suffix}"
        else:
            return (f"{prefix}: {flags[0].capitalize()}; {flags[1]} "
                    f"(+{len(flags)-2} more factor(s)).{anom_suffix}")

    # ── CASE 4: Critical + Any Anomaly state ─────────────────────────────────
    if risk_level == "Critical":
        prefix = "CRITICAL"
        anom_suffix = " [⚠ Also a statistical outlier]" if anomaly_flag == 1 else ""
        if not flags:
            return (f"{prefix}: Risk model has high confidence this shipment is critical "
                    f"(score {risk_score:.1f}/100). Multiple subtle factors triggered "
                    f"classifier.{anom_suffix} Immediate inspection required.")
        if len(flags) == 1:
            return f"{prefix}: {flags[0].capitalize()}.{anom_suffix}"
        elif len(flags) == 2:
            return f"{prefix}: {flags[0].capitalize()}; also {flags[1]}.{anom_suffix}"
        else:
            return (f"{prefix}: {flags[0].capitalize()}; {flags[1]} "
                    f"(+{len(flags)-2} more factor(s)).{anom_suffix}")

    # Fallback (should never reach here)
    return f"Risk score: {risk_score:.1f}/100. Level: {risk_level}."

