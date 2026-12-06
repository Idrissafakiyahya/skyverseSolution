"""Inference + recommendation layer on top of the trained models (machine_fe must be importable)."""
import numpy as np
import pandas as pd
import joblib

LEVELS = ["CONTINUE", "MONITOR", "REST_THEN_RESUME", "REDUCE_LOAD_AND_INSPECT", "STOP_AND_MAINTAIN"]
LOAD_BANDS = [(0, 10, "Idle"), (10, 40, "Low"), (40, 70, "Medium"), (70, 1e9, "High")]


def load_level(pct):
    for lo, hi, name in LOAD_BANDS:
        if lo <= pct < hi:
            return name
    return "High"


def build_limits(df_train):
    """Per-machine temperature limits learned from healthy *working* rows."""
    h = df_train[(df_train.is_anomaly == 0) & (df_train.machine_state == "working")]
    lim = {}
    for mid, g in h.groupby("machine_id"):
        lim[mid] = {"safe": float(g.temperature.quantile(.50)),
                    "warn": float(g.temperature.quantile(.90)),
                    "crit": float(g.temperature.quantile(.99)) + 2.0}
    lim["_global"] = {"safe": float(h.temperature.quantile(.50)),
                      "warn": float(h.temperature.quantile(.90)),
                      "crit": float(h.temperature.quantile(.99)) + 2.0}
    return lim


def estimate_cooling_rate(df):
    """°C per minute lost when the machine is idle/stopped and not heating (median of negative steps)."""
    d = df.copy()
    d["_ts"] = pd.to_datetime(d["timestamp"])
    d = d.sort_values(["session_id", "_ts"])
    d["dT"] = d.groupby("session_id")["temperature"].diff()
    step_s = d.groupby("session_id")["_ts"].diff().dt.total_seconds().median()
    neg = d[(d.dT < 0) & (d.machine_state.isin(["idle", "stopped"]))]["dT"]
    return float(-neg.median() * 60.0 / step_s), float(step_s)


def recommend(o, cfg):
    """Rule engine fusing model outputs (anomaly, severity, fault, workload, temperature forecast)
    into an operating / rest / maintenance recommendation."""
    horizon_min = cfg["forecast_horizon_s"] / 60.0
    res = []
    for r in o.itertuples(index=False):
        lim = cfg["temp_limits"].get(r.machine_id, cfg["temp_limits"]["_global"])
        t_fc = r.temperature + r.temp_delta_pred                      # forecast temperature after the horizon
        rate = r.temp_delta_pred / horizon_min                        # °C / min
        t_to_warn = (lim["warn"] - r.temperature) / rate if rate > 1e-6 else np.inf
        headroom = float(np.clip((lim["warn"] - t_fc) / (lim["warn"] - lim["safe"] + 5.0), 0, 1))
        rest_min = min(cfg["max_rest_min"], max(1.0, (r.temperature - lim["safe"]) / cfg["cool_rate_c_per_min"]))
        if (r.anomaly_flag and r.severity_pred >= cfg["sev_stop"]) or r.temperature >= lim["crit"]:
            lvl, run, rest = "STOP_AND_MAINTAIN", 0.0, np.nan
            msg = f"Simamisha mashine; hatua: {r.maintenance_action}"
        elif r.anomaly_flag:
            lvl, run, rest = "REDUCE_LOAD_AND_INSPECT", cfg["max_run_min"] * 0.25 * headroom, rest_min
            msg = f"Punguza mzigo na kagua; tuhuma: {r.fault_pred} -> {r.maintenance_action}"
        elif r.temperature >= lim["warn"] or t_fc >= lim["crit"]:
            lvl, run, rest = "REST_THEN_RESUME", 0.0, rest_min
            msg = f"Pumzisha ~{rest_min:.0f} dk (joto {r.temperature:.0f}°C, makadirio {t_fc:.0f}°C) kisha endelea"
        elif t_fc >= lim["warn"] or (r.load_pct >= cfg["high_load_pct"] and r.temperature > lim["safe"]) or r.early_warning_prob >= cfg["early_warning_thr"]:
            lvl, run, rest = "MONITOR", cfg["max_run_min"] * headroom, np.nan
            msg = "Endelea lakini fuatilia joto/mzigo/mtetemo"
        else:
            lvl, run, rest = "CONTINUE", cfg["max_run_min"], np.nan
            msg = "Hali ni nzuri; endelea kufanya kazi"
        res.append((lvl, run, rest, t_to_warn, msg))
    return pd.DataFrame(res, columns=["recommendation", "suggested_run_min", "suggested_rest_min",
                                      "min_to_temp_warning", "advice"], index=o.index)


def predict_all(bundle, df, last_inspection_hours=None):
    """Run all 5 solutions on a raw sensor dataframe (same columns as the CSV files)."""
    df = df.reset_index(drop=True)
    cfg = bundle["config"]; M = bundle["models"]
    F = bundle["fe"].transform(df)
    o = df[["timestamp", "machine_id", "session_id", "temperature", "operating_hours"]].copy()
    o["behaviour"] = M["behaviour"].predict(F)                                     # 1
    o["anomaly_prob"] = M["anomaly"].predict_proba(F)[:, 1]                        # 2
    o["anomaly_flag"] = (o.anomaly_prob >= cfg["anomaly_threshold"]).astype(int)
    o["workload_kg"] = np.clip(M["workload"].predict(F), 0, None)                  # 3
    cap = o.machine_id.map(cfg["capacity_kg"]).fillna(cfg["capacity_kg"]["_global"])
    o["load_pct"] = 100 * o.workload_kg / cap
    o["load_level"] = o.load_pct.map(load_level)
    o["fault_pred"] = M["fault"].predict(F)                                        # 4
    o.loc[o.anomaly_flag == 0, "fault_pred"] = "none"
    o["severity_pred"] = np.clip(M["severity"].predict(F), 0, 1)
    o["early_warning_prob"] = M["early_warning"].predict_proba(F)[:, 1]
    o["maintenance_action"] = o.fault_pred.map(cfg["fault_to_action"]).fillna("none")
    o["temp_delta_pred"] = M["temp_forecast"].predict(F)                           # 5
    rec = recommend(o, cfg)
    o = pd.concat([o, rec], axis=1)
    start = o.groupby("machine_id").operating_hours.transform("min")
    if last_inspection_hours:
        start = o.machine_id.map(last_inspection_hours).fillna(start)
    o["routine_inspection_due"] = ((o.operating_hours - start) >= cfg["routine_every_op_hours"]).astype(int)
    return o


def load_bundle(path="models/machine_models.joblib"):
    return joblib.load(path)
