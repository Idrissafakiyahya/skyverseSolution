"""Feature engineering for machine sensor data (sklearn-compatible transformer)."""
import warnings
warnings.filterwarnings("ignore", category=__import__("pandas").errors.PerformanceWarning)
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

BASE_COLS = ["vibration_rms", "temperature", "rpm", "current", "vibration_kurtosis",
             "rpm_std", "vibration_peak", "vibration_std"]
ROLL_COLS = ["vib_z", "temp_z", "rpm_z", "cur_z", "kurt_z", "crest", "order", "rpm_cv"]


def _robust_stats(x):
    x = x.dropna()
    if len(x) == 0:
        return np.nan, np.nan
    med = x.median()
    iqr = x.quantile(.75) - x.quantile(.25)
    return med, max(iqr, 1e-3 * max(abs(med), 1e-3), 1e-6)


class MachineFeatureEngineer(BaseEstimator, TransformerMixin):
    """Fit: learns per-machine healthy baselines (median / IQR) on training data only.
    Transform: builds baseline-normalised, ratio, causal rolling & expanding features
    computed inside each session (no look-ahead).

    use_production : include production_kg-derived columns (False for workload target).
    """

    def __init__(self, use_production=False, windows=(3, 5), extra=True):
        self.use_production = use_production
        self.windows = windows
        self.extra = extra

    # ---------- baselines ----------
    def fit(self, X, y=None):
        d = X.copy()
        healthy = d[(d["is_anomaly"] == 0) & (d["machine_state"] == "working")] if "is_anomaly" in d else d
        self.base_ = {}
        for mid, g in healthy.groupby("machine_id"):
            self.base_[mid] = {c: _robust_stats(g[c]) for c in BASE_COLS}
        self.global_ = {c: _robust_stats(healthy[c]) for c in BASE_COLS}
        self.tlim_ = {m: (g.temperature.quantile(.90), g.temperature.quantile(.99)) for m, g in healthy.groupby("machine_id")}
        self.tlim_global_ = (healthy.temperature.quantile(.90), healthy.temperature.quantile(.99))
        # power-source level fallback (unseen machine)
        self.src_ = {s: {c: _robust_stats(g[c]) for c in BASE_COLS} for s, g in healthy.groupby("power_source")}
        # --- "physics residual" models: what is NORMAL for the machine given RPM / idle / temperature level ---
        hh = d[d["is_anomaly"] == 0] if "is_anomaly" in d else d
        self.res_ = {}
        if self.extra and len(hh):
            C = self._cov(hh)
            targets = {"res_tchg": (hh["temperature_change"].values, ["temp_z", "rpm_z", "idle_duration"]),
                       "res_vib": (self._z(hh, "vibration_rms"), ["rpm_z", "idle_duration", "temp_z"]),
                       "res_cur": (self._z(hh, "current"), ["rpm_z", "idle_duration", "temp_z"]),
                       "res_rpmstd": (self._z(hh, "rpm_std"), ["rpm_z", "idle_duration"])}
            for k, (y, cols) in targets.items():
                m = np.isfinite(y) & C[cols].notna().all(axis=1).values
                mdl = make_pipeline(PolynomialFeatures(2), StandardScaler(), Ridge(alpha=3.0))
                self.res_[k] = (mdl.fit(C.loc[m, cols], y[m]), cols)
        return self

    def _cov(self, d):
        return pd.DataFrame({"temp_z": self._z(d, "temperature"), "rpm_z": self._z(d, "rpm"),
                             "idle_duration": d["idle_duration"].values}, index=d.index)

    def _stat(self, row_machine, row_src, c):
        if row_machine in self.base_:
            return self.base_[row_machine][c]
        if row_src in self.src_:
            return self.src_[row_src][c]
        return self.global_[c]

    def _z(self, d, col):
        med = np.empty(len(d)); sc = np.empty(len(d))
        for i, (m, s) in enumerate(zip(d["machine_id"].values, d["power_source"].values)):
            med[i], sc[i] = self._stat(m, s, col)
        return (d[col].values - med) / sc

    # ---------- transform ----------
    def transform(self, X):
        d = X.copy()
        d["_ts"] = pd.to_datetime(d["timestamp"])
        d["_orig"] = np.arange(len(d))
        d = d.sort_values(["session_id", "_ts"]).reset_index(drop=True)
        f = pd.DataFrame(index=d.index)

        f["is_electric"] = (d["power_source"] == "electric").astype(int)
        f["is_diesel"] = (d["power_source"] == "diesel").astype(int)
        f["is_petrol"] = (d["power_source"] == "petrol").astype(int)
        for c in ["vibration_rms", "vibration_mean", "vibration_std", "vibration_peak", "temperature",
                  "temperature_change", "rpm", "rpm_std", "vibration_kurtosis", "vibration_dom_freq_hz",
                  "idle_duration"]:
            f[c] = d[c]
        f["current"] = d["current"]
        f["current_missing"] = d["current"].isna().astype(int)

        # baseline-normalised (machine specific)
        f["vib_z"] = self._z(d, "vibration_rms")
        f["temp_z"] = self._z(d, "temperature")
        f["rpm_z"] = self._z(d, "rpm")
        f["cur_z"] = self._z(d, "current")            # NaN for non-electric
        f["kurt_z"] = self._z(d, "vibration_kurtosis")
        f["peak_z"] = self._z(d, "vibration_peak")
        f["vibstd_z"] = self._z(d, "vibration_std")
        f["rpmstd_z"] = self._z(d, "rpm_std")
        f["temp_excess"] = d["temperature"].values - np.array(
            [self._stat(m, s, "temperature")[0] for m, s in zip(d["machine_id"], d["power_source"])])

        # ratios / physics features
        f["crest"] = d["vibration_peak"] / (d["vibration_rms"] + 1e-9)
        f["vib_cv"] = d["vibration_std"] / (d["vibration_mean"].abs() + 1e-9)
        f["rpm_cv"] = d["rpm_std"] / (d["rpm"] + 1e-9)
        f["run_freq"] = d["rpm"] / 60.0
        f["order"] = d["vibration_dom_freq_hz"] / (f["run_freq"] + 1e-9)   # 1x, 2x ... harmonics
        f["order_dev"] = (f["order"] - 1.0).abs()
        f["cur_per_rpm"] = d["current"] / (d["rpm"] + 1e-9) * 1000
        f["vib_per_rpm"] = d["vibration_rms"] / (d["rpm"] + 1e-9) * 1000
        f["temp_x_vib"] = f["temp_z"] * f["vib_z"]
        f["rpm_low"] = (d["rpm"] < 700).astype(int)
        f["rpm_ratio_nom"] = d["rpm"] / (self._nominal_rpm(d) + 1e-9)
        if self.use_production:
            f["production_kg"] = d["production_kg"]
            f["prod_per_rpm"] = d["production_kg"] / (d["rpm"] + 1e-9) * 1000
            f["prod_per_cur"] = d["production_kg"] / (d["current"] + 1e-9)

        # causal rolling / expanding inside each session
        grp = d["session_id"]
        roll_src = {c: f[c] for c in ROLL_COLS if c in f}
        roll_src["current"] = f["current"]; roll_src["temperature"] = f["temperature"]
        roll_src["vibration_rms"] = f["vibration_rms"]; roll_src["rpm"] = f["rpm"]
        roll_src["vibration_kurtosis"] = f["vibration_kurtosis"]
        if self.use_production:
            roll_src["production_kg"] = d["production_kg"]
        for c, s in roll_src.items():
            gs = s.groupby(grp)
            for w in self.windows:
                f[f"{c}_rm{w}"] = gs.transform(lambda x: x.rolling(w, min_periods=1).mean())
                f[f"{c}_rs{w}"] = gs.transform(lambda x: x.rolling(w, min_periods=2).std()).fillna(0)
            f[f"{c}_d1"] = gs.diff().fillna(0)
            f[f"{c}_d3"] = gs.diff(3).fillna(0)
            f[f"{c}_ewm"] = gs.transform(lambda x: x.ewm(alpha=0.5, adjust=False).mean())
        for c in ["vib_z", "temp_z", "kurt_z", "cur_z", "crest", "rpm_cv", "order_dev"]:
            gs = f[c].groupby(grp)
            f[f"{c}_cummax"] = gs.cummax()
            f[f"{c}_cummean"] = gs.transform(lambda x: x.expanding().mean())
        # deviation from the machine's own first readings in the session (warm-up reference)
        for c in ["vib_z", "temp_z"]:
            first = f[c].groupby(grp).transform("first")
            f[f"{c}_vs_first"] = f[c] - first
        # slope of temperature / vibration over the last 5 samples
        for c in ["temperature", "vibration_rms"]:
            f[f"{c}_slope5"] = f[c].groupby(grp).transform(
                lambda x: x.rolling(5, min_periods=2).apply(lambda v: np.polyfit(np.arange(len(v)), v, 1)[0], raw=True)
            ).fillna(0)
        # time since last "running" sample (consecutive low-rpm count) -> idle/stopped streak
        low = f["rpm_low"].groupby(grp).transform(lambda x: x.groupby((x != x.shift()).cumsum()).cumcount() + 1) * f["rpm_low"]
        f["low_rpm_streak"] = low

        if self.extra:
            lim = np.array([self.tlim_.get(m, self.tlim_global_) for m in d["machine_id"]])
            f["temp_over_warn"] = d["temperature"].values - lim[:, 0]
            f["temp_over_crit"] = d["temperature"].values - lim[:, 1]
            f["temp_over_warn_cummax"] = f["temp_over_warn"].groupby(grp).cummax()
            f["temp_rise_start"] = d["temperature"] - d["temperature"].groupby(grp).transform("first")
            f["temp_accel"] = d["temperature_change"].groupby(grp).diff().fillna(0)
            f["temp_chg_rm3"] = d["temperature_change"].groupby(grp).transform(lambda x: x.rolling(3, min_periods=1).mean())
            rmax = d["rpm"].groupby(grp).cummax()
            f["rpm_drop_cummax"] = (rmax - d["rpm"]) / (rmax + 1e-9)
            f["rpm_drop_roll5"] = (d["rpm"].groupby(grp).transform(lambda x: x.rolling(5, min_periods=1).max()) - d["rpm"]) / (d["rpm"] + 1e-9)
            f["rpm_cv_rm8"] = f["rpm_cv"].groupby(grp).transform(lambda x: x.rolling(8, min_periods=1).mean())
            f["rpm_cv_hi_cnt5"] = (f["rpm_cv"] > 0.04).astype(int).groupby(grp).transform(lambda x: x.rolling(5, min_periods=1).sum())
            f["domf_jump"] = d["vibration_dom_freq_hz"].groupby(grp).diff().abs().fillna(0)
            f["vib_rm8"] = f["vib_z"].groupby(grp).transform(lambda x: x.rolling(8, min_periods=1).mean())
            f["kurt_rm8"] = f["kurt_z"].groupby(grp).transform(lambda x: x.rolling(8, min_periods=1).mean())
            f["vib_trend_cum"] = f["vib_z"] - f["vib_z"].groupby(grp).transform(lambda x: x.expanding().min())
            f["cur_drop_cummax"] = (d["current"].groupby(grp).cummax() - d["current"]) / (d["current"].groupby(grp).cummax() + 1e-9)

            C = self._cov(d)
            tgt = {"res_tchg": d["temperature_change"].values, "res_vib": f["vib_z"].values,
                   "res_cur": f["cur_z"].values, "res_rpmstd": f["rpmstd_z"].values}
            for k, (mdl, cols) in self.res_.items():
                ok = C[cols].notna().all(axis=1).values
                pred = np.full(len(d), np.nan); pred[ok] = mdl.predict(C.loc[ok, cols])
                f[k] = tgt[k] - pred
                gs = f[k].groupby(grp)
                f[k + "_rm3"] = gs.transform(lambda x: x.rolling(3, min_periods=1).mean())
                f[k + "_rm5"] = gs.transform(lambda x: x.rolling(5, min_periods=1).mean())
                f[k + "_cummean"] = gs.transform(lambda x: x.expanding().mean())
                f[k + "_cummax"] = gs.cummax()

        f = f.replace([np.inf, -np.inf], np.nan)
        f["_orig"] = d["_orig"].values
        f = f.sort_values("_orig").drop(columns="_orig").reset_index(drop=True)
        self.feature_names_ = list(f.columns)
        return f

    def _nominal_rpm(self, d):
        # nominal RPM = healthy-working median per machine
        return np.array([self._stat(m, s, "rpm")[0] for m, s in zip(d["machine_id"], d["power_source"])])

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


class HierarchicalBehaviour(BaseEstimator):
    """Behaviour = 'abnormal' if the anomaly model fires, otherwise the predicted machine state."""

    def __init__(self, state_model=None, anomaly_model=None, threshold=0.5):
        self.state_model = state_model
        self.anomaly_model = anomaly_model
        self.threshold = threshold

    def fit(self, X, y=None):          # components are fitted outside (shared with other tasks)
        return self

    def predict(self, X):
        st = np.asarray(self.state_model.predict(X), dtype=object)
        an = self.anomaly_model.predict_proba(X)[:, 1] >= self.threshold
        return np.where(an, "abnormal", st)
