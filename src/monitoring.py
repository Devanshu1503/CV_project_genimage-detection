"""Monitoring: score drift (PSI, KS), fake-rate shift, input format mix, threshold picking, promotion rule."""
# Refs: PSI as used in credit scoring (Yurdakul 2018, "Statistical properties of the population stability index")
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DRIFT_DEFAULTS = {"bins": 10, "psi_warn": 0.1, "psi_alert": 0.25, "fake_rate_tol": 0.10, "min_window": 200,
                  "format_tv_warn": 0.2}


def psi(ref, cur, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index, bins = quantiles of the reference scores."""
    ref, cur = np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)
    q = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    # outer edges open; a reference with 1-2 distinct values gets "below / equal / above" bins
    inner = q[1:-1] if len(q) > 2 else np.r_[q, np.nextafter(q[-1], np.inf)]
    edges = np.r_[-np.inf, inner, np.inf]
    p = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    p, c = np.clip(p, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - p) * np.log(c / p)))


def share_shift(ref, cur) -> float:
    """Total variation distance between two category mixes (e.g. JPEG/PNG/WEBP)."""
    a = pd.Series(list(ref)).fillna("none").value_counts(normalize=True)
    b = pd.Series(list(cur)).fillna("none").value_counts(normalize=True)
    a, b = a.align(b, fill_value=0.0)
    return round(float(0.5 * np.abs(a - b).sum()), 9)  # rounded so 2/10 vs 0/10 is exactly 0.2


def drift_report(ref_scores, cur_scores, threshold: float = 0.5, cfg: dict | None = None,
                 ref_formats=None, cur_formats=None) -> dict:
    """Compare a window of live scores with the reference (e.g. clean test scores).
    status: ok / warn / alert / too_few. Format mix only ever raises a warn."""
    c = {**DRIFT_DEFAULTS, **(cfg or {})}
    ref, cur = np.asarray(ref_scores, dtype=float), np.asarray(cur_scores, dtype=float)
    r = {"n_ref": len(ref), "n_cur": len(cur),
         "mean_ref": float(ref.mean()), "mean_cur": float(cur.mean()) if len(cur) else float("nan"),
         "fake_rate_ref": float((ref >= threshold).mean()),
         "fake_rate_cur": float((cur >= threshold).mean()) if len(cur) else float("nan")}
    if len(cur) < c["min_window"]:
        return {**r, "psi": float("nan"), "ks": float("nan"), "ks_p": float("nan"),
                "status": "too_few", "reasons": [f"only {len(cur)} predictions (< {c['min_window']})"]}
    ks = ks_2samp(ref, cur)
    r.update(psi=psi(ref, cur, c["bins"]), ks=float(ks.statistic), ks_p=float(ks.pvalue))
    reasons, status = [], "ok"
    if r["psi"] >= c["psi_alert"]:
        status = "alert"
        reasons.append(f"score PSI {r['psi']:.3f} >= {c['psi_alert']}")
    elif r["psi"] >= c["psi_warn"]:
        status = "warn"
        reasons.append(f"score PSI {r['psi']:.3f} >= {c['psi_warn']}")
    d = r["fake_rate_cur"] - r["fake_rate_ref"]
    if abs(d) >= c["fake_rate_tol"]:
        status = "alert"
        reasons.append(f"share called fake moved {d:+.3f} ({r['fake_rate_ref']:.3f} -> {r['fake_rate_cur']:.3f})")
    if ref_formats is not None and cur_formats is not None:
        r["format_shift"] = share_shift(ref_formats, cur_formats)
        if r["format_shift"] >= c["format_tv_warn"]:
            status = "alert" if status == "alert" else "warn"
            reasons.append(f"input format mix changed (TV distance {r['format_shift']:.2f})")
    return {**r, "status": status, "reasons": reasons}


def live_traffic(log: pd.DataFrame, sources=("api",)) -> pd.DataFrame:
    """Rows of the prediction log that count as real traffic: scored (no error), from the given
    sources, and not a damaged copy made in the lab stress test."""
    if log.empty:
        return log
    keep = log["p_fake"].notna() if "p_fake" in log else pd.Series(False, index=log.index)
    if "source" in log and sources is not None:
        keep &= log["source"].isin(sources)
    if "steps" in log:
        keep &= log["steps"].map(lambda s: not s if isinstance(s, list) else True)
    return log.loc[keep]


def drift_over_time(log: pd.DataFrame, ref_scores, threshold: float = 0.5, freq: str = "D",
                    cfg: dict | None = None, sources=("api",), ref_formats=None) -> pd.DataFrame:
    """drift_report per model and time window of the prediction log (columns ts, model, p_fake).
    ref_scores: {model name: reference scores}, or one array used for every model.
    ref_formats: optional list of reference upload formats, compared with input.format of the log."""
    log = live_traffic(log, sources)
    rows = []
    if log.empty:
        return pd.DataFrame(rows)
    for (model, t), g in log.groupby(["model", pd.Grouper(key="ts", freq=freq)]):
        ref = ref_scores.get(model) if isinstance(ref_scores, dict) else ref_scores
        if not len(g) or ref is None:
            continue
        cur_formats = g["input"].map(lambda i: i.get("format") if isinstance(i, dict) else None) if "input" in g else None
        rep = drift_report(ref, g["p_fake"], threshold, cfg, ref_formats, cur_formats if ref_formats is not None else None)
        rows.append({"model": model, "window": t, **{k: v for k, v in rep.items() if k != "reasons"},
                     "reasons": "; ".join(rep["reasons"])})
    return pd.DataFrame(rows)


def threshold_at_fpr(y, scores, max_fpr: float = 0.05) -> float:
    """Lowest threshold whose false positive rate (real called fake, score >= t) is <= max_fpr."""
    y, s = np.asarray(y).astype(int), np.asarray(scores, dtype=float)
    real = np.sort(s[y == 0])
    if not len(real):
        raise ValueError("threshold_at_fpr needs at least one real (y = 0) score")
    # we call fake if s >= t, so t must be above the top max_fpr share of real scores
    k = int(np.floor(max_fpr * len(real)))
    if k >= len(real):
        return float(real[0])  # every real may be called fake
    if k == 0:
        return float(np.nextafter(real[-1], np.inf))
    return float(np.nextafter(real[-k - 1], np.inf))


def promotion_decision(current: dict, candidate: dict, rule: dict, gain_ci_low: float | None = None) -> dict:
    """Should the candidate replace the deployed (current) model? It must pass every check of ONE path.
    Dicts: mean_unseen_auroc, seen_auroc, and optionally worst_condition_auroc, damage_auroc
    (mean unseen AUROC after the 'social' re-upload), latency_ms (p95).
    accuracy path: mean unseen AUROC gain >= min_gain_unseen and gain_ci_low > 0 (paired bootstrap, src/stats.py).
    robustness path: clean mean unseen AUROC drops by <= robust_max_drop_unseen and
    damage_auroc rises by >= robust_min_gain_damage.
    Both: SD1.4 drop <= max_drop_seen, worst-condition drop <= max_drop_worst_condition, p95 <= max_latency_ms."""
    gain = candidate["mean_unseen_auroc"] - current["mean_unseen_auroc"]
    common = {"seen_ok": current["seen_auroc"] - candidate["seen_auroc"] <= rule["max_drop_seen"]}
    if "worst_condition_auroc" in current and "worst_condition_auroc" in candidate:
        common["robust_ok"] = (current["worst_condition_auroc"] - candidate["worst_condition_auroc"]
                               <= rule["max_drop_worst_condition"])
    if "latency_ms" in candidate:
        common["latency_ok"] = candidate["latency_ms"] <= rule["max_latency_ms"]
    acc = {"unseen_gain": gain >= rule["min_gain_unseen"]}
    if gain_ci_low is not None:
        acc["gain_significant"] = gain_ci_low > 0
    rob = {}
    damage_gain = None
    if "robust_min_gain_damage" in rule and "damage_auroc" in current and "damage_auroc" in candidate:
        damage_gain = candidate["damage_auroc"] - current["damage_auroc"]
        rob = {"unseen_drop_ok": -gain <= rule["robust_max_drop_unseen"],
               "damage_gain": damage_gain >= rule["robust_min_gain_damage"]}
    acc_ok = all({**acc, **common}.values())
    rob_ok = bool(rob) and all({**rob, **common}.values())
    path = "accuracy" if acc_ok else "robustness" if rob_ok else None
    return {"promote": path is not None, "path": path, "gain_unseen": float(gain),
            "gain_damage": None if damage_gain is None else float(damage_gain),
            "checks": {**common, **{f"acc_{k}": v for k, v in acc.items()}, **{f"rob_{k}": v for k, v in rob.items()}}}
