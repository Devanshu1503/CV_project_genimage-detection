"""Monitoring: score drift (PSI, KS), fake-rate shift, input format mix, threshold picking, promotion rule."""
# Refs: PSI as used in credit scoring (Yurdakul 2018, "Statistical properties of the population stability index")
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(ref, cur, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index, bins = quantiles of the reference scores."""
    ref, cur = np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def share_shift(ref, cur) -> float:
    """Total variation distance between two category mixes (e.g. JPEG/PNG/WEBP)."""
    a = pd.Series(ref).fillna("none").value_counts(normalize=True)
    b = pd.Series(cur).fillna("none").value_counts(normalize=True)
    a, b = a.align(b, fill_value=0.0)
    return float(0.5 * np.abs(a - b).sum())


def drift_report(ref_scores, cur_scores, threshold: float = 0.5, cfg: dict | None = None,
                 ref_formats=None, cur_formats=None) -> dict:
    """Compare a window of live scores with the reference (e.g. clean val scores).
    status: ok / warn / alert / too_few."""
    c = {"bins": 10, "psi_warn": 0.1, "psi_alert": 0.25, "fake_rate_tol": 0.10, "min_window": 200, **(cfg or {})}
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
        if r["format_shift"] >= 0.2:
            status = "alert" if status == "alert" else "warn"
            reasons.append(f"input format mix changed (TV distance {r['format_shift']:.2f})")
    return {**r, "status": status, "reasons": reasons}


def drift_over_time(log: pd.DataFrame, ref_scores, threshold: float = 0.5, freq: str = "D",
                    cfg: dict | None = None) -> pd.DataFrame:
    """drift_report per time window of the prediction log (columns ts, p_fake, model)."""
    rows = []
    for (model, t), g in log.groupby(["model", pd.Grouper(key="ts", freq=freq)]):
        if len(g):
            rep = drift_report(ref_scores, g["p_fake"], threshold, cfg)
            rows.append({"model": model, "window": t, **{k: v for k, v in rep.items() if k != "reasons"},
                         "reasons": "; ".join(rep["reasons"])})
    return pd.DataFrame(rows)


def threshold_at_fpr(y, scores, max_fpr: float = 0.05) -> float:
    """Lowest threshold whose false positive rate (real called fake) is <= max_fpr."""
    y, s = np.asarray(y).astype(int), np.asarray(scores, dtype=float)
    real = np.sort(s[y == 0])
    # we call fake if s >= t, so t must be above the top max_fpr share of real scores
    k = int(np.floor(max_fpr * len(real)))
    if k == 0:
        return float(np.nextafter(real[-1], np.inf))
    return float(np.nextafter(real[-k - 1], np.inf))


def promotion_decision(champion: dict, challenger: dict, rule: dict, gain_ci_low: float | None = None) -> dict:
    """Champion/challenger rule. Dicts: mean_unseen_auroc, seen_auroc, worst_condition_auroc, latency_ms.
    gain_ci_low = lower 95% bound of the paired bootstrap gain in mean unseen AUROC (src/stats.py)."""
    checks = {}
    gain = challenger["mean_unseen_auroc"] - champion["mean_unseen_auroc"]
    checks["unseen_gain"] = gain >= rule["min_gain_unseen"]
    if gain_ci_low is not None:
        checks["gain_significant"] = gain_ci_low > 0
    checks["seen_ok"] = champion["seen_auroc"] - challenger["seen_auroc"] <= rule["max_drop_seen"]
    if "worst_condition_auroc" in champion and "worst_condition_auroc" in challenger:
        checks["robust_ok"] = (champion["worst_condition_auroc"] - challenger["worst_condition_auroc"]
                               <= rule["max_drop_worst_condition"])
    if "latency_ms" in challenger:
        checks["latency_ok"] = challenger["latency_ms"] <= rule["max_latency_ms"]
    return {"promote": all(checks.values()), "gain_unseen": float(gain), "checks": checks}
