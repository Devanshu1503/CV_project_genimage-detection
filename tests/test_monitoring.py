import numpy as np
import pandas as pd

from src.monitoring import drift_over_time, drift_report, promotion_decision, psi, share_shift, threshold_at_fpr

RULE = {"min_gain_unseen": 0.01, "max_drop_seen": 0.01, "max_drop_worst_condition": 0.02, "max_latency_ms": 500}


def test_psi():
    rng = np.random.default_rng(0)
    ref = rng.beta(2, 5, 5000)
    assert psi(ref, rng.beta(2, 5, 5000)) < 0.02
    assert psi(ref, rng.beta(5, 2, 5000)) > 0.25


def test_drift_report():
    rng = np.random.default_rng(1)
    ref = rng.random(2000)
    assert drift_report(ref, rng.random(1000))["status"] == "ok"
    assert drift_report(ref, rng.random(50))["status"] == "too_few"
    shifted = drift_report(ref, rng.random(1000) * 0.5)  # everything looks more real
    assert shifted["status"] == "alert" and shifted["fake_rate_cur"] < 0.05
    fm = drift_report(ref, rng.random(1000), ref_formats=["JPEG"] * 10, cur_formats=["PNG"] * 5 + ["JPEG"] * 5)
    assert fm["format_shift"] == 0.5 and fm["status"] == "warn"


def test_share_shift():
    assert share_shift(["a", "b"], ["a", "b"]) == 0
    assert share_shift(["a"], ["b"]) == 1


def test_drift_over_time():
    rng = np.random.default_rng(2)
    ts = pd.date_range("2026-01-01", periods=600, freq="h")
    log = pd.DataFrame({"ts": ts, "p_fake": np.r_[rng.random(300), rng.random(300) * 0.3], "model": "m"})
    out = drift_over_time(log, rng.random(2000), freq="5D", cfg={"min_window": 50})
    assert out["status"].iloc[0] == "ok" and out["status"].iloc[-1] == "alert"


def test_threshold_at_fpr():
    y = np.r_[np.zeros(100), np.ones(100)]
    s = np.r_[np.linspace(0, 1, 100), np.ones(100)]
    t = threshold_at_fpr(y, s, 0.05)
    assert ((s[y == 0] >= t).mean() <= 0.05) and ((s[y == 0] >= t).sum() == 5)
    assert (s[y == 0] >= threshold_at_fpr(y, s, 0.0)).sum() == 0


def test_promotion():
    champ = {"mean_unseen_auroc": 0.83, "seen_auroc": 0.98, "worst_condition_auroc": 0.73}
    good = {"mean_unseen_auroc": 0.86, "seen_auroc": 0.975, "worst_condition_auroc": 0.74, "latency_ms": 120}
    assert promotion_decision(champ, good, RULE, gain_ci_low=0.01)["promote"]
    assert not promotion_decision(champ, good, RULE, gain_ci_low=-0.002)["promote"]
    worse_seen = {**good, "seen_auroc": 0.95}
    assert not promotion_decision(champ, worse_seen, RULE)["promote"]
