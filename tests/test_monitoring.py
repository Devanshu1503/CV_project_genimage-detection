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


def test_psi_and_threshold_edge_cases():
    assert psi(np.full(100, 0.3), np.full(50, 0.3)) < 1e-6          # constant reference, no crash
    assert psi(np.full(100, 0.3), np.full(50, 0.9)) > 1             # and a shift still shows
    y = np.r_[np.zeros(10), np.ones(10)]; s = np.linspace(0, 1, 20)
    assert threshold_at_fpr(y, s, 1.0) <= s[y == 0].min()
    import pytest
    with pytest.raises(ValueError):
        threshold_at_fpr(np.ones(5), np.ones(5))


def test_drift_over_time_per_model_refs_and_filters():
    rng = np.random.default_rng(3)
    ts = pd.date_range("2026-01-01", periods=400, freq="min")
    base = {"ts": ts, "p_fake": rng.random(400) * 0.3, "source": "api", "steps": [[]] * 400}
    log = pd.concat([pd.DataFrame({**base, "model": "a"}), pd.DataFrame({**base, "model": "b"}),
                     pd.DataFrame({"ts": ts[:300], "model": "a", "p_fake": rng.random(300), "source": "lab", "steps": [[["jpeg", 50]]] * 300}),
                     pd.DataFrame({"ts": ts[:5], "model": "a", "p_fake": np.nan, "source": "api", "error": 415})], ignore_index=True)
    refs = {"a": rng.random(2000) * 0.3, "b": rng.random(2000)}
    out = drift_over_time(log, refs, freq="D", cfg={"min_window": 50}).set_index("model")
    assert out.loc["a", "n_cur"] == 400 and out.loc["a", "status"] == "ok"   # lab + error rows dropped
    assert out.loc["b", "status"] == "alert"                                 # b compared with its own reference
    assert set(drift_over_time(log, {"a": refs["a"]}, freq="D", cfg={"min_window": 50})["model"]) == {"a"}


def test_format_mix_is_a_warning_with_config_cutoff():
    rng = np.random.default_rng(4)
    ref = rng.random(1000)
    r = drift_report(ref, rng.random(500), ref_formats=["JPEG"] * 10, cur_formats=["PNG"] * 2 + ["JPEG"] * 8)
    assert r["format_shift"] == 0.2 and r["status"] == "warn"
    r = drift_report(ref, rng.random(500), cfg={"format_tv_warn": 0.5}, ref_formats=["JPEG"] * 10, cur_formats=["PNG"] * 2 + ["JPEG"] * 8)
    assert r["status"] == "ok"


def test_promotion_robustness_path():
    rule = {**RULE, "robust_max_drop_unseen": 0.01, "robust_min_gain_damage": 0.02}
    cur = {"mean_unseen_auroc": 0.839, "seen_auroc": 0.985, "worst_condition_auroc": 0.719, "damage_auroc": 0.730}
    cand = {"mean_unseen_auroc": 0.834, "seen_auroc": 0.979, "worst_condition_auroc": 0.737, "damage_auroc": 0.773, "latency_ms": 71}
    d = promotion_decision(cur, cand, rule, gain_ci_low=-0.011)
    assert d["promote"] and d["path"] == "robustness" and abs(d["gain_damage"] - 0.043) < 1e-9
    worse = {**cand, "mean_unseen_auroc": 0.822}                        # clean drop 0.017 > 0.01
    assert not promotion_decision(cur, worse, rule, gain_ci_low=-0.02)["promote"]
    better = {**cand, "mean_unseen_auroc": 0.86}
    assert promotion_decision(cur, better, rule, gain_ci_low=0.01)["path"] == "accuracy"
