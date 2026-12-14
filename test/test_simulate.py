import numpy as np
import pytest

from fingerprint.features import NAMES, baseline, features
from fingerprint.simulate import CLASSES, trace


def feats(kind, seed=0, amps=4.2):
    rng = np.random.default_rng(seed)
    normal = baseline([trace("healthy", amps, rng) for _ in range(5)])
    return dict(zip(NAMES, features(trace(kind, amps, rng), normal)))


def test_healthy_run_settles_at_its_own_normal():
    f = feats("healthy")
    assert f["steady_ratio"] == pytest.approx(1.0, abs=0.07)
    assert f["start_s"] < 0.6
    assert f["inrush_ratio"] > 3


def test_dry_run_falls_off_after_starting_normally():
    f = feats("dry_run")
    assert f["late_drop"] > 0.25
    assert f["early_vs_late"] < 0.75


def test_air_lock_is_low_from_the_start_and_surges():
    f, h = feats("air_lock"), feats("healthy")
    assert f["steady_ratio"] < 0.85
    assert abs(f["late_drop"]) < 0.15
    assert f["surge_power"] > 3 * h["surge_power"]


def test_choked_pump_runs_rough():
    assert feats("choked")["ripple"] > 3 * feats("healthy")["ripple"]


def test_weak_capacitor_starts_slowly_and_runs_hot():
    f = feats("capacitor")
    assert f["start_s"] > 0.9
    assert f["steady_ratio"] > 1.05


def test_features_do_not_depend_on_pump_size():
    small, big = feats("dry_run", seed=3, amps=2.8), feats("dry_run", seed=3, amps=7.0)
    assert small["steady_ratio"] == pytest.approx(big["steady_ratio"], abs=0.05)


def test_trace_is_repeatable_for_a_seed():
    a = trace("choked", 4.2, np.random.default_rng(5))
    b = trace("choked", 4.2, np.random.default_rng(5))
    assert np.array_equal(a, b)
    assert len(CLASSES) == 5
