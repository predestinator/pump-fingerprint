"""Synthetic current envelopes for a single-phase pump, one value per 100 ms.

This is a stand-in until real traces exist. Each fault is modelled on how it
is usually described by pump repair people and motor texts, not on measured
data, and the numbers below are the assumptions:

  healthy     inrush about 5x for 0.3 s, then steady running current, 1% ripple
  dry_run     starts normally, loses prime 5 to 25 s in, current falls to 55-70%
  air_lock    low current from the start (65-80%) with slow surges as air passes
  choked      blocked inlet or clogged impeller: 78-90% current, rough (cavitation)
  capacitor   weak start capacitor: inrush lasts 1-3 s, then runs at 108-125%
"""
import numpy as np

CLASSES = ["healthy", "dry_run", "air_lock", "choked", "capacitor"]
RATE_HZ = 10
SECONDS = 60


def trace(kind: str, rated_amps: float, rng: np.random.Generator) -> np.ndarray:
    n = RATE_HZ * SECONDS
    t = np.arange(n) / RATE_HZ
    run = rated_amps * rng.uniform(0.95, 1.05)
    start_s = 0.3 * rng.uniform(0.8, 1.3)
    level = np.full(n, run)
    ripple = 0.01

    if kind == "dry_run":
        lose_at = rng.uniform(5, 25)
        drop = rng.uniform(0.55, 0.70)
        fall = np.clip((t - lose_at) / rng.uniform(1, 3), 0, 1)
        level = run * (1 - fall * (1 - drop))
        ripple = 0.006
    elif kind == "air_lock":
        base = rng.uniform(0.65, 0.80)
        surge = rng.uniform(0.05, 0.10) * np.sin(2 * np.pi * rng.uniform(0.15, 0.6) * t + rng.uniform(0, 6))
        level = run * (base + surge)
    elif kind == "choked":
        level = np.full(n, run * rng.uniform(0.78, 0.90))
        ripple = rng.uniform(0.04, 0.07)
    elif kind == "capacitor":
        start_s = rng.uniform(1.0, 3.0)
        level = np.full(n, run * rng.uniform(1.08, 1.25))

    inrush = 5 * run * rng.uniform(0.85, 1.15)
    starting = t < start_s
    level = np.where(starting, inrush - (inrush - level) * (t / start_s) ** 3, level)
    noise = rng.normal(0, ripple, n) * level
    # ACS712 resolution through a 10-bit-ish path: about 26 mA a step on a 5 A part
    return np.round((level + noise) / 0.026) * 0.026


def dataset(pumps: list[float], runs_per_class: int, seed: int) -> tuple[list[np.ndarray], list[int], list[float]]:
    rng = np.random.default_rng(seed)
    xs, ys, rated = [], [], []
    for amps in pumps:
        for label, kind in enumerate(CLASSES):
            for _ in range(runs_per_class):
                xs.append(trace(kind, amps, rng))
                ys.append(label)
                rated.append(amps)
    return xs, ys, rated
