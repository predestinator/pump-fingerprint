"""Trains on simulated pumps, tests on pumps it hasn't seen, writes the C header
and a picture of what each fault looks like.

    python train.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fingerprint.features import NAMES, baseline, features  # noqa: E402
from fingerprint.model import Model, threshold_cutoff, to_c_header  # noqa: E402
from fingerprint.simulate import CLASSES, RATE_HZ, dataset, trace  # noqa: E402

ROOT = Path(__file__).parent
TRAIN_PUMPS = [2.8, 3.6, 4.2, 5.5, 7.0]     # running amps: 0.5 HP to 1.5 HP
TEST_PUMPS = [3.1, 4.8, 6.2]                # pumps the model never saw


def featurise(pumps, runs, seed):
    xs, ys, rated = dataset(pumps, runs, seed)
    rng = np.random.default_rng(seed + 1)
    normals = {a: baseline([trace("healthy", a, rng) for _ in range(7)]) for a in pumps}
    return np.array([features(x, normals[a]) for x, a in zip(xs, rated)]), np.array(ys)


def confusion(y, p):
    m = np.zeros((len(CLASSES), len(CLASSES)), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def main():
    xtr, ytr = featurise(TRAIN_PUMPS, 40, seed=1)
    xte, yte = featurise(TEST_PUMPS, 40, seed=2)
    model = Model.fit(xtr, ytr, len(CLASSES))
    pred = model.predict(xte)
    cut = threshold_cutoff(xte[:, NAMES.index("steady_ratio")])

    acc = float((pred == yte).mean())
    # Score the cut-off only on the question it answers: is this a dry run?
    dry = yte == CLASSES.index("dry_run")
    cut_false_alarms = {CLASSES[c]: int(((yte == c) & (cut == 1)).sum()) for c in range(len(CLASSES)) if c != 1}
    report = {
        "model_accuracy_unseen_pumps": round(acc, 3),
        "confusion_rows_true_cols_pred": confusion(yte, pred).tolist(),
        "classes": CLASSES,
        "cutoff_catches_dry_runs": f"{int((cut[dry] == 1).sum())}/{int(dry.sum())}",
        "cutoff_false_dry_run_alarms_by_true_class": cut_false_alarms,
    }
    (ROOT / "demo").mkdir(exist_ok=True)
    (ROOT / "demo" / "report.json").write_text(json.dumps(report, indent=1))
    (ROOT / "firmware").mkdir(exist_ok=True)
    (ROOT / "firmware" / "pump_model.h").write_text(to_c_header(model, NAMES, CLASSES))
    np.savetxt(ROOT / "firmware" / "test_vectors.csv",
               np.column_stack([xte[:40], pred[:40]]), delimiter=",", fmt="%.7g")
    print(json.dumps(report, indent=1))

    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(len(CLASSES), 1, figsize=(8, 9), sharex=True)
    t = np.arange(RATE_HZ * 60) / RATE_HZ
    for ax, kind in zip(axes, CLASSES):
        ax.plot(t, trace(kind, 4.2, rng), lw=0.8)
        ax.axhline(4.2 * 0.8, color="grey", ls="--", lw=0.8)
        ax.set_ylim(0, 8)
        ax.set_ylabel("A")
        ax.set_title(kind.replace("_", " "), loc="left", fontsize=10)
    axes[-1].set_xlabel("seconds since switch-on (dashed line: a plain cut-off's 80% threshold)")
    fig.suptitle("Simulated current of a 1 HP pump (4.2 A running)")
    fig.tight_layout()
    fig.savefig(ROOT / "demo" / "fault_traces.png", dpi=120)


if __name__ == "__main__":
    main()
