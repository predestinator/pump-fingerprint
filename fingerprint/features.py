"""Seven numbers per pump run, scaled by that pump's own normal running current."""
import numpy as np

from .simulate import RATE_HZ

NAMES = ["start_s", "inrush_ratio", "steady_ratio", "ripple", "surge_power", "late_drop", "early_vs_late"]


def baseline(healthy_runs: list[np.ndarray]) -> float:
    """A pump's normal running current, learned from its first runs (the first week)."""
    return float(np.median([np.median(r[10 * RATE_HZ:]) for r in healthy_runs]))


def features(x: np.ndarray, normal_amps: float) -> np.ndarray:
    steady = x[10 * RATE_HZ:]
    level = np.median(steady)
    start_s = np.argmax(x < 1.5 * level) / RATE_HZ
    inrush_ratio = x[:5].max() / normal_amps

    detrended = steady - np.convolve(steady, np.ones(30) / 30, mode="same")
    ripple = detrended[15:-15].std() / level

    spectrum = np.abs(np.fft.rfft(steady - steady.mean())) ** 2
    freqs = np.fft.rfftfreq(len(steady), 1 / RATE_HZ)
    band = (freqs >= 0.1) & (freqs <= 1.0)
    surge_power = spectrum[band].sum() / (spectrum.sum() + 1e-9)

    early = np.median(x[int(3 * RATE_HZ):int(6 * RATE_HZ)])
    late = np.median(x[-10 * RATE_HZ:])
    return np.array([
        start_s,
        inrush_ratio,
        level / normal_amps,
        ripple,
        surge_power,
        (early - late) / normal_amps,
        late / early,
    ])
