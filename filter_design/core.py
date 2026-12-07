"""Public specifications, preferred values, and measurement of an AC sweep."""
import json
import math
from dataclasses import dataclass, fields

import numpy as np


def decades(values, suffix):
    return tuple(f"{v / 10:.1f}{suffix}" for v in values) + tuple(f"{v}{suffix}" for v in values)


RESISTORS = decades((10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30,
                     33, 36, 39, 43, 47, 51, 56, 62, 68, 75, 82, 91), "k")
CAPACITORS = decades((10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82), "n")
GRIDS = (RESISTORS, RESISTORS, CAPACITORS, CAPACITORS)
PART_NAMES = ("R1", "R2", "C1", "C2")
HALF_POWER = 10 * math.log10(0.5)
NETLIST = """Unity-gain Sallen-Key low-pass
V1 in 0 DC 0 AC 1
R1 in a {R1}
R2 a b {R2}
C1 a out {C1}
C2 b 0 {C2}
E1 out 0 b 0 1
RL out 0 10k
.ac dec 200 {f_start} {f_stop}
.end"""


@dataclass(frozen=True)
class Spec:
    fc_target_hz: float
    fc_tol_frac: float
    fs_hz: float
    a_min_db: float
    peak_max_db: float
    sim_budget: int
    attempt_cap: int

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number")
        if not 0 < self.fc_tol_frac <= 0.2 or self.fc_target_hz <= 0:
            raise ValueError("Require positive cutoff and a tolerance in (0, 0.2]")
        if self.fs_hz <= self.fc_target_hz * (1 + self.fc_tol_frac):
            raise ValueError("Stopband test must be above the entire cutoff window")
        if self.a_min_db <= 0 or self.peak_max_db < 0:
            raise ValueError("Require positive attenuation and a nonnegative peaking limit")
        if type(self.sim_budget) is not int or not 1 <= self.sim_budget <= 200:
            raise ValueError("sim_budget must be an integer from 1 to 200")
        if type(self.attempt_cap) is not int or self.attempt_cap < 1:
            raise ValueError("attempt_cap must be a positive integer")
        if self.start <= 0 or not math.isfinite(self.stop):
            raise ValueError("Sweep endpoints exceed the supported frequency range")

    @property
    def start(self):
        return self.fc_target_hz / 100

    @property
    def stop(self):
        return max(100 * self.fc_target_hz, 10 * self.fs_hz)

    @classmethod
    def load(cls, path):
        from pathlib import Path
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or set(data) != {field.name for field in fields(cls)}:
            raise ValueError("Spec must contain exactly the seven public experiment fields")
        return cls(**data)


def crossing(freq, gain, threshold):
    below = np.flatnonzero(gain <= threshold)
    if not len(below):
        return "ABOVE_SWEEP", None
    i = int(below[0])
    if np.any(gain[i + 1:] > threshold):
        raise ValueError("RECROSS: response rises above the threshold after crossing")
    if i == 0:
        return "BELOW_SWEEP", None
    if gain[i] == threshold:
        return "OK", float(freq[i])
    fraction = (threshold - gain[i-1]) / (gain[i] - gain[i-1])
    return "OK", float(freq[i-1] * (freq[i] / freq[i-1]) ** fraction)


def score(spec, freq, gain):
    freq, gain = np.asarray(freq, dtype=float), np.asarray(gain, dtype=float)
    if (freq.ndim != 1 or freq.size < 2 or freq.shape != gain.shape
            or not np.all(np.isfinite(freq)) or not np.all(np.isfinite(gain))
            or freq[0] <= 0 or np.any(np.diff(freq) <= 0)):
        raise ValueError("Missing, invalid or nonfinite sweep data")
    if not math.isclose(freq[0], spec.start, rel_tol=1e-9) or freq[-1] < spec.stop * (1 - 1e-9):
        raise ValueError("Sweep does not cover the configured endpoints")
    # A bracketing point beyond the configured sweep is for interpolation only.
    if freq[-1] > spec.stop:
        end = np.searchsorted(freq, spec.stop)
        endpoint_gain = np.interp(math.log10(spec.stop), np.log10(freq), gain)
        freq = np.append(freq[:end], spec.stop)
        gain = np.append(gain[:end], endpoint_gain)
    status, fc = crossing(freq, gain, HALF_POWER)
    _, diagnostic = crossing(freq, gain, -3.0)
    attenuation = -float(np.interp(math.log10(spec.fs_hz), np.log10(freq), gain))
    peak = None if status == "BELOW_SWEEP" else max(0.0, float(np.max(gain)))
    bound = error_bound = error_pct = None
    if fc is None:
        above = status == "ABOVE_SWEEP"
        limit, sign = (spec.stop, ">") if above else (spec.start, "<")
        signed_error = limit / spec.fc_target_hz - 1
        bound = f"{sign} {limit:g} Hz"
        error_bound = f"{sign} {100 * signed_error:+g}%"
    else:
        signed_error = fc / spec.fc_target_hz - 1
        error_pct = 100 * signed_error
    violation = (max(0.0, abs(signed_error) - spec.fc_tol_frac) / spec.fc_tol_frac
                 + max(0.0, spec.a_min_db - attenuation) / 3
                 + max(0.0, (peak or 0.0) - spec.peak_max_db))
    return dict(status=status, fc_hz=fc, fc_3db_hz=diagnostic, fc_err_pct=error_pct,
                fc_bound=bound, fc_err_bound=error_bound, A=attenuation, P=peak, V=violation,
                P_lower_bound=status == "ABOVE_SWEEP", V_lower_bound=fc is None,
                PEAK_NEAR_LIMIT=peak is not None and abs(peak - spec.peak_max_db) <= 0.001,
                RECROSS=False, passed=status == "OK" and violation == 0)
