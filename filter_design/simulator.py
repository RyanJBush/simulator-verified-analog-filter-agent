"""One bounded native ngspice process per invocation, including verification."""
import json
import math
import subprocess
import sys

import numpy as np

from .core import GRIDS, NETLIST, PART_NAMES, score


def sweep(parts, start, stop):
    if len(parts) != 4 or any(value not in grid for value, grid in zip(parts, GRIDS)):
        raise ValueError("Invalid component proposal")
    # DEC can finish one point short when the requested end falls between grid points.
    intervals = 200 * (math.log10(stop) - math.log10(start))
    grid_stop = stop
    if not math.isclose(intervals, round(intervals), rel_tol=0, abs_tol=1e-10):
        grid_stop = 10 ** (math.log10(start) + math.ceil(intervals) / 200)
    circuit = NETLIST.format(**dict(zip(PART_NAMES, parts)), f_start=start, f_stop=grid_stop)
    # A child process allows a hung native DLL to be terminated after 30 seconds.
    completed = subprocess.run([sys.executable, "-m", "filter_design.simulator"],
                               input=circuit, capture_output=True, text=True, timeout=30)
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or f"ngspice worker exit {completed.returncode}")
    payload = json.loads(completed.stdout)
    return np.asarray(payload["frequency"]), np.asarray(payload["gain"]), payload["version"]


def measure(spec, parts):
    freq, gain, _ = sweep(parts, spec.start, spec.stop)
    return score(spec, freq, gain)


def worker():
    from PySpice.Spice.NgSpice.Shared import NgSpiceShared
    engine = NgSpiceShared.new_instance()
    engine.load_circuit(sys.stdin.read())
    engine.run()
    plot = engine.plot(None, engine.last_plot)
    freq = np.asarray(plot["frequency"].to_waveform(to_real=True))
    voltage = np.asarray(plot["out"].to_waveform())
    gain = 20 * np.log10(np.abs(voltage))
    print(json.dumps(dict(frequency=freq.tolist(), gain=gain.tolist(),
                          version=engine.ngspice_version), allow_nan=False))


if __name__ == "__main__":
    worker()
