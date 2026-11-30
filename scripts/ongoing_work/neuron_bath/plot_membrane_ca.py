"""Free Ca2+ at the membrane, inside and outside the cell, for one or more bath sweeps.

One column per sweep directory, rows inside / outside: the mean free Ca2+ over the
membrane vertices on the cell side and on the bath side (the uptake is spread over the
whole membrane, so the membrane is the synapse), one curve per bath concentration. The
bath side is shown as the change from its initial value, which is tiny against the bath
concentration itself.

    uv run scripts/ongoing_work/neuron_bath/plot_membrane_ca.py <sweep_dir> [<sweep_dir> ...]

Output: ``membrane_ca.png`` in the last sweep directory.
"""
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from astropy import units as u

from bmbcsim.simulation.result_io import find_run_dirs


def membrane_ca(run):
    """Bath Ca (mM), times (s) and the membrane-mean free Ca (mM) on the cell and bath side."""
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    geom = cfg["geometry"]
    center = [u.Quantity(s).to_value("um") / 2 for s in geom["box"]]
    radius = u.Quantity(geom["cell_diameter"]).to_value("um") / 2
    with h5py.File(run / "snapshot.h5") as h5:
        # Membrane vertices exist twice, once per compartment.
        on_membrane = np.abs(np.linalg.norm(h5["mesh/points"][:] - center, axis=1) - radius) < 1e-3
        sides = [on_membrane & (h5[f"compartments/{c}"][:] > 0.5) for c in ("cell", "ecs")]
        assert all(s.any() for s in sides), f"no membrane vertices found in {run}"
        ca = np.array([h5["data/Ca"][k][:] for k in sorted(h5["data/Ca"])])
        times = h5["data/time"][:] / 1e3
    return cfg, times, [ca[:, s].mean(axis=1) for s in sides]


sweeps = [Path(p) for p in sys.argv[1:]]
fig, axes = plt.subplots(2, len(sweeps), sharex=True, squeeze=False,
                         figsize=(5.5 * len(sweeps), 7))
for col, sweep in enumerate(sweeps):
    runs = sorted((membrane_ca(run) for run in find_run_dirs(sweep)),
                  key=lambda r: -u.Quantity(r[0]["diffusion"]["ca_ecs"]).value)
    cfg = runs[0][0]
    parts = [name for name, on in (("buffer", cfg["buffer"].get("enabled", True)),
                                   ("extrusion", cfg["uptake"].get("extrusion", True))) if on]
    inside_max = max(r[2][0].max() for r in runs)
    scale, unit = (1e6, "nM") if inside_max < 1e-3 else (1e3, "uM") if inside_max < 1 else (1, "mM")
    for (cfg, times, (inside, outside)), color in zip(runs, plt.cm.Blues(np.linspace(0.95, 0.35, len(runs)))):
        label = cfg["diffusion"]["ca_ecs"]
        axes[0, col].plot(times, inside * scale, color=color, label=label)
        axes[1, col].plot(times, (outside - outside[0]) * 1e3, color=color, label=label)
    axes[0, col].set_title("with " + " and ".join(parts) if parts else "no buffer, no extrusion")
    axes[0, col].set_ylabel(rf"free [Ca$^{{2+}}$] inside, at membrane ({unit})")
    axes[1, col].set_ylabel(r"$\Delta$[Ca$^{2+}$] outside, at membrane (uM)")
    axes[1, col].set_xlabel("time (s)")
    for ax in axes[:, col]:
        ax.grid(alpha=0.3)
        ax.legend(title="bath", fontsize=8)
fig.tight_layout()
out = sweeps[-1] / "membrane_ca.png"
fig.savefig(out, dpi=150)
print(out)
