"""Ca traces at buffered vs. unbuffered synapses of a local-buffer sweep.

One figure per (ecm_total, local_width) pair: a grid of ECS ratio (rows) x buffered
fraction (columns), each panel showing the mean and IQR band of the local-ECS Ca
trace over the buffered synapses (``local_target.npy``) and over the rest. All panels
of a figure share both axes.

    uv run scripts/ongoing_work/tissue_kinetics/plot_local_buffer.py results/local-buffer-sweep_<stamp>

Output: ``<sweep>/plots/local_buffer_traces_<ecm_total>_<local_width>.png``.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bmbcsim.simulation.result_io import find_run_dirs, run_labels
from analysis import compute_local_ca

sweep = Path(sys.argv[1])
runs = {}  # (ecm_total, local_width) -> {(ecs_ratio, local_fraction): run}
for run in find_run_dirs(sweep):
    lab = run_labels(run, sweep)
    runs.setdefault((lab["ecm_total"], lab["local_width"]), {})[
        float(lab["ecs_ratio"]), float(lab["local_fraction"])] = run

(sweep / "plots").mkdir(exist_ok=True)
for (total, width), grid in sorted(runs.items()):
    ecs = sorted({e for e, _ in grid})
    fractions = sorted({f for _, f in grid}, reverse=True)
    fig, axes = plt.subplots(len(ecs), len(fractions), sharex=True, sharey=True, squeeze=False,
                             figsize=(3.6 * len(fractions), 2.6 * len(ecs)))
    for i, e in enumerate(ecs):
        for j, f in enumerate(fractions):
            ax = axes[i, j]
            times, ca = compute_local_ca(str(grid[e, f]))
            buffered = np.zeros(ca.shape[1], dtype=bool)
            buffered[np.load(grid[e, f] / "local_target.npy")] = True
            for mask, name, color in ((~buffered, "unbuffered", "C0"), (buffered, "buffered", "C1")):
                if not mask.any():
                    continue
                lo, hi = np.percentile(ca[:, mask], [25, 75], axis=1)
                ax.fill_between(times, lo, hi, color=color, alpha=0.3, lw=0)
                ax.plot(times, ca[:, mask].mean(axis=1), color=color, label=f"{name} (n={mask.sum()})")
            ax.set_title(f"ECS {e:g}, buffer at {f:g} of synapses", fontsize=9)
            ax.legend(fontsize=7, loc="lower right")
            ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("local [Ca] (mM)")
    fig.suptitle(f"{sweep.name}: ecm_total {total}, local_width {width} (mean, IQR band)", fontsize=10)
    fig.tight_layout()
    out = sweep / "plots" / f"local_buffer_traces_{total}_{width}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out)
