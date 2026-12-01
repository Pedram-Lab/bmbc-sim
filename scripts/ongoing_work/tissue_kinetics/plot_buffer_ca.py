"""Dose-response of the synaptic Ca depletion to the ECM buffer, per bath Ca and ECS ratio.

One figure per metric: a grid of bath Ca (rows) x ECS ratio (columns), each panel showing
the metric against the buffer concentration with one line per buffer placement (uniform
or a Gaussian of the given width at every synapse). The concentration is the ECS mean in
both cases, so a point compares the same amount of buffer, placed differently. Lines are the median over the
synapses, bands the IQR. The dashed line and grey band are the same for the runs without
buffer. Rows share the y-axis.

The metrics are the depletion depth (bath Ca minus the minimum of the local-ECS Ca trace)
and the time constant of the recovery, both from evaluate_depletion_kinetics.py. Every
run is classified by its own ``config.yaml``, so the no-buffer references can come from
any sweep or sweep subtree with the same protocol.

    uv run scripts/ongoing_work/tissue_kinetics/plot_buffer_ca.py <sweep_dir> [<reference_dir> ...]

Output: ``<sweep_dir>/plots/buffer_ca_{depth,recovery}.png``.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from astropy import units as u

from bmbcsim.simulation.result_io import find_run_dirs
from evaluate_depletion_kinetics import process_seed

METRICS = {"depth": r"depletion depth $C_0 - C_{min}$ (mM)", "recovery": "recovery time constant (ms)"}
COLORS = {"uniform": "k", "1 um": "tab:blue", "0.5 um": "tab:red"}


def summarize(run):
    """Grid position of a run and the [25, 50, 75] percentiles over its synapses per metric.

    The position is (bath Ca in mM, ECS ratio, placement, buffer in mM); placement is
    "uniform" or the width of the Gaussians, and None for a run without buffer.
    """
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ecm = cfg["ecm"]
    c0 = u.Quantity(cfg["diffusion"]["ca_ecs"]).to_value("mM")
    if ecm["enabled"]:
        width = ecm.get("local_width")
        placement = f"{u.Quantity(width).to_value('um'):g} um" if width else "uniform"
        dose = u.Quantity(ecm["ecm_total"]).to_value("mM")
    else:
        placement, dose = None, None
    _, rows = process_seed(str(run))
    values = {"depth": [c0 - r["depletion"] for r in rows],
              "recovery": [r["tau_replenishment"] for r in rows]}
    return ((c0, cfg["geometry"]["ecs_ratio"], placement, dose),
            {name: np.nanpercentile(v, [25, 50, 75]) for name, v in values.items()})


def main():
    sweep = Path(sys.argv[1])
    run_dirs = [run for root in sys.argv[1:] for run in find_run_dirs(root)]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(summarize, run_dirs))
    runs = dict(results)
    assert len(runs) == len(results), "two runs share a (bath Ca, ECS ratio, placement, dose)"

    baths = sorted({k[0] for k in runs}, reverse=True)
    ratios = sorted({k[1] for k in runs})
    placements = [p for p in COLORS if any(k[2] == p for k in runs)]
    (sweep / "plots").mkdir(exist_ok=True)
    for metric, label in METRICS.items():
        fig, axes = plt.subplots(len(baths), len(ratios), sharex=True, sharey="row", squeeze=False,
                                 figsize=(3.6 * len(ratios), 2.8 * len(baths)))
        for i, bath in enumerate(baths):
            for j, ratio in enumerate(ratios):
                ax = axes[i, j]
                if (bath, ratio, None, None) in runs:
                    low, median, high = runs[bath, ratio, None, None][metric]
                    ax.axhspan(low, high, color="0.85")
                    ax.axhline(median, color="0.4", ls="--", label="no buffer")
                for placement in placements:
                    doses = sorted(k[3] for k in runs if k[:3] == (bath, ratio, placement))
                    low, median, high = np.array([runs[bath, ratio, placement, d][metric] for d in doses]).T
                    ax.fill_between(doses, low, high, color=COLORS[placement], alpha=0.2, lw=0)
                    ax.plot(doses, median, "o-", color=COLORS[placement], ms=4, label=placement)
                ax.set_xscale("log")
                ax.set_xticks(doses, [f"{d:g}" for d in doses], minor=False)
                ax.minorticks_off()
                ax.grid(alpha=0.3)
                if i == 0:
                    ax.set_title(f"ECS ratio {ratio:g}")
                if j == 0:
                    ax.set_ylabel(f"bath {bath:g} mM")
        for ax in axes[-1]:
            ax.set_xlabel("ECM buffer (mM)")
        axes[0, -1].legend(title="buffer placement", fontsize=8, title_fontsize=8)
        fig.suptitle(label)
        fig.tight_layout()
        out = sweep / "plots" / f"buffer_ca_{metric}.png"
        fig.savefig(out, dpi=150)
        print(out)


if __name__ == "__main__":
    main()
