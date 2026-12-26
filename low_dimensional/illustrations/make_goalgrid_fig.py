"""Optional regeneration of a bounded-state illustrative trajectory figure.

These plotting simulations intentionally retain the archived state bounds and
selected-path design. They supply no reported GOCE estimate or certificate.
Use code/reproduce_assets.py to copy the exact published PDF without simulation.
Only paths, labels, window shading, and font embedding were modernized here.
"""
from pathlib import Path
import sys
try:
    from ..legacy_parity.dyad_sim import PARAMS as DYAD_P
    from ..legacy_parity.spekf_sim import PARAMS as SPEKF_P
    from ..legacy_parity.topo_sim import PARAMS as TOPO_P
    from ..code.paths import output_path, configure_matplotlib_cache
except ImportError:  # Direct script invocation.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from legacy_parity.dyad_sim import PARAMS as DYAD_P
    from legacy_parity.spekf_sim import PARAMS as SPEKF_P
    from legacy_parity.topo_sim import PARAMS as TOPO_P
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
    from paths import output_path, configure_matplotlib_cache
configure_matplotlib_cache()
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 10,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "font.family": "serif",
})

T = 4.0
H_ILLUS = 4.0   # illustrative intervention window [0, H_ILLUS] within [0, T]

SYS_COLOR = {"dyad": "#b23a2f", "topographic": "#1f4e8c", "SPEKF-type": "#2f7a3d"}
HIT_COLOR = "#d9534f"
MISS_COLOR = "#7a7a7a"
WINDOW_COLOR = "#c9d6e8"


# ---- single-path simulators, full resolution over [0,T] ----
def path_dyad(T, seed, dt=0.005, burn=15.0):
    P = DYAD_P
    rng = np.random.default_rng(seed)
    sdt = np.sqrt(dt)
    u, v = P['F'] / P['gam_u'], 0.0
    for _ in range(int(burn / dt)):
        dWu, dWv = rng.normal(0, sdt), rng.normal(0, sdt)
        un = u + (-P['gam_u'] * u + P['A'] * u * v + P['F']) * dt + P['sig_u'] * dWu
        vn = v + (-P['gam_v'] * v - P['A'] * u * u) * dt + P['sig_v'] * dWv
        u, v = np.clip(un, -50, 50), np.clip(vn, -50, 50)
    n = int(T / dt)
    ts, xs = np.zeros(n + 1), np.zeros(n + 1)
    ts[0], xs[0] = 0.0, u
    for i in range(1, n + 1):
        dWu, dWv = rng.normal(0, sdt), rng.normal(0, sdt)
        un = u + (-P['gam_u'] * u + P['A'] * u * v + P['F']) * dt + P['sig_u'] * dWu
        vn = v + (-P['gam_v'] * v - P['A'] * u * u) * dt + P['sig_v'] * dWv
        u, v = np.clip(un, -50, 50), np.clip(vn, -50, 50)
        ts[i], xs[i] = i * dt, u
    return ts, xs


def path_spekf(T, seed, dt=0.0025, burn=15.0):
    P = SPEKF_P
    rng = np.random.default_rng(seed)
    sdt = np.sqrt(dt)
    g, u = 0.0, P['f'] / P['g_hat']
    for _ in range(int(burn / dt)):
        dWg, dWu = rng.normal(0, sdt), rng.normal(0, sdt)
        gn = g + (-P['d_g'] * g) * dt + P['sig_g'] * dWg
        un = u + (-(P['g_hat'] + P['c'] * g) * u + P['f']) * dt + P['sig_u'] * dWu
        g, u = np.clip(gn, -20, 20), np.clip(un, -60, 60)
    n = int(T / dt)
    ts, xs = np.zeros(n + 1), np.zeros(n + 1)
    ts[0], xs[0] = 0.0, u
    for i in range(1, n + 1):
        dWg, dWu = rng.normal(0, sdt), rng.normal(0, sdt)
        gn = g + (-P['d_g'] * g) * dt + P['sig_g'] * dWg
        un = u + (-(P['g_hat'] + P['c'] * g) * u + P['f']) * dt + P['sig_u'] * dWu
        g, u = np.clip(gn, -20, 20), np.clip(un, -60, 60)
        ts[i], xs[i] = i * dt, u
    return ts, xs


def path_topo(T, seed, dt=0.005, burn=25.0):
    P = TOPO_P
    rng = np.random.default_rng(seed)
    sdt = np.sqrt(dt)
    v1, v2, U = 0.0, 0.0, P['F'] / P['d_U']
    for _ in range(int(burn / dt)):
        dW1, dW2, dWU = rng.normal(0, sdt), rng.normal(0, sdt), rng.normal(0, sdt)
        rot = P['beta'] - U
        v1n = v1 + (-P['d_v'] * v1 - rot * v2) * dt + P['sig_v'] * dW1
        v2n = v2 + (-P['d_v'] * v2 + rot * v1 - P['h'] * U) * dt + P['sig_v'] * dW2
        Un = U + (-P['d_U'] * U + P['h'] * v2 + P['F']) * dt + P['sig_U'] * dWU
        v1, v2, U = np.clip(v1n, -50, 50), np.clip(v2n, -50, 50), np.clip(Un, -50, 50)
    n = int(T / dt)
    ts, xs = np.zeros(n + 1), np.zeros(n + 1)
    ts[0], xs[0] = 0.0, U
    for i in range(1, n + 1):
        dW1, dW2, dWU = rng.normal(0, sdt), rng.normal(0, sdt), rng.normal(0, sdt)
        rot = P['beta'] - U
        v1n = v1 + (-P['d_v'] * v1 - rot * v2) * dt + P['sig_v'] * dW1
        v2n = v2 + (-P['d_v'] * v2 + rot * v1 - P['h'] * U) * dt + P['sig_v'] * dW2
        Un = U + (-P['d_U'] * U + P['h'] * v2 + P['F']) * dt + P['sig_U'] * dWU
        v1, v2, U = np.clip(v1n, -50, 50), np.clip(v2n, -50, 50), np.clip(Un, -50, 50)
        ts[i], xs[i] = i * dt, U
    return ts, xs


SIMS = {"dyad": path_dyad, "topographic": path_topo, "SPEKF-type": path_spekf}

# ---- reference thresholds from a modest ensemble (used only to illustrate the goals, not to estimate efficiency) ----

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print("Computing reference thresholds...")
    ref = {}
    for name, fn in SIMS.items():
        samples = []
        for s in range(300):
            _, x = fn(T, seed=10_000 + s)
            samples.append(x[-1])
        samples = np.array(samples)
        theta90 = np.quantile(samples, 0.90)
        theta_b70 = np.quantile(samples, 0.70)
        ref[name] = dict(theta90=theta90, theta_b70=theta_b70)
        print(f"  {name}: theta90={theta90:.4f}, theta_b70={theta_b70:.4f}")

    # ---- search for an illustrative single path per system: max(x) must clear theta90 ----
    print("\nSearching for illustrative example paths...")
    chosen = {}
    for name, fn in SIMS.items():
        th = ref[name]["theta90"]
        for seed in range(500):
            t, x = fn(T, seed=seed)
            if x.max() > th * 1.02 and x.max() < th * 1.6:  # a clear but not extreme excursion
                chosen[name] = (t, x, seed)
                break
        else:
            t, x = fn(T, seed=0)
            chosen[name] = (t, x, 0)
        tt, xx, sd = chosen[name]
        print(f"  {name}: seed={sd}, x(T)={xx[-1]:.3f}, max={xx.max():.3f}, "
              f"argmax_t={tt[np.argmax(xx)]:.3f}")

    # ---- build the 3x3 grid ----
    goal_cols = ["terminal threshold", "path maximum", "occupation"]
    fig, axes = plt.subplots(3, 3, figsize=(9.0, 6.6), sharex="col")

    for i, name in enumerate(SYS_COLOR):
        t, x, seed = chosen[name]
        th90 = ref[name]["theta90"]
        thb70 = ref[name]["theta_b70"]
        color = SYS_COLOR[name]

        for j, goal in enumerate(goal_cols):
            ax = axes[i, j]
            ax.axvspan(0, H_ILLUS, color=WINDOW_COLOR, zorder=0)
            ax.plot(t, x, color=color, linewidth=1.0, zorder=2)
            ax.margins(x=0.01)

            if goal == "terminal threshold":
                ax.axhline(th90, color="gray", linestyle="--", linewidth=0.9, zorder=1)
                hit = x[-1] > th90
                mcol = HIT_COLOR if hit else MISS_COLOR
                ax.plot([t[-1]], [x[-1]], marker="o", color=mcol, markersize=7,
                         zorder=4, markeredgecolor="black", markeredgewidth=0.5)
                ax.plot([t[-1], t[-1]], [min(x.min(), th90) - 0.05 * abs(x.min()), x[-1]],
                         color=mcol, linewidth=1.0, linestyle=":", alpha=0.6, zorder=1)
                ax.text(0.03, 0.06, f"$G={int(hit)}$: $X(T)$ vs.\\ $\\theta$",
                         transform=ax.transAxes, fontsize=7.6, va="bottom",
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

            elif goal == "path maximum":
                ax.axhline(th90, color="gray", linestyle="--", linewidth=0.9, zorder=1)
                k = np.argmax(x)
                hit = x[k] > th90
                mcol = HIT_COLOR if hit else MISS_COLOR
                ax.plot([t[k]], [x[k]], marker="*", color=mcol, markersize=13,
                         zorder=4, markeredgecolor="black", markeredgewidth=0.5)
                ax.text(0.03, 0.06, f"$G={int(hit)}$: $\\max_s X(s)$ vs.\\ $\\theta$",
                         transform=ax.transAxes, fontsize=7.6, va="bottom",
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

            else:  # occupation
                ax.axhline(thb70, color="gray", linestyle="--", linewidth=0.9, zorder=1)
                above = x > thb70
                ax.fill_between(t, x, thb70, where=above, color=HIT_COLOR, alpha=0.45,
                                 linewidth=0, zorder=1)
                tau = above.mean()
                hit = tau > 0.5
                ax.text(0.03, 0.06, f"$G={int(hit)}$: $\\tau={tau:.2f}$ vs.\\ $f_0=0.5$",
                         transform=ax.transAxes, fontsize=7.6, va="bottom",
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

            ax.spines[['top', 'right']].set_visible(False)
            if i == 0:
                ax.set_title(goal, fontsize=9.5)
            if j == 0:
                ax.set_ylabel(name, fontsize=9.5, fontweight="bold")
            if i == 2:
                ax.set_xlabel(r"$t$")

    fig.text(0.5, 0.995, "Same trajectory, three questions: goal functionals evaluated on "
                           "one realization per system", ha="center", fontsize=10.5)
    fig.text(0.985, 0.5, "", rotation=90)

    # shared legend
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elems = [
        Patch(facecolor=WINDOW_COLOR, label=f"intervention window $[0,{H_ILLUS:.0f}]$"),
        Line2D([0], [0], color="gray", linestyle="--", label=r"threshold ($\theta$ or $\theta_b$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=HIT_COLOR, markeredgecolor="black",
               markersize=7, label=r"goal fires ($G=1$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MISS_COLOR, markeredgecolor="black",
               markersize=7, label=r"goal does not fire ($G=0$)"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.965), fontsize=8.5)

    fig.tight_layout(rect=[0.01, 0, 1, 0.94])
    fig.savefig(output_path("figures_added/fig_goalgrid.pdf"), bbox_inches="tight")
    fig.savefig(output_path("figures_added/fig_goalgrid.png"), dpi=200, bbox_inches="tight")
    print("\nSaved fig_goalgrid.pdf/.png")


if __name__=="__main__":
    main()
