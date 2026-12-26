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
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "font.family": "serif",
})

T_LONG = 30.0
BURN = 20.0


def long_path_dyad(seed=11):
    """Returns (t, u, v): u is the outcome (x), v is the controlled component (y)."""
    P = DYAD_P
    dt = 0.005
    rng = np.random.default_rng(seed)
    sdt = np.sqrt(dt)
    u, v = P['F'] / P['gam_u'], 0.0
    for _ in range(int(BURN / dt)):
        dWu, dWv = rng.normal(0, sdt), rng.normal(0, sdt)
        un = u + (-P['gam_u'] * u + P['A'] * u * v + P['F']) * dt + P['sig_u'] * dWu
        vn = v + (-P['gam_v'] * v - P['A'] * u * u) * dt + P['sig_v'] * dWv
        u, v = np.clip(un, -50, 50), np.clip(vn, -50, 50)
    n = int(T_LONG / dt)
    ts, us, vs = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        dWu, dWv = rng.normal(0, sdt), rng.normal(0, sdt)
        un = u + (-P['gam_u'] * u + P['A'] * u * v + P['F']) * dt + P['sig_u'] * dWu
        vn = v + (-P['gam_v'] * v - P['A'] * u * u) * dt + P['sig_v'] * dWv
        u, v = np.clip(un, -50, 50), np.clip(vn, -50, 50)
        ts[i], us[i], vs[i] = i * dt, u, v
    return ts, us, vs


def long_path_spekf(seed=11):
    """Returns (t, u, gamma): u is the outcome (x), gamma is the controlled component (y)."""
    P = SPEKF_P
    dt = 0.0025
    rng = np.random.default_rng(seed)
    sdt = np.sqrt(dt)
    g, u = 0.0, P['f'] / P['g_hat']
    for _ in range(int(BURN / dt)):
        dWg, dWu = rng.normal(0, sdt), rng.normal(0, sdt)
        gn = g + (-P['d_g'] * g) * dt + P['sig_g'] * dWg
        un = u + (-(P['g_hat'] + P['c'] * g) * u + P['f']) * dt + P['sig_u'] * dWu
        g, u = np.clip(gn, -20, 20), np.clip(un, -60, 60)
    n = int(T_LONG / dt)
    ts, us, gs = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        dWg, dWu = rng.normal(0, sdt), rng.normal(0, sdt)
        gn = g + (-P['d_g'] * g) * dt + P['sig_g'] * dWg
        un = u + (-(P['g_hat'] + P['c'] * g) * u + P['f']) * dt + P['sig_u'] * dWu
        g, u = np.clip(gn, -20, 20), np.clip(un, -60, 60)
        ts[i], us[i], gs[i] = i * dt, u, g
    return ts, us, gs


def long_path_topo(seed=11):
    """Returns (t, U, v1, v2): U is the outcome (x); v1, v2 are the two controlled components."""
    P = TOPO_P
    dt = 0.005
    rng = np.random.default_rng(seed)
    sdt = np.sqrt(dt)
    v1, v2, U = 0.0, 0.0, P['F'] / P['d_U']
    for _ in range(int(BURN / dt)):
        dW1, dW2, dWU = rng.normal(0, sdt), rng.normal(0, sdt), rng.normal(0, sdt)
        rot = P['beta'] - U
        v1n = v1 + (-P['d_v'] * v1 - rot * v2) * dt + P['sig_v'] * dW1
        v2n = v2 + (-P['d_v'] * v2 + rot * v1 - P['h'] * U) * dt + P['sig_v'] * dW2
        Un = U + (-P['d_U'] * U + P['h'] * v2 + P['F']) * dt + P['sig_U'] * dWU
        v1, v2, U = np.clip(v1n, -50, 50), np.clip(v2n, -50, 50), np.clip(Un, -50, 50)
    n = int(T_LONG / dt)
    ts, Us, v1s, v2s = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        dW1, dW2, dWU = rng.normal(0, sdt), rng.normal(0, sdt), rng.normal(0, sdt)
        rot = P['beta'] - U
        v1n = v1 + (-P['d_v'] * v1 - rot * v2) * dt + P['sig_v'] * dW1
        v2n = v2 + (-P['d_v'] * v2 + rot * v1 - P['h'] * U) * dt + P['sig_v'] * dW2
        Un = U + (-P['d_U'] * U + P['h'] * v2 + P['F']) * dt + P['sig_U'] * dWU
        v1, v2, U = np.clip(v1n, -50, 50), np.clip(v2n, -50, 50), np.clip(Un, -50, 50)
        ts[i], Us[i], v1s[i], v2s[i] = i * dt, U, v1, v2
    return ts, Us, v1s, v2s



def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print("Simulating long paired (x,y) trajectories...")
    t_topo, x_topo, v1_topo, v2_topo = long_path_topo()
    t_dyad, x_dyad, y_dyad = long_path_dyad()
    t_spekf, x_spekf, y_spekf = long_path_spekf()

    theta_topo = np.quantile(x_topo, 0.90)
    theta_dyad = np.quantile(x_dyad, 0.90)
    theta_spekf = np.quantile(x_spekf, 0.90)

    fig, axes = plt.subplots(3, 2, figsize=(9.4, 6.4), sharex=True)

    rows = [
        ("dyad", t_dyad, x_dyad, y_dyad, r"$u(t)$", r"$v(t)$", theta_dyad,
         "#b23a2f", "#7a1f17", "controlled component $v$"),
        ("topographic", t_topo, x_topo, v2_topo, r"$U(t)$", r"$v_2(t)$", theta_topo,
         "#1f4e8c", "#12305a", "dominant channel $v_2$"),
        ("SPEKF-type", t_spekf, x_spekf, y_spekf, r"$u(t)$", r"$\gamma(t)$", theta_spekf,
         "#2f7a3d", "#1c4a25", "damping fluctuation $\\gamma$"),
    ]

    for i, (name, t, x, y, xlab, ylab, theta, cx, cy, ylabel_desc) in enumerate(rows):
        axx, axy = axes[i, 0], axes[i, 1]

        axx.plot(t, x, color=cx, linewidth=0.55)
        axx.axhline(theta, color="gray", linestyle="--", linewidth=0.9, zorder=3)
        exceed = x > theta
        axx.fill_between(t, x, theta, where=exceed, color=cx, alpha=0.35, linewidth=0, zorder=2)
        axx.set_ylabel(xlab)
        axx.text(0.01, 0.90, f"{name}: outcome", transform=axx.transAxes, fontsize=8.7,
                  fontweight="bold", va="top", ha="left",
                  bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.7", lw=0.6))
        axx.spines[['top', 'right']].set_visible(False)
        axx.margins(x=0.005)

        axy.plot(t, y, color=cy, linewidth=0.55)
        # shade the SAME exceedance intervals (from x) onto the y-panel, so the reader
        # can see how the controlled component varies during the same outcome exceedances
        axy.fill_between(t, y, y.min(), where=exceed, color=cx, alpha=0.20, linewidth=0, zorder=1)
        axy.set_ylabel(ylab)
        axy.text(0.01, 0.90, ylabel_desc, transform=axy.transAxes, fontsize=8.7,
                  fontweight="bold", va="top", ha="left",
                  bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.7", lw=0.6))
        axy.spines[['top', 'right']].set_visible(False)
        axy.margins(x=0.005)

    axes[0, 0].set_title("outcome variable $x$", fontsize=10)
    axes[0, 1].set_title("controlled block $y$", fontsize=10)
    axes[-1, 0].set_xlabel(r"time $t$")
    axes[-1, 1].set_xlabel(r"time $t$")

    fig.suptitle("Sample trajectories: outcome and controlled component, with the outcome's "
                  "exceedance intervals (shaded) carried onto the controlled-component panel",
                  fontsize=10.3, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path("figures_added/fig_trajectories.pdf"), bbox_inches="tight")
    fig.savefig(output_path("figures_added/fig_trajectories.png"), dpi=200, bbox_inches="tight")
    print("Saved fig_trajectories.pdf/.png")

    # Descriptive conditional means only; these are not estimates of an intervention effect.
    for name, x, y, theta in [("dyad", x_dyad, y_dyad, theta_dyad),
                                ("topographic (v2)", x_topo, v2_topo, theta_topo),
                                ("SPEKF (gamma)", x_spekf, y_spekf, theta_spekf)]:
        exceed = x > theta
        print(f"{name}: mean(y | x exceeds) = {y[exceed].mean():.4f}, "
              f"mean(y | x normal) = {y[~exceed].mean():.4f}")


if __name__=="__main__":
    main()
