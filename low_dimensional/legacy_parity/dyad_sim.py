import numpy as np

# ---------------------------------------------------------------
# Dyad model (energy-conserving nonlinearity):
#   du = (-gam_u u + A u v + F) dt + sig_u dW_u      <- x-variable (extremes of interest)
#   dv = (-gam_v v - A u^2   ) dt + sig_v dW_v      <- y-variable (intervention target)
#
# Nonlinear terms conserve energy: u*(Auv) + v*(-Au^2) = 0.
# Effective damping on u is (gam_u - A v): bursts when v rises above gam_u/A.
# ---------------------------------------------------------------

PARAMS = dict(gam_u=1.2, gam_v=0.5, A=1.0, F=0.5, sig_u=0.5, sig_v=1.0)


def simulate(N, T=4.0, dt=0.005, M=20, burn=15.0, seed=0, A=None, params=None,
             store_traj=False):
    """
    Returns per-path:
      uT     : u(T)
      umax   : max_{s in [0,T]} u(s)
      S      : (N, M) Brownian increments of W_v over the M equal sub-intervals of [0,T]
      dk     : (M,) sub-interval lengths
    S is all that is needed to reweight by Girsanov for any piecewise-constant control.
    """
    p = dict(PARAMS if params is None else params)
    if A is not None:
        p['A'] = A
    gam_u, gam_v, Ac, F, sig_u, sig_v = (p['gam_u'], p['gam_v'], p['A'],
                                          p['F'], p['sig_u'], p['sig_v'])
    rng = np.random.default_rng(seed)
    sdt = np.sqrt(dt)

    # --- burn-in to statistical equilibrium ---
    u = np.full(N, F / gam_u)
    v = np.zeros(N)
    n_burn = int(burn / dt)
    for _ in range(n_burn):
        dWu = rng.normal(0.0, sdt, N)
        dWv = rng.normal(0.0, sdt, N)
        un = u + (-gam_u * u + Ac * u * v + F) * dt + sig_u * dWu
        vn = v + (-gam_v * v - Ac * u * u) * dt + sig_v * dWv
        u, v = un, vn
        np.clip(u, -50, 50, out=u)
        np.clip(v, -50, 50, out=v)

    # --- window [0, T], accumulating W_v increments per sub-interval ---
    n_steps = int(T / dt)
    steps_per_bin = n_steps // M
    assert steps_per_bin * M == n_steps, "T/dt must be divisible by M"
    S = np.zeros((N, M))
    umax = u.copy()
    traj = [] if store_traj else None

    for i in range(n_steps):
        k = i // steps_per_bin
        dWu = rng.normal(0.0, sdt, N)
        dWv = rng.normal(0.0, sdt, N)
        S[:, k] += dWv
        un = u + (-gam_u * u + Ac * u * v + F) * dt + sig_u * dWu
        vn = v + (-gam_v * v - Ac * u * u) * dt + sig_v * dWv
        u, v = un, vn
        np.clip(u, -50, 50, out=u)
        np.clip(v, -50, 50, out=v)
        umax = np.maximum(umax, u)
        if store_traj and i % 10 == 0:
            traj.append((u[:200].copy(), v[:200].copy()))

    dk = np.full(M, T / M)
    return dict(uT=u, vT=v, umax=umax, S=S, dk=dk, T=T, M=M, sig_v=sig_v)


if __name__ == "__main__":
    out = simulate(N=20000, seed=1)
    u = out['uT']
    print("=== Dyad regime check (N=20000) ===")
    print(f"mean(u(T))     = {u.mean():.4f}")
    print(f"std (u(T))     = {u.std():.4f}")
    print(f"skewness       = {((u-u.mean())**3).mean()/u.std()**3:.4f}")
    print(f"kurtosis       = {((u-u.mean())**4).mean()/u.std()**4:.4f}  (3 = Gaussian)")
    print(f"max(u(T))      = {u.max():.4f}")
    for q in [0.5, 0.9, 0.99, 0.999]:
        print(f"  quantile {q:<6} = {np.quantile(u, q):.4f}")
    print(f"mean(v(T))     = {out['vT'].mean():.4f},  std = {out['vT'].std():.4f}")
    print(f"max over path: mean = {out['umax'].mean():.4f}, q99 = {np.quantile(out['umax'],0.99):.4f}")
    print(f"any NaN: {np.isnan(u).any()}")
