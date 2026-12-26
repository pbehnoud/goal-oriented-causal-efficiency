import numpy as np

# ---------------------------------------------------------------
# Topographic mean flow interaction (Chen & Majda 2018, CGNS gallery, §4.1.8)
# Single zonal topographic mode, psi_hat = v1 + i v2:
#
#   dv1 = [-d_v v1 - (beta - U) v2        ] dt + sig_v dW1
#   dv2 = [-d_v v2 + (beta - U) v1 - h U  ] dt + sig_v dW2
#   dU  = [-d_U U  + h v2 + F             ] dt + sig_U dWU
#
# Energy-conserving pairs: (h v2, -h U) topographic stress; (beta-U) rotation.
# CGNS structure: given U, the (v1,v2) block is linear; given (v1,v2), U is linear.
# NOTE: structural form. Verify coefficients against Eq. (62)-(63) of the paper.
# ---------------------------------------------------------------

PARAMS = dict(d_v=0.5, d_U=0.5, beta=1.0, h=1.0, F=0.5, sig_v=0.5, sig_U=0.3)


def simulate(N, T=4.0, dt=0.005, M=20, burn=40.0, seed=0, h=None, params=None,
             theta_block=None):
    """
    Returns per path:
      UT       : U(T)
      Umax     : max_{s in [0,T]} U(s)
      frac     : fraction of [0,T] with U(s) > theta_block (if given)
      S1, S2   : (N, M) Brownian increments of W1, W2 over M sub-intervals of [0,T]
      dk       : (M,) sub-interval lengths
    """
    p = dict(PARAMS if params is None else params)
    if h is not None:
        p['h'] = h
    d_v, d_U, beta, hh, F, sig_v, sig_U = (p['d_v'], p['d_U'], p['beta'], p['h'],
                                            p['F'], p['sig_v'], p['sig_U'])
    rng = np.random.default_rng(seed)
    sdt = np.sqrt(dt)

    v1 = np.zeros(N); v2 = np.zeros(N); U = np.full(N, F / d_U)

    # --- burn-in (long: U is only neutrally stable under the nonlinear terms) ---
    for _ in range(int(burn / dt)):
        dW1 = rng.normal(0, sdt, N); dW2 = rng.normal(0, sdt, N)
        dWU = rng.normal(0, sdt, N)
        rot = beta - U
        v1n = v1 + (-d_v * v1 - rot * v2) * dt + sig_v * dW1
        v2n = v2 + (-d_v * v2 + rot * v1 - hh * U) * dt + sig_v * dW2
        Un = U + (-d_U * U + hh * v2 + F) * dt + sig_U * dWU
        v1, v2, U = v1n, v2n, Un
        np.clip(v1, -50, 50, out=v1); np.clip(v2, -50, 50, out=v2)
        np.clip(U, -50, 50, out=U)

    n_steps = int(T / dt)
    spb = n_steps // M
    assert spb * M == n_steps
    S1 = np.zeros((N, M)); S2 = np.zeros((N, M))
    Umax = U.copy()
    cnt = np.zeros(N)

    for i in range(n_steps):
        k = i // spb
        dW1 = rng.normal(0, sdt, N); dW2 = rng.normal(0, sdt, N)
        dWU = rng.normal(0, sdt, N)
        S1[:, k] += dW1; S2[:, k] += dW2
        rot = beta - U
        v1n = v1 + (-d_v * v1 - rot * v2) * dt + sig_v * dW1
        v2n = v2 + (-d_v * v2 + rot * v1 - hh * U) * dt + sig_v * dW2
        Un = U + (-d_U * U + hh * v2 + F) * dt + sig_U * dWU
        v1, v2, U = v1n, v2n, Un
        np.clip(v1, -50, 50, out=v1); np.clip(v2, -50, 50, out=v2)
        np.clip(U, -50, 50, out=U)
        Umax = np.maximum(Umax, U)
        if theta_block is not None:
            cnt += (U > theta_block)

    return dict(UT=U, v1=v1, v2=v2, Umax=Umax, frac=cnt / n_steps,
                S1=S1, S2=S2, dk=np.full(M, T / M), sig_v=sig_v, T=T, M=M)


if __name__ == "__main__":
    from scipy import stats
    out = simulate(N=30000, seed=3)
    U = out['UT']
    print("=== Topographic model regime check (N=30000) ===")
    print(f"mean U(T)  = {U.mean():.4f}   std = {U.std():.4f}")
    print(f"skewness   = {stats.skew(U):.4f}")
    print(f"kurtosis   = {stats.kurtosis(U, fisher=False):.4f}  (3 = Gaussian)")
    ks = stats.kstest((U - U.mean()) / U.std(), 'norm')
    print(f"KS vs normal: stat = {ks.statistic:.5f}")
    print(f"v1: mean={out['v1'].mean():.4f} std={out['v1'].std():.4f} "
          f"kurt={stats.kurtosis(out['v1'], fisher=False):.3f}")
    print(f"v2: mean={out['v2'].mean():.4f} std={out['v2'].std():.4f} "
          f"kurt={stats.kurtosis(out['v2'], fisher=False):.3f}")
    for q in [0.5, 0.9, 0.99, 0.999]:
        print(f"  quantile {q:<6} = {np.quantile(U, q):.4f}")
    print(f"any NaN: {np.isnan(U).any()}")
