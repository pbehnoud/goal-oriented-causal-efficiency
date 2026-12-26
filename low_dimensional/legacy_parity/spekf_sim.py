import numpy as np

# ---------------------------------------------------------------
# SPEKF-type conceptual turbulent model (stochastic multiplicative damping).
#   dg = -d_g g dt + sig_g dW_g                      (OU damping fluctuation, mean 0)
#   du = [-(g_hat + c*g) u + f] dt + sig_u dW_u      (outcome variable)
#
# Non-Gaussian mechanism: when g dips so that (g_hat + c g) < 0 the mode grows
# transiently -> one-sided fat tail.  This is a DIFFERENT route to non-Gaussianity
# than the dyad's energy-conserving quadratic coupling.
# Intervention target: g (the damping fluctuation).  Outcome: extremes of u.
# Setting c = 0 decouples u from g -> structural-zero null.
# ---------------------------------------------------------------

PARAMS = dict(g_hat=2.0, d_g=0.6, sig_g=0.8, c=1.0, f=0.6, sig_u=0.4)


def simulate(N, T=4.0, dt=0.0025, M=20, burn=25.0, seed=0, c=None, params=None):
    p = dict(PARAMS if params is None else params)
    if c is not None:
        p['c'] = c
    g_hat, d_g, sig_g, cc, f, sig_u = (p['g_hat'], p['d_g'], p['sig_g'],
                                        p['c'], p['f'], p['sig_u'])
    rng = np.random.default_rng(seed)
    sdt = np.sqrt(dt)
    g = np.zeros(N)
    u = np.full(N, f / g_hat)

    for _ in range(int(burn / dt)):
        dWg = rng.normal(0, sdt, N); dWu = rng.normal(0, sdt, N)
        gn = g + (-d_g * g) * dt + sig_g * dWg
        un = u + (-(g_hat + cc * g) * u + f) * dt + sig_u * dWu
        g, u = gn, un
        np.clip(u, -60, 60, out=u); np.clip(g, -20, 20, out=g)

    n_steps = int(T / dt); spb = n_steps // M
    assert spb * M == n_steps
    S = np.zeros((N, M))
    umax = u.copy()
    for i in range(n_steps):
        k = i // spb
        dWg = rng.normal(0, sdt, N); dWu = rng.normal(0, sdt, N)
        S[:, k] += dWg
        gn = g + (-d_g * g) * dt + sig_g * dWg
        un = u + (-(g_hat + cc * g) * u + f) * dt + sig_u * dWu
        g, u = gn, un
        np.clip(u, -60, 60, out=u); np.clip(g, -20, 20, out=g)
        umax = np.maximum(umax, u)

    return dict(uT=u, gT=g, umax=umax, S=S, dk=np.full(M, T / M),
                sig_v=sig_g, T=T, M=M)


if __name__ == "__main__":
    from scipy import stats
    out = simulate(N=30000, seed=3)
    u = out['uT']
    print("=== SPEKF-type model regime check (N=30000) ===")
    print(f"mean u(T) = {u.mean():.4f}  std = {u.std():.4f}")
    print(f"skewness  = {stats.skew(u):.4f}")
    print(f"kurtosis  = {stats.kurtosis(u, fisher=False):.4f}   (3 = Gaussian)")
    print(f"KS vs normal = {stats.kstest((u-u.mean())/u.std(),'norm').statistic:.5f}")
    for q in [0.5, 0.9, 0.99, 0.999]:
        print(f"  quantile {q:<6} = {np.quantile(u, q):.4f}")
    print(f"max = {u.max():.4f},  any NaN: {np.isnan(u).any()}")
    print(f"P(effective damping < 0) = {np.mean(PARAMS['g_hat'] + out['gT'] < 0):.4f}")
