"""Historical raw-coefficient four-start solver, retained for method comparison.

The active experiments use code/goce_estimator.py. Only the inaccurate legacy
claim about empirical ratios being rigorous bounds has been corrected below.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

# ---------------------------------------------------------------
# GOCE estimator.
#   numerator   I(Delta)   = d(p+Delta || p)          (Bernoulli, exact)
#   denominator I_U(Delta) = min J(alpha) s.t. E_Q[G] = p + Delta
# The constraint is evaluated by Girsanov reweighting of the FREE ensemble:
#   E_Q[G] = E_P[G * Z],   log Z = (alpha . S)/sig_v - J(alpha)
# so no re-simulation is needed for any candidate control.
# At the population level, a restricted control class cannot lower optimal cost.
# Replacing the population response constraint by a sample constraint removes that ordering:
# reported ratios are empirical estimates, not rigorous population lower bounds.
# A population lower bound requires an exactly feasible control or independent certification.
# ---------------------------------------------------------------


def d_bern(q, p):
    """Binary relative entropy d(q||p) = exact Cramer rate for a Bernoulli goal."""
    if not (0 < q < 1) or not (0 < p < 1):
        return np.inf
    return q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))


class GoceProblem:
    def __init__(self, S, G, dk, sig_v, n_active=None):
        self.S = S                      # (N, M) Brownian projections
        self.G = G.astype(float)        # (N,) goal indicator
        self.dk = dk                    # (M,) interval lengths
        self.sig_v = sig_v
        self.N, self.M = S.shape
        self.n_active = self.M if n_active is None else n_active
        self.p = self.G.mean()
        self.mask = np.zeros(self.M, bool)
        self.mask[:self.n_active] = True
        self.idx = np.where(self.G > 0)[0]     # only G=1 paths matter for E[G Z]

    def _full(self, a_act):
        a = np.zeros(self.M)
        a[self.mask] = a_act
        return a

    def J(self, a_act):
        a = self._full(a_act)
        return 0.5 * np.sum(a**2 * self.dk) / self.sig_v**2

    def logZ(self, a_act, subset=None):
        a = self._full(a_act)
        S = self.S if subset is None else self.S[subset]
        return (S @ a) / self.sig_v - self.J(a_act)

    def EQ_G(self, a_act):
        """E_Q[G] = (1/N) sum_{i: G_i=1} Z_i, via log-sum-exp."""
        lz = self.logZ(a_act, subset=self.idx)
        if lz.size == 0:
            return 0.0
        return np.exp(logsumexp(lz) - np.log(self.N))

    def diagnostics(self, a_act):
        lz = self.logZ(a_act)
        m = lz.max()
        w = np.exp(lz - m)
        ess = w.sum()**2 / np.sum(w**2)
        mean_Z = np.exp(logsumexp(lz) - np.log(self.N))
        # KL identity check: E_P[Z log Z] should equal J(alpha)
        wn = np.exp(lz - logsumexp(lz)) * self.N
        kl_emp = np.mean(wn * lz)
        return dict(ESS=ess, ESS_frac=ess / self.N, mean_Z=mean_Z,
                    KL_empirical=kl_emp, J_exact=self.J(a_act))

    def solve(self, Delta, verbose=False):
        """Minimize J subject to E_Q[G] = p + Delta."""
        target = self.p + Delta
        if not (0 < target < 1):
            return dict(feasible=False, reason="target outside (0,1)")

        n = self.n_active

        def obj(a):
            return self.J(a)

        def obj_grad(a):
            af = self._full(a)
            return (af * self.dk / self.sig_v**2)[self.mask]

        def con(a):
            return self.EQ_G(a) - target

        def con_grad(a):
            lz = self.logZ(a, subset=self.idx)
            Z = np.exp(lz)
            af = self._full(a)
            base = self.S[self.idx] / self.sig_v - (af * self.dk / self.sig_v**2)[None, :]
            g = (Z[:, None] * base).sum(axis=0) / self.N
            return g[self.mask]

        best = None
        for scale in [0.0, 0.3, 1.0, -0.5]:
            a0 = np.full(n, scale * np.sign(Delta) if Delta != 0 else 0.0)
            r = minimize(obj, a0, jac=obj_grad, method='SLSQP',
                         constraints=[{'type': 'eq', 'fun': con, 'jac': con_grad}],
                         options={'maxiter': 400, 'ftol': 1e-12})
            if r.success and abs(con(r.x)) < 1e-6 * max(target, 1e-3):
                if best is None or r.fun < best.fun:
                    best = r
        if best is None:
            return dict(feasible=False, reason="no feasible solution found")

        I_U = best.fun
        I = d_bern(target, self.p)
        diag = self.diagnostics(best.x)
        return dict(feasible=True, I=I, I_U=I_U, rho=I / I_U,
                    alpha=best.x, target=target, p=self.p,
                    residual=con(best.x), **diag)
