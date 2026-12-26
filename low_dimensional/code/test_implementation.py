"""Fast implementation checks (not a replacement for the population proofs)."""
import sys
from pathlib import Path
import numpy as np
try:
    from .goce_estimator import d_bern, EmpiricalGOCE,gaussian_bound
except ImportError:  # Direct script invocation.
    from goce_estimator import d_bern, EmpiricalGOCE,gaussian_bound
try:
    from .audit_models import simulate
except ImportError:  # Direct script invocation.
    from audit_models import simulate
try:
    from ..legacy_parity import dyad_sim, topo_sim, spekf_sim
except ImportError:  # Direct script invocation.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'legacy_parity'))
    import dyad_sim, topo_sim, spekf_sim

def main():
    assert np.isclose(d_bern(0,.2),-np.log(.8))
    assert np.isclose(d_bern(1,.2),-np.log(.2))
    assert d_bern(.2,.2)==0
    for name,original in [('dyad',dyad_sim),('topographic',topo_sim),('spekf',spekf_sim)]:
        a=simulate(name,1000,37,burn=.2)
        b=original.simulate(N=1000,seed=37,burn=.2)
        k='UT' if name=='topographic' else 'uT'
        assert np.allclose(a['terminal'][0],b[k],rtol=2e-13,atol=2e-13),(name,np.max(abs(a['terminal'][0]-b[k])))
        S=np.hstack((b['S1'],b['S2'])) if name=='topographic' else b['S']
        assert np.array_equal(a['S'],S),name
        assert np.sum(a['hits'])==0
    rng=np.random.default_rng(42);S=rng.normal(size=(50000,2));G=S[:,0]>.7
    pb=EmpiricalGOCE(S,G,np.ones(2),1.0);r=pb.solve(pb.p/2)
    assert r['empirical_feasible'] and abs(r['residual'])<1e-8
    assert abs(r['rho']/gaussian_bound(pb.p,pb.p/2)-1)<.1
    print('PASS: Bernoulli endpoints, equations/noise ordering versus all three supplied simulators, synthetic solve.')
if __name__=='__main__':main()
