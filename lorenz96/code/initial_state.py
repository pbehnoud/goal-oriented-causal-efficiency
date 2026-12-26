"""A prespecified deterministic reference state for a conditional forecast study."""
import numpy as np

def reference_state(dim:int):
    if dim%40:raise ValueError('Reference initialization requires a multiple of 40')
    rng=np.random.default_rng(9102026)
    x=8.+.1*rng.standard_normal(40)
    def f(v):return (np.roll(v,-1)-np.roll(v,2))*np.roll(v,1)-v+8.
    dt=.0025
    for _ in range(4000):
        k1=f(x);k2=f(x+dt*k1/2);k3=f(x+dt*k2/2);k4=f(x+dt*k3)
        x=x+dt*(k1+2*k2+2*k3+k4)/6
    return np.tile(x,dim//40)
