"""Unclipped Euler simulators with explicit configuration and paired refinements.

Equations and coefficients match the supplied dyad_sim.py, topo_sim.py and
spekf_sim.py. Original clipping thresholds are monitored, not imposed.
Every intervention uses a deterministic piecewise-constant drift control.
The refinement keeps the *same numerical burn-in initial law*, the same control,
the same physical goal, and Brownian increments summed from the finer grid.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
try:
    from .paths import configure_numba_cache
except ImportError:  # Direct script invocation.
    from paths import configure_numba_cache
configure_numba_cache()
from numba import njit

@dataclass(frozen=True)
class Model:
    name: str
    dt: float
    burn: float
    sigma: float
    theta_b: float
    dim: int
    channels: int

MODELS={
 'dyad':Model('dyad',.005,15.,1.,.4874,2,1),
 'topographic':Model('topographic',.005,25.,.5,.6032,3,2),
 'spekf':Model('spekf',.0025,15.,.8,.4383,2,1),
}

@njit(cache=True)
def advance_dyad(state,dw,ctrl,dt,theta,collect,mx,cnt,hits):
    C,D,N=state.shape
    for c in range(C):
        for i in range(N):
            u=state[c,0,i];v=state[c,1,i]
            un=u+(-1.2*u+u*v+.5)*dt+.5*dw[0,i]
            vn=v+(-.5*v-u*u+ctrl[c,0])*dt+dw[1,i]
            if abs(un)>50: hits[c,0]+=1
            if abs(vn)>50: hits[c,1]+=1
            state[c,0,i]=un;state[c,1,i]=vn
            if collect:
                if un>mx[c,i]:mx[c,i]=un
                if un>theta:cnt[c,i]+=1

@njit(cache=True)
def advance_topographic(state,dw,ctrl,dt,theta,collect,mx,cnt,hits):
    C,D,N=state.shape
    for c in range(C):
        for i in range(N):
            v1=state[c,0,i];v2=state[c,1,i];U=state[c,2,i]
            rot=1.-U
            a=v1+(-.5*v1-rot*v2+ctrl[c,0])*dt+.5*dw[0,i]
            b=v2+(-.5*v2+rot*v1-U+ctrl[c,1])*dt+.5*dw[1,i]
            d=U+(-.5*U+v2+.5)*dt+.3*dw[2,i]
            if abs(a)>50:hits[c,0]+=1
            if abs(b)>50:hits[c,1]+=1
            if abs(d)>50:hits[c,2]+=1
            state[c,0,i]=a;state[c,1,i]=b;state[c,2,i]=d
            if collect:
                if d>mx[c,i]:mx[c,i]=d
                if d>theta:cnt[c,i]+=1

@njit(cache=True)
def advance_spekf(state,dw,ctrl,dt,theta,collect,mx,cnt,hits):
    C,D,N=state.shape
    for c in range(C):
        for i in range(N):
            g=state[c,0,i];u=state[c,1,i]
            gn=g+(-.6*g+ctrl[c,0])*dt+.8*dw[0,i]
            un=u+(-(2.+g)*u+.6)*dt+.4*dw[1,i]
            if abs(gn)>20:hits[c,0]+=1
            if abs(un)>60:hits[c,1]+=1
            state[c,0,i]=gn;state[c,1,i]=un
            if collect:
                if un>mx[c,i]:mx[c,i]=un
                if un>theta:cnt[c,i]+=1

STEPS={'dyad':advance_dyad,'topographic':advance_topographic,'spekf':advance_spekf}

def simulate(name:str,N:int,seed:int,controls:np.ndarray|None=None,
             refine:bool=False,T:float=4.,M:int=20,burn:float|None=None,
             initial_state:np.ndarray|None=None, return_initial:bool=False,
             dt_override:float|None=None) -> dict:
    model=MODELS[name];dt=model.dt if dt_override is None else float(dt_override)
    burn=model.burn if burn is None else float(burn)
    if initial_state is not None: burn=0.
    if N<2:raise ValueError('N must be at least 2')
    nb=int(round(burn/dt));nt=int(round(T/dt));spb=nt//M
    if not np.isclose(nb*dt,burn) or spb*M!=nt or nt%16:
        raise ValueError('Burn, horizon, basis and 16-observation grid must align')
    if controls is None:controls=np.zeros((1,model.channels*M))
    controls=np.asarray(controls,dtype=float)
    if controls.ndim!=2 or controls.shape[1]!=model.channels*M:raise ValueError('Invalid control shape')
    C=len(controls);ctrl3=controls.reshape(C,model.channels,M)
    step=STEPS[name];idx=0 if name=='dyad' else model.dim-1
    rng=np.random.default_rng(seed);sdt=np.sqrt(dt)
    state=np.zeros((1,model.dim,N))
    state[0,idx]=.5/1.2 if name=='dyad' else (1. if name=='topographic' else .3)
    if initial_state is not None:
        init=np.asarray(initial_state,dtype=float)
        if init.shape!=(model.dim,N): raise ValueError('Bad initial-state shape')
        state[0]=init
    zeros=np.zeros((1,model.channels));mx=np.zeros((1,N));cnt=np.zeros((1,N),np.int64)
    burn_hits=np.zeros((1,model.dim),np.int64)
    t0=time.perf_counter()
    for _ in range(nb):
        dw=rng.normal(0,sdt,(model.dim,N))
        step(state,dw,zeros,dt,model.theta_b,False,mx,cnt,burn_hits)
    burn_seconds=time.perf_counter()-t0
    initial=state[0].copy()
    state=np.repeat(state,C,axis=0)
    mx=state[:,idx].copy();cnt=np.zeros((C,N),np.int64);hits=np.zeros((C,model.dim),np.int64)
    S=np.zeros((N,model.channels*M));obs=np.empty((16,N))
    if refine:
        fine=state.copy();mxf=mx.copy();cntf=cnt.copy();hitsf=hits.copy();obsf=np.empty((16,N))
    t1=time.perf_counter()
    targets=[1] if name=='dyad' else ([0,1] if name=='topographic' else [0])
    for i in range(nt):
        k=i//spb;uc=np.ascontiguousarray(ctrl3[:,:,k])
        if refine:
            dw1=rng.normal(0,np.sqrt(dt/2),(model.dim,N))
            dw2=rng.normal(0,np.sqrt(dt/2),(model.dim,N))
            step(fine,dw1,uc,dt/2,model.theta_b,True,mxf,cntf,hitsf)
            step(fine,dw2,uc,dt/2,model.theta_b,True,mxf,cntf,hitsf)
            dw=dw1+dw2
        else:dw=rng.normal(0,sdt,(model.dim,N))
        step(state,dw,uc,dt,model.theta_b,True,mx,cnt,hits)
        for j,d in enumerate(targets): S[:,j*M+k]+=dw[d]
        if (i+1)%(nt//16)==0:
            oi=(i+1)//(nt//16)-1;obs[oi]=state[0,idx]
            if refine:obsf[oi]=fine[0,idx]
    if not np.all(np.isfinite(state)) or (refine and not np.all(np.isfinite(fine))):
        raise FloatingPointError('Unclipped Euler path became nonfinite; reduce dt')
    out=dict(terminal=state[:,idx].copy(),maximum=mx,occupation=cnt/nt,S=S,
             dk=np.full(model.channels*M,T/M),observations=obs,
             burn_hits=burn_hits,hits=hits,controls=controls,
             burn_seconds=burn_seconds,window_seconds=time.perf_counter()-t1,
             N=N,seed=seed,dt=dt,burn=burn,T=T,M=M)
    if return_initial: out['initial_state']=initial
    if refine:out.update(terminal_fine=fine[:,idx].copy(),maximum_fine=mxf,
                         occupation_fine=cntf/(2*nt),hits_fine=hitsf,observations_fine=obsf)
    return out
