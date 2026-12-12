"""Archived piecewise-linear wake lag diagnostic."""
import numpy as np
from scipy.optimize import minimize_scalar
def objective(coarse,fine,window,lag,affine):
    t5,u5=coarse
    tf,uf=fine
    lo,hi=window
    # Split at every shifted native knot. Two Gauss points integrate products
    # of these piecewise-linear interpolants exactly on each subinterval.
    shifted=tf+lag
    assert lo>=max(t5[0],shifted[0]) and hi<=min(t5[-1],shifted[-1])
    grid=np.unique(np.r_[lo,t5[(lo<t5)&(t5<hi)],shifted[(lo<shifted)&(shifted<hi)],hi])
    half=np.diff(grid)*.5
    mid=grid[:-1]+half
    t=np.r_[mid-half/np.sqrt(3),mid+half/np.sqrt(3)]
    w=np.tile(half/(hi-lo),2)
    a,b=np.interp(t,t5,u5),np.interp(t,shifted,uf)
    gain,bias=1.,0.
    if affine:
        ma,mb=w@a,w@b
        var=w@((b-mb)**2)
        if var<=0: raise ValueError('flat velocity trace')
        gain=max(0.,(w@((a-ma)*(b-mb)))/var)
        bias=ma-gain*mb
    return float(np.sqrt(w@((a-gain*b-bias)**2))),float(gain),float(bias)

def fit(coarse,fine,window,affine):
    def fun(lag): return objective(coarse,fine,window,lag,affine)[0]
    grid=np.linspace(-.12,.12,241)
    values=np.array([fun(lag) for lag in grid])
    i=int(np.argmin(values))
    lag=grid[i]
    if 0<i<len(grid)-1:
        res=minimize_scalar(fun,bounds=(grid[i-1],grid[i+1]),method='bounded',options={'xatol':1e-10})
        if res.fun<values[i]: lag=res.x
    return lag,objective(coarse,fine,window,lag,affine)

