"""Supplemental wall and phase comparisons. No shifts enter eligibility."""
import numpy as np

from physgraph.teacher.traction_audit import TractionAudit
from .lag import fit
from .records import PROBES, require


def wall(series,divisions=64):
    """Compare the fluid-side P1 pressure and linear normal derivative by chord.

    Evaluate every layout at two Gauss points on each of the same physical
    subsegments. The quadrature is exact for their squared affine differences.
    """
    d = series.domain
    audit = TractionAudit(d.space,d.case)
    v = audit.vertices
    n = len(v)
    require(n in (32,64,128) and divisions in (64,128) and divisions%n==0,
            'unexpected wall for the ellipse diagnostic')
    count = divisions//n
    q,w = np.polynomial.legendre.leggauss(2)
    q = ((np.arange(count)[:,None]+(q+1)/2)/count).ravel()
    # Recover linear traces from independent Cartesian evaluations on the
    # whole original facet. Never average two gradients at a shared vertex.
    t = (q-audit.q[0])/(audit.q[-1]-audit.q[0])
    basis = np.stack((1-t,t),axis=1)
    pts = v[:,0,None]+q[None,:,None]*(v[:,1,None]-v[:,0,None])
    xy = pts.reshape(-1,2)
    order = np.argsort(np.arctan2(*(xy-d.case.center).T[::-1]))
    weights = (audit.length[:,None]*np.tile(w,count)/(2*count)).ravel()[order]
    records = []
    for j,s in enumerate(series.samples):
        fields = series.state(j)
        a = audit.evaluate(fields['velocity'],fields['pressure'])
        values = np.concatenate((a['pressure'][...,None],a['gradient']),axis=2)
        data = basis@values[:,[0,-1]]
        force = (data[:,:,:1]*audit.normal[:,None]-d.case.viscosity*data[:,:,1:])
        arm = pts-np.array(d.case.spec['loads']['origin'])
        torque = arm[:,:,0]*force[:,:,1]-arm[:,:,1]*force[:,:,0]
        integrated = weights@np.column_stack((force.reshape(-1,2),torque.ravel()))[order]
        coeff = integrated*d.case.density/d.case.force_scale
        coeff[2] /= d.case.scales[1]
        require(max(abs(coeff-[s[k] for k in ('drag','lift','moment')]))<1e-11,
                'common wall load mismatch')
        records.append(data.reshape(-1,3)[order])
    return xy[order],weights,np.array(records)


def wall_rms(a,b):
    x,w,u = a
    y,h,v = b
    require(np.max(abs(x-y))<1e-13 and np.max(abs(w-h))<1e-13,'different wall locations')
    sq = (u-v)**2
    out = {}
    for name,sl in [('full',slice(None)),('startup',slice(25)),('late',slice(149,None))]:
        mean = (w/w.sum())@sq[sl].mean(axis=0)
        out[name] = dict(pressure_m2_s2=np.sqrt(mean[0]),normal_derivative_per_s=np.sqrt(mean[1:].sum()))
    return out


def window_fits(a,b):
    """Sensitivity of delay to waveform scaling, sampling and interval."""
    out = {}
    for label,window in [('final',(7.,7.8)),('earlier',(6.9,7.7)),
                         ('later',(7.1,7.85)),('late',(6.,7.85))]:
        out[label] = dict(window_s=window)
        for clock in ('samples','dense'):
            out[label][clock] = {}
            for key in PROBES:
                traces = [(np.array([s['time'] for s in rows]),np.array([s[key] for s in rows]))
                          for rows in (getattr(a,clock),getattr(b,clock))]
                fits = {}
                for mode in ('fixed','affine'):
                    lag,(e,g,c) = fit(*traces,window,mode=='affine')
                    fits[mode] = dict(lag_ms=lag*1e3,rms_m_s=e,gain=g,offset_m_s=c,
                                      boundary=bool(abs(lag)>=.1199999))
                out[label][clock][key] = fits
    return out
