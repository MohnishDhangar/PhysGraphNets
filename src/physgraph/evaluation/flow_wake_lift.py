"""DFG pressure moments and physical-time wake diagnostics."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.fem.geometry import element_geometry
from physgraph.fem.quadrature import interval_rule
from physgraph.fem.stokes import p2_basis
from physgraph.fem.stokes_boundary import facet_barycentric, stokes_facets


class CylinderLift:
    """Keep the locked polygon traction and resolve the entire P1 trace."""
    def __init__(self, space, case):
        self.monitor = ScreenChecks(space,case)
        self.case = case
        self.space = space
        self.facets = stokes_facets(space.mesh)
        rule, weights = interval_rule(4)
        cells, values, weights_all, points, normals = [], [], [], [], []
        self.outlet = []
        for facet in self.facets:
            if facet.tag not in ("cylinder","right"):
                continue
            bary = facet_barycentric(facet,rule)
            tri = space.mesh.triangles[facet.cell]
            if facet.tag == "right":
                _,grad = element_geometry(space.mesh.nodes[tri])
                grad2 = p2_basis(bary,grad)[1]
                self.outlet.append((tri,space.cells[facet.cell],bary,grad2 @ facet.normal,
                                    facet.normal,facet.length*weights))
                continue
            cells.append(tri)
            values.append(bary)
            weights_all.append(facet.length*weights)
            points.append(bary @ space.mesh.nodes[tri])
            normals.append(facet.normal)
        self.cells = np.asarray(cells)
        self.bary = np.asarray(values)
        self.weights = np.asarray(weights_all)
        xy = np.asarray(points)-case.center
        self.theta = np.arctan2(xy[:,:,1],xy[:,:,0])
        self.normal = np.asarray(normals)
        basis = np.stack((np.ones_like(self.theta),np.cos(self.theta),np.sin(self.theta)),axis=-1)
        self.angular_basis = basis.reshape(-1,3)
        weighted = self.angular_basis.T*self.weights.ravel()
        self.mode_operator = np.linalg.solve(weighted @ self.angular_basis,weighted)
        self.body_dofs = np.unique([i for f in self.facets if f.tag=="cylinder"
                                   for i in (*f.vertices,space.cells[f.cell,3+f.local_edge])])

    def trace(self, pressure):
        return np.einsum("eqi,ei->eq",self.bary,pressure[self.cells])

    def surface_pressure_force(self, pressure):
        return np.einsum("eq,eq,ec->c",self.weights,self.trace(pressure),self.normal)

    def row(self,time,u,p):
        row = self.monitor.check(u,p,time)
        pressure = self.monitor.traction_p.T @ p/self.case.force_scale
        viscous = self.monitor.traction_u @ u/self.case.force_scale
        trace = self.trace(p)
        modes = self.mode_operator @ trace.ravel()
        remainder = trace.ravel()-self.angular_basis @ modes
        row.update(pressure_drag=float(pressure[0]),pressure_lift=float(pressure[1]),
                   viscous_drag=float(viscous[0]),viscous_lift=float(viscous[1]),
                   pressure_mean=float(modes[0]),streamwise_mode=float(modes[1]),
                   transverse_mode=float(modes[2]),
                   higher_mode_rms=float(np.sqrt(np.dot(self.weights.ravel(),remainder**2)/self.weights.sum())))
        return row,trace

    def outlet_residual(self,u,p):
        """Pointwise conormal and pressure trace L2 on the polygonal outlet."""
        traction = pressure = 0.
        for tri,dofs,bary,normal_grad,n,weights in self.outlet:
            ph = bary @ p[tri]
            value = self.case.viscosity*(normal_grad @ u[dofs])-ph[:,None]*n
            traction += weights @ np.sum(value**2,axis=1)
            pressure += weights @ ph**2
        return dict(conormal_l2=float(np.sqrt(traction)),pressure_trace_l2=float(np.sqrt(pressure)))

    def weak_reaction(self,u,p,old,older,dt,*,startup=False,oseen=False):
        """Uneliminated volume residual for the natural DFG momentum weak form."""
        ops = self.monitor.ops
        alpha = 1. if startup else 1.5
        h = old if startup else (4.*old-older)/3.
        convect = old if startup else 2.*old-older
        if oseen:
            conv = ops.basis @ convect[self.space.cells]
            grad = np.einsum("tqid,tic->tqcd",ops.grad,u[self.space.cells])
            convection = ops.scatter(ops.weighted_basis_transpose @ np.einsum("tqcd,tqd->tqc",grad,conv))
        else:
            convection = ops.convection(u.T.ravel())
        rhs = ops.mass @ ((alpha/dt)*(u-h)).T.ravel()+ops.viscous @ u.T.ravel()+convection+ops.divergence.T @ p
        residual = rhs.reshape(2,-1).T
        free = np.setdiff1d(np.arange(ops.nv),np.concatenate(list(self.monitor.fixed.values())))
        outlet = np.intersect1d(free,np.unique([i for f in self.facets if f.tag=="right"
                  for i in (*f.vertices,self.space.cells[f.cell,3+f.local_edge])]))
        return residual,dict(cylinder_coefficients=(-residual[self.body_dofs].sum(axis=0)/self.case.force_scale).tolist(),
                             free_momentum_l2=float(np.linalg.norm(residual[free])),
                             free_outlet_momentum_l2=float(np.linalg.norm(residual[outlet])))


def crossings(times, values):
    """Sign-changing adjacent intervals, including exact sampled roots once."""
    result = []
    last = None
    for i,(t0,t1) in enumerate(zip(times,times[1:])):
        a,b = values[i:i+2]
        if a == 0.:
            continue
        if b == 0.:
            j = i+1
            while j+1<len(values) and values[j+1]==0.:
                j += 1
            if j+1==len(values) or a*values[j+1]>=0.:
                continue
            t1 = times[j+1]
            root = (times[i+1]+times[j])/2.
            direction = np.sign(values[j+1])
        elif a*b<0.:
            root = t0-a*(t1-t0)/(b-a)
            direction = np.sign(b)
        else:
            continue
        if last!=root:
            result.append(dict(time=float(root),direction=int(direction),
                               bracket=[float(t0),float(t1)],bracket_width=float(t1-t0)))
            last=root
    return result


def extrema(times,values,prominence):
    result = []
    for direction in (-1,1):
        ids,_ = find_peaks(direction*values,prominence=prominence)
        result.extend(dict(time=float(times[i]),value=float(values[i]),direction=direction,
                           bracket=[float(times[i-1]),float(times[i+1])]) for i in ids)
    return sorted(result,key=lambda row:row["time"])


def _pair_events(reference, candidate, max_separation):
    available = list(candidate)
    matched, missed = [], []
    for r in reference:
        compatible = [a for a in available if a["direction"]==r["direction"]
                      and abs(a["time"]-r["time"])<=max_separation]
        if compatible:
            a = min(compatible,key=lambda row:abs(row["time"]-r["time"]))
            available.remove(a)
            matched.append(dict(reference=r,candidate=a,offset_s=a["time"]-r["time"]))
        else:
            missed.append(r)
    return dict(pairs=matched,unmatched_reference=missed,unmatched_candidate=available)


def phase_metrics(times, truth, prediction, scale, *, offset_limit=.06, match_limit=.12):
    """Estimate phase on common support. Locked scores never use this shift."""
    t,r,p = (np.asarray(a,dtype=float) for a in (times,truth,prediction))
    if (t.ndim!=1 or r.shape!=t.shape or p.shape!=t.shape or len(t)<3
            or not np.isfinite([t,r,p]).all() or np.any(np.diff(t)<=0)
            or not np.isfinite([scale,offset_limit,match_limit]).all()
            or min(scale,offset_limit,match_limit)<=0.):
        raise ValueError("phase diagnostic requires finite aligned increasing samples and positive scales")
    inside = (t>=t[0]+offset_limit)&(t<=t[-1]-offset_limit)
    ts,rs = t[inside],r[inside]
    rms = lambda a: float(np.sqrt(np.mean((a/scale)**2)))
    notes = dict(same_time_rms=rms(p-r),
                 zero_crossings=_pair_events(crossings(t,r),crossings(t,p),match_limit),
                 extrema=_pair_events(extrema(t,r,.015*scale),extrema(t,p,.015*scale),match_limit),
                 sample_spacing_s=float(np.max(np.diff(t))))
    if len(ts)>=3:
        fit = minimize_scalar(lambda shift:rms(np.interp(ts+shift,t,p)-rs),
                             bounds=(-offset_limit,offset_limit),method="bounded",
                             options={"xatol":1e-10})
        notes["diagnostic_offset"] = dict(offset_s=float(fit.x),shifted_rms=float(fit.fun),
            same_support_unshifted_rms=rms(p[inside]-rs),support_s=[float(ts[0]),float(ts[-1])],
            search_bound_s=offset_limit)
    return notes
