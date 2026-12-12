"""Physical request, independent of mesh numbering and nonlinear state."""
import hashlib
import json
from pathlib import Path

import numpy as np


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


class Channel:
    def __init__(self, path, *, dt=None, arm=None):
        self.spec = json.loads(Path(path).read_text())
        s = self.spec
        g, p, loads = s['geometry'], s['physics'], s['loads']
        supported = [
            (s, 'schema case geometry units roles physics loads outputs solver layouts'),
            (p, 'density viscosity initial forcing inlet peak_speed period_half_s walls outlet pressure_datum'),
            (loads, 'length velocity drag lift origin moment estimator'),
            (s['solver'], 'dt horizon arm output_dt'),
        ]
        for section, keys in supported:
            if set(section) != set(keys.split()):
                raise ValueError('unsupported or missing case keys: ' + str(set(section) ^ set(keys.split())))
        self.center = np.asarray(g['center'], float)
        if self.center.shape != (2,) or not np.isfinite(self.center).all():
            raise ValueError('require a finite planar center')
        self.length, self.height = g['channel']
        self.viscosity, self.density = p['viscosity'], p['density']
        self.dt = s['solver']['dt'] if dt is None else dt
        self.arm = s['solver']['arm'] if arm is None else arm
        self.duration = s['solver']['horizon']
        self.cadence = s['solver']['output_dt']
        self.scales = loads['velocity'], loads['length']
        self.force_scale = .5*self.density*loads['velocity']**2*loads['length']
        required = dict(initial='rest', forcing='zero', inlet='parabolic_half_sine',
                        walls='stationary_no_slip', outlet='zero_laplacian_conormal', pressure_datum='natural')
        if (s['schema'] != 1 or any(p[k] != v for k,v in required.items()) or
            s['units'] != dict(length='m', time='s', velocity='m/s', pressure='m2/s2', force='N/m') or
            s['outputs'] != ['velocity','pressure','drag','lift','moment'] or
            loads['estimator'] != 'body_laplacian_conormal' or loads['moment'] != 'counterclockwise'):
            raise ValueError('unsupported physics, units, loads or output request')
        roles = s['roles']
        if (sorted(roles.values()) != ['inlet','obstacle','outlet','wall'] or
                roles.get(g['body']) != 'obstacle'):
            raise ValueError('require one named stationary body, inlet, outlet and wall group')
        numbers = np.array([self.length,self.height,self.viscosity,self.density,self.dt,self.duration,
                            self.cadence,p['peak_speed'],p['period_half_s'],*self.scales])
        if (not np.all(np.isfinite(numbers) & (numbers>0)) or self.duration > p['period_half_s']
                or self.arm not in ('N1','Nstar') or self.cadence < self.dt
                or any(abs(v/self.dt-round(v/self.dt))>1e-9 for v in (self.duration,self.cadence))):
            raise ValueError('unsupported timestep, cadence, horizon or physical scale')
        if (2*p['peak_speed']/3)*loads['length']/self.viscosity > 100*(1+1e-12):
            raise ValueError('channel v1 supports peak bulk Reynolds number <= 100')
        axes = np.asarray([loads['drag'], loads['lift']])
        if (axes.shape != (2,2) or not np.allclose(axes@axes.T,np.eye(2)) or
                np.asarray(loads['origin']).shape != (2,) or not np.isfinite(loads['origin']).all()):
            raise ValueError('invalid force axes or moment origin')
        self.body = g['body']
        geometry={k:v for k,v in g.items() if k!='facets'}
        if 'segments' in geometry:
            geometry['segments']=[{k:v for k,v in segment.items() if k!='samples'}
                                  for segment in geometry['segments']]
        self.geometry_id = identity(geometry)
        self.physical_id = identity(dict(geometry=self.geometry_id, physics=p, roles=roles, loads=loads,
                                         horizon=self.duration, units=s['units']))
        self.boundary_velocity = {'inlet':self.inlet,'wall':self.zero,'obstacle':self.zero}

    @staticmethod
    def zero(points, time):
        return np.zeros_like(points)

    def inlet(self, points, time):
        y = points[:,1]/self.height
        p = self.spec['physics']
        speed = p['peak_speed']*np.sin(np.pi*time/p['period_half_s'])
        return np.column_stack((4*speed*y*(1-y),np.zeros_like(y)))

    def polygon(self):
        g = self.spec['geometry']
        if 'segments' in g:
            pieces=[]
            for part in g['segments']:
                count=part['samples']
                if type(count) is not int or not 1<=count<=4096:
                    raise ValueError('invalid segment sample count')
                t=np.arange(count)/count
                if part['type']=='line':
                    start,end=np.array(part['start']),np.array(part['end'])
                    points=start+t[:,None]*(end-start)
                elif part['type']=='arc' and part['radius']>0:
                    a,b=np.deg2rad(part['angles_deg'])
                    theta=a+t*(b-a)
                    points=part['center']+part['radius']*np.column_stack((np.cos(theta),np.sin(theta)))
                else:
                    raise ValueError('unsupported boundary curve segment')
                pieces.append(points)
            return self.center+np.vstack(pieces)
        a,b = (np.asarray(g[k],float) for k in ('cos_xy','sin_xy'))
        if a.shape != b.shape or a.ndim != 2 or a.shape[1]!=2 or not 8<=g['facets']<=4096:
            raise ValueError('invalid Fourier body or boundary sample count')
        theta = 2*np.pi*np.arange(g['facets'])[:,None]/g['facets']*np.arange(1,len(a)+1)
        return self.center + np.cos(theta)@a + np.sin(theta)@b
