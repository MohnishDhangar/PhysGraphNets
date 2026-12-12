"""Offline geometry fixtures. No mesher library linked into the solver."""
from pathlib import Path
import json
import subprocess
import shlex
import os
import numpy as np

from physgraph.teacher.case import Channel, identity
from physgraph.teacher.mesh import read_mesh
from physgraph.fem.stokes import taylor_hood_space
from .records import digest, publish, require


def validate(poly,box):
    """Single simple CCW polyline strictly inside the channel, metres."""
    p = np.asarray(poly,dtype=float)
    require(p.ndim==2 and p.shape[1]==2 and len(p)>=3 and np.isfinite(p).all(),'invalid XY')
    require(np.all(p>0) and np.all(p<box),'contact with channel')
    require(len(np.unique(p,axis=0))==len(p),'duplicate vertex')
    ends = np.roll(p,-1,axis=0)
    def cross(a,b):
        return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    area = cross(p,ends).sum()/2
    require(area>1e-14,'nonpositive area')
    for i,(a,b) in enumerate(zip(p,ends,strict=True)):
        require(np.linalg.norm(b-a)>1e-12,'vanishing side')
        prev = p[i-1]-a
        require(abs(cross(prev,b-a))>1e-15 or prev@(b-a)<0,'backtracking segment')
        for j in range(i+2,len(p)):
            if i==0 and j==len(p)-1:
                continue
            c,d = p[j],ends[j]
            if np.any(np.maximum(np.minimum(a,b),np.minimum(c,d))>
                      np.minimum(np.maximum(a,b),np.maximum(c,d))+1e-13):
                continue
            require(cross(b-a,c-a)*cross(b-a,d-a)>1e-26 or
                    cross(d-c,a-c)*cross(d-c,b-c)>1e-26,'self-intersection or ambiguous clearance')
    return area


def geo(case):
    length,height = case.length,case.height
    body = case.polygon()
    validate(body,[length,height])
    # Boundary lines point with the fluid to their left. One line per declared segment.
    points = np.vstack(([[0.,0.],[length,0.],[length,height],[0.,height]],body[::-1]))
    lines = ['Mesh.MshFileVersion=2.2;', 'Mesh.Binary=0;', 'Mesh.ElementOrder=1;',
             'Mesh.MeshSizeExtendFromBoundary=0;', 'Mesh.MeshSizeFromPoints=0;',
             'Mesh.MeshSizeFromCurvature=0;','Mesh.Algorithm=6;']
    for j,(x,y) in enumerate(points,1):
        lines.append(f'Point({j})={{{x:.17g},{y:.17g},0}};')
    for j in range(1,len(points)+1):
        end = 1 if j==4 else 5 if j==len(points) else j+1
        lines.append(f'Line({j})={{{j},{end}}};')
    sides = ','.join(map(str,range(5,len(points)+1)))
    names = {v:k for k,v in case.spec['roles'].items()}
    require(all(n.isascii() and n.isidentifier() for n in names.values()),'invalid physical group identifier')
    groups = {'inlet':'4','outlet':'2','wall':'1,3','obstacle':sides}
    for tag,ids in groups.items():
        lines.append(f'Physical Curve("{names[tag]}")={{{ids}}};')
    x0,y0 = body.min(axis=0)
    x1,y1 = body.max(axis=0)
    h = y1-y0
    lines += ['Curve Loop(1)={1,2,3,4};',f'Curve Loop(2)={{{sides}}};',
              'Plane Surface(1)={1,2};','Physical Surface("fluid")={1};',
              f'Transfinite Curve {{{sides}}}=2;',
              'Field[1]=Distance;',f'Field[1].CurvesList={{{sides}}};',
              f'Field[1].PointsList={{{sides}}};','Field[1].Sampling=16;',
              'Field[2]=Threshold; Field[2].InField=1;',
              f'Field[2].SizeMin={h/14}; Field[2].SizeMax={h/2};',
              f'Field[2].DistMin={h*.1}; Field[2].DistMax={2*h};',
              'Field[3]=Box;',f'Field[3].VIn={h/6}; Field[3].VOut={h/2};',
              f'Field[3].XMin={x1}; Field[3].XMax={min(length,x1+7*h)};',
              f'Field[3].YMin={y0-h*.5}; Field[3].YMax={y1+h*.5};',
              f'Field[3].Thickness={h};','Field[4]=Min; Field[4].FieldsList={2,3};',
              'Background Field=4;']
    return '\n'.join(lines)+'\n'


def import_linear(case,path):
    """Strict offline envelope before delegating to the historical FEM reader."""
    area = validate(case.polygon(),[case.length,case.height])
    rows = Path(path).read_text(encoding='ascii').splitlines()
    headers = [r for r in rows if r.startswith('$')]
    require(headers==[v for k in ('MeshFormat','PhysicalNames','Nodes','Elements')
                       for v in ('$'+k,'$End'+k)],'missing, duplicate or unsupported MSH section')
    first = rows.index('$PhysicalNames')+2
    groups = {}
    for line in rows[first:rows.index('$EndPhysicalNames')]:
        dim,index,name = shlex.split(line)
        key = (int(dim),int(index))
        require(key not in groups and key[1]>0,'ambiguous physical tag')
        groups[key]=name
    expected = {(1,k) for k in case.spec['roles']}|{(2,'fluid')}
    require(len(groups)==len(expected) and {(dim,n) for (dim,_),n in groups.items()}==expected,
            'ambiguous or incomplete group names')
    mesh,quality,polygon = read_mesh(case,path)
    require(abs(quality['area']+area-case.length*case.height)<1e-12,'geometry area')
    return mesh,quality,polygon


def fixtures(tool,folder,out):
    folder.mkdir(exist_ok=True,parents=True)
    result = {}
    for name,vertices in [('rounded',None),
            ('rotated',[[-.06,-.04],[.06,-.04],[.06,.04],[-.06,.04]]),
            ('concave',[[-.06,-.05],[.06,-.05],[.06,-.01],[0.,-.01],[0.,.05],[-.06,.05]])]:
        spec = json.loads(Path('configs/teacher/rounded-rectangle.json').read_text())
        spec['case'] = name
        if vertices is not None:
            v = np.array(vertices)
            if name=='rotated':
                v = v@np.array([[.8,.6],[-.6,.8]])
            spec['geometry']['segments'] = [dict(type='line',start=a.tolist(),end=b.tolist(),
                samples=int(np.ceil(np.linalg.norm(b-a)/.009))) for a,b in zip(v,np.roll(v,-1,axis=0))]
        casefile = folder/(name+'.json')
        publish(casefile,spec)
        case = Channel(casefile)
        path = folder/(name+'.geo')
        path.write_text(geo(case))
        meshfile = path.with_suffix('.msh')
        env = os.environ.copy()
        if Path(tool).is_absolute():
            # The standalone Gmsh wheel uses /usr/bin/env python.
            env['PATH']=str(Path(tool).parent)+os.pathsep+env['PATH']
        proc = subprocess.run([tool,str(path),'-2','-nt','1','-v','2','-o',str(meshfile)],
                              env=env,capture_output=True,text=True)
        log = proc.stderr+proc.stdout
        require(proc.returncode==0 and 'Error' not in log,'Gmsh failed '+log[-500:])
        mesh,q,poly = import_linear(case,meshfile)
        space = taylor_hood_space(mesh)
        result[name] = dict(quality=q,mesh=digest(meshfile),geo=digest(path),
                            polygon=poly,outline=identity(case.polygon().tolist()),p2=len(space.points))
    publish(out/'geometry_fixtures.json',result)
