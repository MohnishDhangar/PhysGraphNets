# Reproduce the representation and graph audit

[Findings and definitions](EVIDENCE.md) · [Roadmap](README.md)

This independent NumPy calculation reads the **inner Full** archive named in the evidence ledger. No solver imports, extraction, network access or training. Save the block as `audit.py` outside the package. Run `python audit.py /path/to/PhysGraphNets_Ellipse_1p25ms_Both_Experiments_Full_2026-12-11.zip` with assertions enabled. The fixed hash makes this an audit of a specific archive. Do not use a similarly named compact packet.

Output order follows F32 then R32. Coverage prints vertices, triangles, maximum hop distance, probe hops, nearest coordinates, counts reached within 6/10/15 hops and minimum outlet distance. Each error row gives first step, frame count, velocity RMS, worst spatial RMS, drag/lift RMS, worst absolute drag/lift and maximum original-load reconstruction discrepancy. Integrity matrices have rows native, linear, cast, cast with prescribed trace restored. Columns give weak divergence, absolute integrated divergence and maximum prescribed coefficient change. Final lines give directions, roots in seconds and shifts in ms. Roundoff can vary by platform.

```python
import io, json, zipfile, hashlib, sys
import numpy as np

def read(z, path):
    with np.load(io.BytesIO(z.read(path)), allow_pickle=False) as a:
        return dict(a)

def continuity(d):
    tri = d['triangles']
    xy = d['vertices'][tri]
    m = np.concatenate([xy, np.ones((*tri.shape, 1))], axis=2)
    area = abs(np.linalg.det(m))/2
    G = np.linalg.inv(m)[:,:2,:]
    lump = np.bincount(tri.ravel(), np.repeat(area/3, 3))
    B = np.zeros((len(tri),3,6,2))
    for k in range(3):
        b = np.roll([.5,.5,0], k)
        g = np.concatenate([(4*b-1)*G,
              4*(b*np.roll(G,-1,axis=2)+G*np.roll(b,-1))],axis=2)
        B += np.einsum('t,i,tdj->tijd',area/3,b,g)
    fixed = set()
    for e, tag in zip(d['edges'],d['tags']):
        if tag=='right':
            continue
        t, = np.flatnonzero(np.isin(tri,e).sum(1)==2)
        for j in range(3):
            if set(tri[t,[j,(j+1)%3]])==set(e):
                fixed.update([*e,d['cells'][t,j+3]])
    mask = np.isin(d['cells'],list(fixed))
    def measure(x,u):
        div = np.bincount(tri.ravel(),np.einsum('tijd,tjd->ti',B,x).ravel())
        return [np.linalg.norm(div/np.sqrt(lump)),abs(div.sum()),
                abs(x[mask]-u[mask]).max()]
    return mask, measure

def study(z, root):
    d = read(z, root + 'dofs.npz')
    c, tri, v = d['cells'], d['triangles'], d['vertices']
    assert np.array_equal(c[:, :3], tri)
    xyz = v[tri]
    avg = lambda a: (a + np.roll(a, -1, axis=1)) / 2
    assert np.allclose(d['points'][c[:, 3:]], avg(xyz))
    mat = np.concatenate([xyz, np.ones((*tri.shape, 1))], axis=2)
    area = abs(np.linalg.det(mat)) / 2
    # Integrate P2 errors with a degree-four rule, weights sum to one.
    M = np.zeros((6, 6))
    for a, w in [(0.445948490915965, 0.223381589678011),
                 (0.091576213509771, 0.109951743655322)]:
        for k in range(3):
            b = np.roll([a, a, 1-2*a], k)
            N = np.r_[b*(2*b-1), 4*b*np.roll(b, -1)]
            M += w*np.outer(N, N)
    edges = d['edges'][d['tags']=='obstacle']
    assert len(edges)==32
    # Fluid-outward normal, irrespective of edge orientation.
    rows, weights, pn = [], [], []
    for i, j in edges:
        t, = np.flatnonzero((tri==i).any(1) & (tri==j).any(1))
        dx, dy = v[j] - v[i]
        nL = np.array([dy, -dx])
        if nL @ (xyz[t].mean(0)-v[i]) > 0:
            nL *= -1
        g = nL @ np.linalg.inv(mat[t])[:2]
        b = np.isin(tri[t], [i, j])*0.5
        weights.append(np.r_[(4*b-1)*g, 4*(b*np.roll(g,-1)+g*np.roll(b,-1))])
        pn.append(nL)
        rows.append(t)
    def loads(u, p):
        P = p[edges].mean(1) @ np.array(pn)
        D = np.einsum('ij,ijk->k', weights, u[rows])
        return (P - 0.001*D)/0.05
    log = {r['step']: r['primary']['diagnostics'] for r in
           map(json.loads, z.read(root+'observations.jsonl').splitlines())}
    assert sorted(log)==list(range(32,6401,32))
    results = []
    mask, measure = continuity(d)
    checks = []
    for step, rec in sorted(log.items()):
        a = read(z, root+f'step-{step:05d}.npz')
        assert a['step']==step and a['dt']==0.00125 and np.isclose(a['time'],step/800)
        u, p = a['velocity'][c], a['pressure']
        native = loads(u, p)
        err = abs(native - [rec['drag'],rec['lift']]).max()
        assert err < 1e-11
        linear = u.copy()
        linear[:,3:] = avg(u[:,:3])
        cast = lambda x: x.astype('f4').astype('f8')
        restored = cast(u)
        restored[mask] = u[mask]
        checks.append([measure(x,u) for x in [u,linear,cast(u),restored]])
        for kind, x, y in [('P1', linear, p), ('FP32', cast(u), cast(p))]:
            e = x - u
            mse = np.einsum('t,tij,ik,tkj->',area,e,M,e)/area.sum()
            results.append([kind,step,float(mse),*(loads(x,y)-native),err])
    for name in ['P1','FP32']:
        a = np.array([row[1:] for row in results if row[0]==name])
        for start in [32,4800]:
            _, s, cd, cl, check = a[a[:,0]>=start].T
            print(root,name,start,len(s),np.sqrt(s.mean()),np.sqrt(s.max()),
                  np.sqrt(np.mean(cd**2)),np.sqrt(np.mean(cl**2)),
                  abs(cd).max(),abs(cl).max(), check.max())

    checks = np.array(checks)
    print('maxima',checks.max(0))
    print('exceedances',(checks>[1e-9,1e-10,1e-12]).sum(0))
    timing(log, results)

def roots(t, y):
    t, y = np.array(t), np.array(y)
    assert np.all(y!=0)
    i = np.flatnonzero(y[:-1]*y[1:]<0)
    return np.sign(y[i+1]), t[i]-y[i]*(t[i+1]-t[i])/(y[i+1]-y[i])

def timing(log, results):
    steps = sorted(s for s in log if s>=4800)
    t = np.array(steps)/800
    y = np.array([log[s]['lift'] for s in steps])
    d, r = roots(t,y)
    print('native', d, r)
    for kind in ['P1','FP32']:
        e = [row[4] for row in results if row[0]==kind and row[1]>=4800]
        a, b = roots(t, y+e)
        print(kind, a, b, (b-r)*1000 if np.array_equal(a,d) else 'unmatched')

def coverage(z, root):
    d = read(z, root+'dofs.npz')
    v, tri = d['vertices'], d['triangles']
    adj = [set() for _ in v]
    for cell in tri:
        for i in cell:
            adj[i].update(cell)
    dist = np.full(len(v), -1)
    queue = list(np.unique(d['edges'][d['tags']=='obstacle']))
    dist[queue] = 0
    for i in queue:
        for j in adj[i]:
            if dist[j] < 0:
                queue.append(j)
                dist[j] = dist[i]+1
    assert min(dist)>=0
    idx = [np.linalg.norm(v-[x,.2],axis=1).argmin() for x in [.35,.50,.70]]
    print(root, len(v),len(tri),int(dist.max()),dist[idx],v[idx],
          [int((dist<=h).sum()) for h in (6,10,15)],
          dist[d['edges'][d['tags']=='right']].min())

def run(z):
    for case in ['F32','R32']:
        coverage(z, f'native/{case}-1p25ms/')
        study(z, f'native/{case}-1p25ms/')

if __name__ == '__main__':
    with open(sys.argv[1],'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == '7ee94921f5f90c821146111fa70cbc5f5a5368f901b84b2830985f5eca247e70'
    with zipfile.ZipFile(sys.argv[1]) as archive:
        run(archive)
```

The analysis functions above were run against the archive in memory. Its digest was checked separately in that session. The command-line wrapper makes the same inputs convenient to read from disk. The root finder intentionally rejects exact sampled zeros in this fixed fixture. Use a predeclared convention for flat or zero-valued samples in future cases.
