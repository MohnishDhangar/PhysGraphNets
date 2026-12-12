"""Physical coordinate views of evaluated native states and paired discrepancies."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.tri import Triangulation
from matplotlib.ticker import MaxNLocator
from physgraph.fem.stokes import p2_basis
from physgraph.foundation.assessment import PAIRS,OUTPUTS
from physgraph.foundation.records import require

ORDER = ['F32','F32-H1','R32','R32-H1']
COLORS = ['#126e99','#60a4c6','#b14928','#df9268']


def finish(fig,path,source):
    fig.text(.015,.008,'Ellipse  •  N1  •  Δt = 1.25 ms     |     '+source,fontsize=8,color='#324e64')
    fig.savefig(path,dpi=165,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)


def mesh_views(domains,out):
    src = 'mesh_manifest.json   ·   fixed 32-chord body   ·   axes in m'
    for title,box in [('channel',(0,2.2,0,.41)),('wake',(.26,1.,.095,.305))]:
        fig,axes = plt.subplots(4,1,figsize=(12,11 if title=='channel' else 14))
        for ax,key in zip(axes,ORDER):
            draw_mesh(ax,domains[key].mesh,box,.23)
            ax.set_title(f'{key}     ·     {len(domains[key].mesh.triangles):,} triangles',loc='left',fontsize=10)
        fig.tight_layout(rect=[0,.025,1,1])
        finish(fig,out/(title+'.png'),src)
    for name,boxes in [('wall',[('Inlet',(0,.085,.10,.29)),('Leading',(.106,.155,.156,.244)),
                                ('Trailing',(.245,.294,.156,.244)),('Outlet',(2.115,2.2,.10,.29))]),
                       ('body',[('Obstacle',(.10,.30,.115,.285))])]:
        fig,axes = plt.subplots(4,len(boxes),figsize=(11 if len(boxes)>1 else 4,12),squeeze=False)
        for row,key in zip(axes,ORDER):
            for ax,(title,box) in zip(row,boxes):
                draw_mesh(ax,domains[key].mesh,box,.45)
                ax.set_title(f'{key}   ·   {title}',fontsize=9)
        fig.tight_layout(rect=[0,.035,1,1])
        finish(fig,out/(name+'.png'),src)
    fig,axes = plt.subplots(1,3,figsize=(11,3.6))
    for key,c in zip(ORDER,COLORS):
        mesh = domains[key].mesh
        xy = mesh.nodes[mesh.triangles]
        lens = np.linalg.norm(xy-np.roll(xy,-1,axis=1),axis=2)
        a,b,d = np.sort(lens).T
        theta = np.degrees(np.arccos(np.clip((b*b+d*d-a*a)/(2*b*d),-1,1)))
        for ax,v in zip(axes,[theta,d/a,d*1e3]):
            ax.plot(np.sort(v),np.arange(1,len(v)+1)/len(v),label=key,color=c,
                    linestyle='--' if 'H1' in key else '-')
    for ax,label in zip(axes,['Minimum angle (°)','Longest / shortest side','Longest side (mm)']):
        ax.set_xlabel(label)
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Fraction of triangles ≤ x')
    axes[-1].legend(frameon=False,fontsize=8)
    fig.tight_layout(rect=[0,.06,1,1])
    finish(fig,out/'quality.png','mesh_manifest.json   ·   parent and H1 shape distributions coincide')


def draw_mesh(ax,m,box,lw):
    ax.triplot(m.nodes[:,0],m.nodes[:,1],m.triangles,lw=lw,color='#486578')
    for tag in ('obstacle','wall','inlet','right'):
        edges = m.boundary_edges[m.boundary_edge_tags==tag]
        ax.add_collection(LineCollection(m.nodes[edges],colors='#ba4319',lw=1.1))
        ax.plot(*m.nodes[edges[:,0]].T,'o',color='#ba4319',ms=2.2)
    ax.axis(box)
    ax.set_aspect('equal')
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=7)


def raster(space,u,p,box,nx):
    """Evaluate P2 value and analytic curl in the actual owner triangle."""
    x0,x1,y0,y1 = box
    ny = round(nx*(y1-y0)/(x1-x0))
    x,y = np.meshgrid(np.linspace(x0,x1,nx),np.linspace(y0,y1,ny))
    nodes,t = space.mesh.nodes,space.mesh.triangles
    ids = Triangulation(*nodes.T,triangles=t).get_trifinder()(x.ravel(),y.ravel())
    active = ids>=0
    owners = ids[active]
    inv = np.linalg.inv(np.concatenate((nodes[t],np.ones((*t.shape,1))),axis=2))[owners]
    xy = np.column_stack((x.ravel(),y.ravel(),np.ones(x.size)))[active]
    b = np.einsum('ni,nij->nj',xy,inv)
    require(b.min()>-1e-9,'invalid contour location')
    N = p2_basis(b,np.zeros((3,2)))[0]
    local = u[space.cells[owners]]
    vel = np.einsum('ni,nij->nj',N,local)
    pressure = np.einsum('ni,ni->n',b,p[t[owners]])
    g = inv[:,:2,:]
    deriv = np.concatenate((g*(4*b[:,None]-1),
             4*(g*np.roll(b[:,None],-1,axis=2)+np.roll(g,-1,axis=2)*b[:,None])),axis=2)
    gradient = deriv@local
    vals = np.full((x.size,4),np.nan)
    vals[active] = np.column_stack((vel,pressure,gradient[:,0,1]-gradient[:,1,0]))
    return vals.reshape(ny,nx,4)


def images(runs,out,j=178):
    at = runs['F32'].samples[j]['time']
    src = f'Native FP64 states at {at:g} s   ·   matched physical coordinates (m)   ·   verified.json'
    for area,box,n in [('wake',(.05,1.1,0,.41),650),('wall',(.11,.29,.12,.28),280)]:
        maps = {}
        for k in ORDER:
            data = runs[k].state(j)
            maps[k] = raster(runs[k].domain.space,data['velocity'],data['pressure'],box,n)
        if area=='wake':
            for index,title,units in [(None,'Speed','m/s'),(2,'Kinematic pressure','m²/s²'),(3,'Vorticity','1/s')]:
                panels = {k:np.linalg.norm(v[:,:,:2],axis=2) if index is None else v[:,:,index] for k,v in maps.items()}
                image_grid(panels,box,title,units,src,out/(title.split()[0]+'.png'),signed=index!=None)
        for index,title,units in [(None,'Velocity difference','m/s'),(2,'Pressure difference','m²/s²')]:
            panels = {}
            for a,b in PAIRS.values():
                diff = maps[a]-maps[b]
                panels[a+' − '+b] = np.linalg.norm(diff[:,:,:2],axis=2) if index is None else abs(diff[:,:,2])
            image_grid(panels,box,'Absolute '+title.lower(),units,src,out/(area+'-'+title.split()[0]+'.png'))


def image_grid(panels,box,title,units,src,path,signed=False):
    vmax = np.nanmax(abs(np.stack(list(panels.values()))))
    fig,axes = plt.subplots(2,2,figsize=(11,5.6 if box[1]>1 else 9))
    fig.subplots_adjust(left=.055,right=.88,bottom=.10,top=.87,hspace=.34,wspace=.18)
    for ax,(k,v) in zip(axes.flat,panels.items()):
        im = ax.imshow(v,extent=box,origin='lower',cmap='RdBu_r' if signed else 'viridis',
                       vmin=-vmax if signed else 0,vmax=vmax,interpolation='nearest')
        ax.set_title(k,fontsize=11,loc='left')
        ax.tick_params(labelsize=8)
    fig.colorbar(im,cax=fig.add_axes((.91,.17,.015,.62)),label=units)
    fig.suptitle(title,fontsize=14)
    finish(fig,path,src)


def histories(runs,scores,out):
    for name,keys in [('loads',['drag','lift','moment']),('components',['pressure_drag','viscous_drag',
                       'pressure_lift','viscous_lift']),('probes',['uy035','uy050','uy070'])]:
        fig,axes = plt.subplots(len(keys),2,figsize=(12,2.4*len(keys)+.75),squeeze=False)
        for row,key in zip(axes,keys):
            for ax,start in zip(row,[0.,6.]):
                for job,c in zip(ORDER,COLORS):
                    series = runs[job]
                    data = series.dense if start and key in series.dense[0] else series.samples
                    data = [r for r in data if r['time']>=start]
                    ax.plot([r['time'] for r in data],[r[key] for r in data],lw=1.35,color=c,
                            linestyle='--' if 'H1' in job else '-',label=job)
                ax.grid(alpha=.2)
                ax.tick_params(labelsize=8)
                ax.set_ylabel(('uᵧ at x = 0.'+key[-2:]+' m (m/s)') if name=='probes' else key.replace('_',' ')+' (1)')
                ax.set_xlim(start,8)
        axes[0,0].legend(ncol=2,frameon=False,fontsize=8)
        axes[0,0].set_title('Full trajectory')
        axes[0,1].set_title('Late wake')
        for ax in axes[-1]:
            ax.set_xlabel('Time (s)')
        fig.tight_layout(rect=[0,.04,1,1])
        finish(fig,out/(name+'.png'),'verified.json  ·  native probes and loads   ·   dense late probes and lift components')
    fig,axes = plt.subplots(2,2,figsize=(11,6))
    for ax,(name,(a,b)) in zip(axes.flat,PAIRS.items()):
        score = scores[name]
        for job in (a,b):
            s = runs[job]
            c = COLORS[ORDER.index(job)]
            ax.plot([r['time'] for r in s.dense],[r['lift'] for r in s.dense],c=c,label=job)
            ax.plot([r['time'] for r in s.samples[149:]],[r['lift'] for r in s.samples[149:]],'.',c=c,ms=4)
        ax.set_xlim(6,8)
        ax.axhline(0,lw=.6,color='k')
        ax.legend(frameon=False,fontsize=8)
        ax.set_ylabel('Lift coefficient')
        ax.set_xlabel('Time (s)')
        ax.set_title('Primary offsets (ms)   '+('  '.join(f'{x:+.2f}' for x in score['primary']['offset_ms']) or 'unmatched'),fontsize=10)
    fig.tight_layout(rect=[0,.05,1,1])
    finish(fig,out/'events.png','layout, F, R and refined JSON  ·  points every 40 ms, lines every 1.25 ms')


def contrasts(scores,out):
    fig,axes = plt.subplots(1,3,figsize=(13,4.8))
    y = np.arange(len(OUTPUTS))
    for ax,w in zip(axes,('full','startup','late')):
        for i,(name,(a,b)) in enumerate(PAIRS.items()):
            v = [scores[name]['rms'][w][k]/.015 for k in OUTPUTS]
            ax.scatter(v,y+(i-1.5)*.16,color=COLORS[i],s=20,label=f'{a} − {b}')
        ax.axvline(1,ls='--',color='#8b233c')
        ax.axvline(.2,ls=':',color='#454545')
        ax.set_yticks(y,[k.replace('_',' ').replace('.',' ') for k in OUTPUTS] if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_title(w.capitalize())
        ax.set_xlabel('RMS / 0.015 in native units')
        ax.grid(alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
    fig.tight_layout(rect=[0,.06,1,.91])
    finish(fig,out/'screens.png','convergence_summary.csv   ·   dotted strict, dashed loose   ·   unshifted comparisons')
    fig,ax = plt.subplots(figsize=(10,4))
    labels = ['Lift '+k for k in ['↓ 1','↑ 2','↓ 3','↑ 4']]+['x = 0.35','x = 0.50','x = 0.70']
    for i,(k,(a,b)) in enumerate(PAIRS.items()):
        z = scores[k]
        v = (z['primary']['offset_ms'] or [np.nan]*4)+[z['probes'][key]['lag_ms'] for key in ('uy035','uy050','uy070')]
        ax.scatter(np.arange(7)+(i-1.5)*.12,v,c=COLORS[i],label=f'{a} − {b}')
    ax.set_xticks(range(7),labels)
    ax.axhline(0,color='gray',lw=.6)
    ax.fill_between([-.4,3.4],-12,12,color='#305758',alpha=.09)
    ax.set_ylabel('Signed delay (ms)')
    ax.legend(frameon=False,ncol=2,fontsize=8)
    fig.tight_layout(rect=[0,.08,1,1])
    finish(fig,out/'phase.png','comparison JSON   ·   lift roots ±12 ms band   ·   fixed-gain wake fits 7–7.8 s, x in m')


def costs(rows,archives,out):
    fig,axes = plt.subplots(1,2,figsize=(9,3.6))
    wall,mem = [],[]
    for key in ORDER:
        if key.endswith('H1'):
            row, = [r for r in rows if r['job']==key and r['steps']==6400]
            wall.append(float(row['measured_blocks_s'])/6400)
            mem.append(float(row['peak_KiB'])/1024)
        else:
            rec = archives[key+'-1p25ms']['receipt']
            wall.append((rec['wall_s']-rec['domain_setup_s']-rec['solver_setup_and_static_output_s'])/6400)
            mem.append(rec['peak_rss_kib']/1024)
    for ax,label,values in zip(axes,['Measured s / accepted step','Worker peak RSS (MiB)'],[wall,mem]):
        bars = ax.bar(ORDER,values,color=COLORS)
        ax.bar_label(bars,fmt='%.3g',padding=3)
        ax.set_ylim(0,1.17*max(values))
        ax.set_ylabel(label)
    fig.tight_layout(rect=[0,.09,1,1])
    finish(fig,out/'cost.png','parent receipts and H1 block logs   ·   excludes setup and gaps between versions')
