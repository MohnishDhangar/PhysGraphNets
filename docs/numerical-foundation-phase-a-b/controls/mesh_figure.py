"""Plot actual local subdivision support and the upstream transition from sealed mesh products."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np


def render(work, record, out):
    manifest = json.loads(record.read_text())
    palette = ('#e5ebee','#e69f00','#007c83')
    colors = ListedColormap(palette)
    fig, axes = plt.subplots(2,2,figsize=(12,6.9),gridspec_kw={'width_ratios':[3.25,1]})
    fig.subplots_adjust(top=.83,left=.068,bottom=.16,right=.98,wspace=.22,hspace=.46)
    fig.suptitle('Ellipse in a channel   /   Wake-only subdivision',x=.068,y=.97,
                 ha='left',fontsize=17,weight='bold',color='#162e44')
    fig.text(.068,.90,'H1 parent cells, classified by the actual subdivision map     ·     '
             '32 fixed chords     ·     N1, planned Δt = 1.25 ms',fontsize=10)
    for row,(name,m) in enumerate(sorted(manifest.items())):
        folder = work/name
        for file,key in [('graph.npz','graph_sha256'),('mesh.msh','mesh_sha256'),
                         ('inheritance.npz','map_sha256')]:
            if sha256((folder/file).read_bytes()).hexdigest()!=m[key]:
                raise ValueError('mismatched '+name+' '+file)
        with np.load(folder/'graph.npz',allow_pickle=False) as g:
            vertices,cells = g['vertices'],g['triangles']
        with np.load(folder/'inheritance.npz',allow_pickle=False) as g:
            flags = np.where(g['marked'],2,(g['split_count']>0).astype(int))
            flags = flags[g['parent_cell']]
        wide,detail = axes[row]
        for ax in wide,detail:
            ax.tripcolor(*vertices.T,cells,facecolors=flags,shading='flat',cmap=colors,vmin=0,vmax=2)
            ax.set_aspect('equal')
            ax.set(xlabel='x (m)',ylabel='y (m)')
            ax.tick_params(labelsize=8)
            ax.spines[['top','right']].set_visible(False)
        wide.set(xlim=(.085,1.085),ylim=(.04,.36))
        wide.add_patch(Rectangle((.35,.10),.65,.2,fill=False,ls='--',lw=.98,color='#183347'))
        wide.add_patch(Rectangle((.314,.263),.072,.072,fill=False,lw=1.1,color='#a72b55'))
        wide.set_title(f"{name}   ·   {m['triangles']:,} triangles   ·   {m['transition']} transition cells",
                       loc='left',fontsize=10,weight='bold',color='#16394d')
        detail.set(xlim=(.314,.386),ylim=(.263,.335),xticks=[.32,.35,.38],yticks=[.27,.30,.33])
        detail.set_title('Upstream transition',fontsize=10,weight='bold',color='#a72b55')
        detail.triplot(*vertices.T,cells,lw=.45,color='#193449')
        detail.axvline(.35,color='white',ls='--',lw=.9)
        detail.axhline(.30,color='white',ls='--',lw=.9)
    fig.legend([Patch(color=c) for c in palette],['Untouched','Conforming transition','Selected for h/2'],
               ncol=3,loc='lower left',bbox_to_anchor=(.06,.039),frameon=False,fontsize=10)
    fig.text(.068,.018,'Source   '+record.name+' and matching graph / inheritance arrays     ·     '
             'Dashed box = centroid selection     ·     Rose box = detail',fontsize=8,color='#455d70')
    fig.savefig(out,dpi=160)
    plt.close(fig)


if __name__=='__main__':
    import sys
    render(*map(Path,sys.argv[1:]))
