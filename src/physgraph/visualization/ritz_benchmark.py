"""Accuracy and CPU timing figure from completed benchmark records."""
import matplotlib.pyplot as plt


def accuracy_time(path, summaries, metrics):
    fig,axes = plt.subplots(1,2,figsize=(9,4.6),layout='constrained')
    for ax,scenario,title in zip(axes,('cold','prepared'),('Cold new case','Prepared · changing forcing')):
        for method,label in [('ritz','Raw Ritz'),('fem','Sparse FEM')]:
            cells = [row for row in summaries if row['method']==method and row['scenario']==scenario and row['n'] is not None]
            xs = [1e3*r['mean_workload_median_seconds_per_rhs'] for r in cells]
            key = 'mean_h1' if method=='ritz' else 'comparator_mean_h1'
            ys = [next(m[key] for m in metrics if m['scenario']==scenario and m['level']=='resolution'
                       and m['group']==str(c['n'])) for c in cells]
            ax.plot(xs,ys,'o-',label=label)
            for row,x,y in zip(cells,xs,ys):
                ax.annotate(str(row['n']),(x,y),xytext=(2,4),textcoords='offset points',fontsize=8)
        ax.axhline(.2,color='.4',linestyle='--',label='Mean gate')
        ax.set(title=title,xlabel='CPU ms per field',ylabel='Mean relative FEM H¹ error',xscale='log')
    axes[-1].legend(fontsize=8)
    fig.savefig(path,dpi=175)
    plt.close(fig)
