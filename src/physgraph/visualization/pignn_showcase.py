"""Render signed-off manifest data into a development-only scalar PIGNN showcase."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from physgraph.datasets.pignn import build_instance
from physgraph.experiments.pignn_holdout import assess_rows
from physgraph.visualization.pignn_diagnostics import diagnostic_figure


BLUE, ORANGE, TEAL = '#285d89', '#c95b32', '#197f76'


def _table(path, rows):
    if not rows:
        raise ValueError(f'no results for {path.name}')
    with path.open('w', newline='') as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def _dashboard(destination, historical, convergence, diagnostics, hypotheses):
    fig, axes = plt.subplots(2, 2, figsize=(12,8), layout='constrained', facecolor='#fbfaf7')
    fig.suptitle('Scalar PIGNN development validation', x=.02, ha='left', fontsize=23, weight='bold')
    ax = axes[0,0]
    h = np.array([1/item['nx'] for item in convergence])
    for key, color, name in [('relative_l2',BLUE,'L²'),('relative_h1_seminorm',TEAL,'H¹ seminorm')]:
        ax.loglog(h,[item[key] for item in convergence],'o-',color=color,label=name)
    ax.set(title='Independent FEM converges on refinement', xlabel='Mesh spacing', ylabel='Analytical relative error')
    ax.legend()

    ax = axes[0,1]
    pairs = [('mass_residual',BLUE,'Mass residual'),('elementwise_potential',ORANGE,'Potential')]
    for method, color, name in pairs:
        group = [row for row in historical if row['objective']==method]
        values = [np.mean([row['relative_fem_h1'] for row in group if row['resolution']==n]) for n in (3,5,7)]
        ax.plot([3,5,7],values,'o-',color=color,label=name)
    ax.axhline(.20, color='#60656a',ls='--', label='Mean H¹ limit')
    ax.set(title='Historical gradient errors grow with resolution',xlabel='Mesh refinement n',ylabel='Relative FEM H¹',xticks=[3,5,7])
    ax.legend()

    ax = axes[1,0]
    for method, color, name in pairs:
        group = [row for row in historical if row['objective']==method]
        ax.scatter([row['graph_diameter'] for row in group],[row['relative_fem_h1'] for row in group],
                   color=color, alpha=.36,label=name, s=22)
    ax.set(title='Error across graph diameters',xlabel='Graph diameter in edges',ylabel='Relative FEM H¹')
    ax.legend()

    ax = axes[1,1]
    rounds = hypotheses['metrics']['decisions']
    base = [row for row in diagnostics['metrics']['runs'] if row['settings']['name']=='matched_baseline']
    for name, color, subset in [('Baseline',BLUE,base),('Longer Adam',TEAL,
                    [r for r in hypotheses['metrics']['runs'] if r['settings']['name']=='longer']),('Initial scaling',ORANGE,
                    [r for r in hypotheses['metrics']['runs'] if r['settings']['name']=='initial_scale'])]:
        if all('cells' in row for row in subset) and subset:
            x = [3,5,7,9]
            errors = np.array([[r['cells'][str(n)]['metrics']['relative_fem_h1']['mean'] for n in x] for r in subset])
            ax.plot(x,errors.mean(0),'o-',label=name,color=color)
            ax.fill_between(x,errors.min(0),errors.max(0),color=color,alpha=.12)
    ax.axhline(.20,color='#60656a',ls='--')
    ax.set(title=f'New development results across {len(rounds)} hypothesis rounds',xlabel='Mesh refinement n',
           ylabel='Relative FEM H¹',xticks=[3,5,7,9])
    ax.legend()
    for panel in axes.flat:
        panel.grid(alpha=.19)
        panel.spines[['top','right']].set_visible(False)
        title = panel.get_title()
        panel.set_title('', loc='center')
        panel.set_title(title, loc='left', fontsize=11, weight='bold')
    _save(fig, destination/'validation_overview.png')


def render(receipt, output):
    receipt_path = Path(receipt)
    specification = json.loads(receipt_path.read_bytes())
    artifacts = {}
    for name, entry in specification['artifacts'].items():
        path = Path(entry['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'checksum mismatch for {name}: {path}')
        artifacts[name] = path
    destination = Path(output)
    destination.mkdir(parents=True)
    manifests = {name: json.loads(artifacts[name].read_bytes()) for name in ('diagnostics','hypotheses','convergence','controls')}
    diagnostics, hypotheses = manifests['diagnostics'], manifests['hypotheses']
    if diagnostics['config']['pool_sha256'] != hypotheses['config']['pool_sha256']:
        raise ValueError('showcase development pool mismatch')
    historical = diagnostics['metrics']['E3_E4']
    _dashboard(destination,historical,manifests['convergence']['metrics'],diagnostics,hypotheses)
    cell_rows, grouped = [], []
    for stage in (diagnostics, hypotheses):
        for run in stage['metrics']['runs']:
            settings = run['settings']
            prefix = dict(variant=settings['name'],seed=settings['seed'],label_class=settings.get('class','L0'),status=run['status'])
            if 'cells' not in run:
                cell_rows.append(prefix | {'exception':run['exception']})
                continue
            for n, cell in run['cells'].items():
                cell_rows.append(prefix | {'resolution':n,'passed':cell['passed']} |
                                 {f'{metric}_{key}': value[key] for metric,value in cell['metrics'].items()
                                  for key in ('mean','max')})
                dev = [r for r in run['rows'] if r['split']=='dev' and r['resolution']==int(n)]
                for item in ('family','category'):
                    for name in sorted({r[item] for r in dev}):
                        rows = [r for r in dev if r[item]==name]
                        assessment = assess_rows(rows, stage['config']['criteria'])
                        grouped.append(prefix | dict(resolution=n, group=item, name=name, cases=len(rows),
                                                     passed=assessment['passed']) |
                                       {f'{metric}_{key}': value[key] for metric,value in assessment['metrics'].items()
                                        for key in ('mean','max')})
    _table(destination/'seed_resolution.csv',cell_rows)
    _table(destination/'family_and_boundary.csv',grouped)
    _table(destination/'matched_controls.csv',[{k:v for k,v in row.items() if k!='specification'}
                                             for row in manifests['controls']['metrics']['rows']])
    _table(destination/'historical_error_anatomy.csv',
           [{key:row[key] for key in ('objective','seed','family','category','resolution','graph_diameter',
             'relative_fem_l2','relative_fem_h1','low_mode_fraction','high_mode_fraction',
             'neumann_neighbor_rms','interior_rms','distance_rms')} for row in historical])
    for name, detail in specification['atlas'].items():
        _, mesh, _ = build_instance(detail['case'],detail['resolution'])
        with np.load(artifacts[name]) as data:
            residual = data['residual'].copy()
            residual[data['dirichlet_mask']] = 0.
            diagnostic_figure(destination/(name+'.png'),mesh,data['prediction'],data['reference'],residual)
    _ladder(destination, diagnostics)
    (destination/'input_receipt.json').write_bytes(receipt_path.read_bytes())
    return destination


def _ladder(destination, diagnostics):
    runs = [row for row in diagnostics['metrics']['runs']
            if row['settings']['name'] in ('ladder_1','ladder_2','ladder_4','ladder_8','ladder_all')]
    fig, ax = plt.subplots(figsize=(8.4,4.5),layout='constrained',facecolor='#fbfaf7')
    for category, color, label in [('train_rows',BLUE,'Training instances at n=3'),('rows',ORANGE,'Development instances at n=3')]:
        sizes, errors = [], []
        for run in runs:
            samples = [r for r in run.get('snapshots',[]) if r['epoch']==100]
            if samples:
                values = [r['relative_fem_h1'] for r in samples[0][category] if r['resolution']==3]
                sizes.append(run['settings']['instances'])
                errors.append(np.mean(values))
        ax.semilogx(sizes,errors,'o-',color=color,label=label)
    ax.set(title='Fitting ladder after 100 Adam updates',xlabel='Distinct training instances',ylabel='Relative FEM H¹')
    ax.grid(alpha=.2)
    ax.legend()
    _save(fig,destination/'fitting_ladder.png')
