"""Verify Round 3 evidence and export independently reviewable rows."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from physgraph.experiments.pignn_holdout import assess_rows
from physgraph.experiments.pignn_round3_integrity import checksum


RUNS = (
    'ceiling_L0', 'ceiling_L2', 'mixture_L0_10', 'mixture_L0_100',
    'mixture_L2_10', 'mixture_L2_100', 'wider', 'interleaved', 'curriculum',
)


def _csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _cell(metadata, rows, criteria):
    assessed = assess_rows(rows, criteria)
    metrics = assessed['metrics']
    return metadata | {
        'cases':len(rows), 'passed':assessed['passed'],
        'l2_mean': metrics['relative_fem_l2']['mean'], 'l2_max': metrics['relative_fem_l2']['max'],
        'h1_mean': metrics['relative_fem_h1']['mean'], 'h1_max': metrics['relative_fem_h1']['max'],
        'dirichlet_max': metrics['max_dirichlet_error']['max'],
        'worst_h1_identity':max(rows,key=lambda x:x['relative_fem_h1'])['identity'],
    }


def export_round3(run_directory, output, checksums):
    """Fail if sealed run manifests, supporting evidence, or checkpoint hashes differ."""
    root, output, checksums = map(Path, (run_directory, output, checksums))
    expected = {}
    for line in checksums.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if checksum(root/name) != digest:
            raise ValueError(f'checksum mismatch: {name}')
        expected[name] = digest

    cells, case_rows, budget_rows = [], [], []
    final_selected = {}
    for name in RUNS:
        relative = f'{name}/manifest.json'
        if relative not in expected:
            raise ValueError(f'unlisted manifest: {relative}')
        document = json.loads((root/relative).read_bytes())
        metrics, criteria = document['metrics'], document['config']['criteria']
        if document['git_dirty'] is not False or metrics['status'] != 'COMPLETE' or metrics['test_evaluated']:
            raise ValueError(f'inconsistent run provenance: {name}')
        if [r['settings']['seed'] for r in metrics['runs']] != [0,1,2]:
            raise ValueError(f'incomplete seed set: {name}')
        for run in metrics['runs']:
            settings = run['settings']
            seed = settings['seed']
            base = dict(run=name,seed=seed,label_class=settings['class'])
            observations = run.get('checkpoints',[])
            reached = {c['epoch'] for c in observations if c['milestone']}
            for target in settings['budgets']:
                budget_rows.append(base | dict(planned_adam_updates=target,reached=target in reached,
                    completed_adam_updates=run.get('completed_epoch'),status=run['status'],reason=run.get('reason'),
                    fit_seconds=run.get('elapsed_seconds'),parameters=run.get('parameters'),
                    run_peak_rss_bytes=metrics['peak_rss_bytes']))
            for observation in observations:
                path = root/name/f'seed_{seed}'/observation['checkpoint']
                if checksum(path) != observation['checkpoint_sha256']:
                    raise ValueError(f'checkpoint checksum mismatch: {path}')
                for stage, rows in observation['rows'].items():
                    metadata = base | dict(epoch=observation['epoch'],planned_milestone=observation['milestone'],
                        checkpoint_selected_epoch=observation['selected_epoch'],stage=stage)
                    by_group = defaultdict(list)
                    for row in rows:
                        # Earlier fit manifests counted all nodal mask entries in free_dofs.
                        descriptor = {key:value for key,value in row.items() if key not in ('specification','free_dofs')}
                        if name in ('wider','curriculum','interleaved'):
                            descriptor['free_dofs'] = row['free_dofs']
                        case_rows.append(metadata | descriptor)
                        for partition,group in (('all','all'),('family',row['family']),('boundary',row['category']),
                                                ('family_boundary',row['family']+' / '+row['category'])):
                            by_group[row['split'],row['resolution'],partition,group].append(row)
                    for (split,n,partition,group), subset in sorted(by_group.items()):
                        result = _cell(metadata | dict(split=split,n=n,partition=partition,group=group),
                                       subset,criteria)
                        cells.append(result)
                        if (observation is observations[-1] and stage == 'selected' and
                            split == 'dev' and partition == 'all'):
                            final_selected[name,seed,n] = result
    comparisons = []
    for candidate, reference in (('mixture_L0_100','mixture_L0_10'),('wider','mixture_L0_10'),
                                 ('curriculum','interleaved')):
        if not all((name,seed,n) in final_selected for name in (candidate,reference)
                   for seed in (0,1,2) for n in (3,7)):
            comparisons.append(dict(candidate=candidate,reference=reference,kill_criterion_met=False,
                                    reason='incomplete three-seed comparison'))
            continue
        scores = {(name,n): np.mean([final_selected[name,seed,n]['h1_mean'] for seed in (0,1,2)])
                  for name in (candidate,reference) for n in (3,7)}
        updates = {row['run']:set() for row in budget_rows}
        for row in budget_rows:
            updates[row['run']].add(row['completed_adam_updates'])
        matched = len(updates[candidate] | updates[reference]) == 1
        drop = 1-scores[candidate,7]/scores[reference,7]
        change = scores[candidate,3]-scores[reference,3]
        comparisons.append(dict(candidate=candidate,reference=reference,matched_updates=matched,
            reference_n3=scores[reference,3],candidate_n3=scores[candidate,3],
            reference_n7=scores[reference,7],candidate_n7=scores[candidate,7],
            reduction_n7=drop,increase_n3=change,kill_criterion_met=bool(matched and drop>=.5 and change<=0)))
    output.mkdir(parents=True)
    _csv(output/'cells.csv',cells)
    _csv(output/'cases.csv',case_rows)
    _csv(output/'budgets.csv',budget_rows)
    _csv(output/'comparisons.csv',comparisons)
    _plot(output,final_selected)
    return comparisons


def _plot(output, selected):
    figure, axes = plt.subplots(1,2,figsize=(10.5,4.4),layout='constrained',sharey=True)
    for axis, names in zip(axes,(('ceiling_L0','ceiling_L2'),
                                 ('mixture_L0_10','mixture_L0_100','wider','interleaved','curriculum'))):
        for name in names:
            n_values = [3,5,7,9]
            if not all((name,seed,n) in selected for seed in (0,1,2) for n in n_values):
                continue
            values = np.array([[selected[name,seed,n]['h1_mean'] for n in n_values] for seed in (0,1,2)])
            line, = axis.plot(n_values,values.mean(0),marker='o',label=name.replace('_',' '))
            axis.fill_between(n_values,values.min(0),values.max(0),color=line.get_color(),alpha=.14)
        axis.axhline(.2,color='black',linestyle='--',linewidth=1,label='Mean gate')
        axis.set(xlabel='Mesh resolution n',xticks=[3,5,7,9])
        axis.legend(fontsize=8)
    axes[0].set(title='Ceiling endpoints',ylabel='Mean relative FEM H¹ seminorm error')
    axes[1].set(title='Diversity and curriculum')
    figure.suptitle('Selected development checkpoints · line = seed mean, band = seed range')
    figure.savefig(output/'development_h1.png',dpi=175)
    plt.close(figure)
