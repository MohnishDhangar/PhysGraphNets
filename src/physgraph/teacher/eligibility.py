"""Quantity-specific eligibility for a discrete source trajectory."""
import csv
from pathlib import Path

from physgraph.experiments.stage3b.seals import publish,read


def transfer_gate(score,labels,output):
    """Apply independent representation and integrity gates to every window."""
    with (score/'qualification.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    history=read(labels/'history.json')
    contract=read(labels/'contract.json')
    if contract['kind']!='query_representation':
        raise ValueError('eligibility requires sealed query representation')
    if any(r['candidate_id']!=contract['trajectory'] or r['comparator_id']!=contract['source_trajectory']
           or r['comparison']!='representation' for r in rows):
        raise ValueError('score does not match the query contract')
    windows={}
    limits={'trace':1e-12,'signed_net_flux':1e-10,'weak_divergence':1e-9}
    for name,lo,hi,count in [('startup',.04,1.,25),('full',.04,8.,200),('late',6.,8.,51)]:
        group=[r['diagnostics'] for r in history if lo-1e-13<=r['diagnostics']['time_s']<=hi+1e-13]
        if len(group)!=count:
            raise ValueError('incomplete qualification window')
        metrics={k:max(abs(x[k]) for x in group) for k in limits}
        integrity=all(metrics[k]<=limit for k,limit in limits.items())
        metrics_rows=[]
        required={'drag','lift','moment'}|{f'{zone}.{kind}' for zone in ('bulk','wake','near_body')
                                          for kind in ('velocity','pressure')}
        targets=[r for r in rows if r['interval']==name and
                 ((r['quantity'].startswith('corrected.') and r['quantity'].removeprefix('corrected.') in required) or r['quantity']=='lift.zero_offset')]
        found={r['quantity'].removeprefix('corrected.') for r in targets}
        if not required<=found:
            raise ValueError('missing field or load score')
        for r in targets:
            q=r['quantity'].removeprefix('corrected.')
            value=float(r['value']) if r['value'] else None
            pair={k:float(r[k])*.4 for k in ('strict','loose')}
            entries={key:integrity and value is not None and value<=limit for key,limit in pair.items()}
            metrics_rows.append(dict(quantity=q,unit=r['unit'],error=value,limits=pair,
                eligible=entries,reason=r['statistic'] if integrity else 'integrity failure'))
        if 'lift.zero_offset' not in found:
            metrics_rows.append(dict(quantity='lift.zero_offset',unit='s',error=None,
                  limits={'strict':.004,'loose':.016},eligible={'strict':False,'loose':False},
                  reason='no observed event to qualify'))
        windows[name]=dict(samples=count,integrity=integrity,metrics=metrics,quantities=metrics_rows)
    result=dict(schema=1,trajectory=contract['trajectory'],source_trajectory=contract['source_trajectory'],
                scope='discrete-source representation',application='UNSET',windows=windows)
    publish(output,result)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for name in ('score','labels','out'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    transfer_gate(args.score,args.labels,args.out)
