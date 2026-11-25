"""Batched full-cohort losses and bounded Adam / L-BFGS ceiling fits."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from physgraph.experiments.pignn_round3_integrity import checksum
from physgraph.graph.dirichlet_lift import reconstruct_prediction
from physgraph.training.pignn import fit_input_normalization


class GraphBatch:
    """A disjoint mesh batch with per-graph P1 objective normalization."""

    def __init__(self, examples, normal, weights):
        self.examples = examples
        samples = [e.sample for e in examples]
        ops = [s.operator for s in samples]
        lengths = [len(s.nodes) for s in samples]
        ids = torch.arange(len(ops))
        offsets = np.cumsum([0]+lengths)
        self.graph = torch.repeat_interleave(ids, torch.tensor(lengths))
        self.element_graph = torch.repeat_interleave(ids, torch.tensor([len(o.triangles) for o in ops]))
        self.node_slices = [slice(int(a), int(b)) for a,b in zip(offsets[:-1],offsets[1:])]
        mean, scale, edge_mean, edge_scale = normal
        self.nodes = torch.cat([(s.nodes-mean)/scale for s in samples])
        self.edges = torch.cat([(s.edges-edge_mean)/edge_scale for s in samples])
        self.arcs = torch.cat([s.edge_index+int(i) for i,s in zip(offsets,samples)],dim=1)
        self.prescribed = torch.cat([o.prescribed for o in ops])
        self.prescribed_values = torch.cat([o.values for o in ops])
        self.free = ~self.prescribed
        self.lift = torch.cat([sample.lift for sample in samples]) if samples[0].lift is not None else None
        self.tri = torch.cat([o.triangles+int(i) for i,o in zip(offsets,ops)])
        self.matrices = torch.cat([o.matrices for o in ops])
        self.loads = torch.cat([o.loads for o in ops])
        self.edge_load = torch.cat([o.boundary_load for o in ops])
        self.mass = torch.cat([o.mass for o in ops])
        self.case_scale = torch.tensor([o.scale for o in ops],dtype=torch.float64)
        self.mass_factor = torch.tensor([o.mass_factor for o in ops],dtype=torch.float64)
        self.weights = torch.as_tensor(weights,dtype=torch.float64)
        if any(s.target is not None for s in samples):
            self.targets = torch.cat([s.target for s in samples])
            self.areas = torch.tensor(np.concatenate([e.areas for e in examples]))
            self.gradients = torch.tensor(np.concatenate([e.gradients for e in examples]))
            self.reference_integrals = self._p1_integrals(self.targets).clamp_min(1e-24)

    def __call__(self, model):
        if hasattr(model, 'evaluate_batch'):
            return model.evaluate_batch(self)
        field = model(self.nodes,self.edges,self.arcs,self.prescribed,self.prescribed_values,self.graph)
        return reconstruct_prediction(field,self.lift,self.prescribed,self.prescribed_values)

    def _sum(self, values, groups):
        return values.new_zeros(len(self.examples)).index_add(0,groups,values)

    def _p1_integrals(self, field):
        values = field[self.tri]
        mass = self.areas/12*(values.square().sum(1)+values.sum(1).square())
        gradient = self.areas*(values[:,:,None]*self.gradients).sum(1).square().sum(1)
        return torch.stack((self._sum(mass,self.element_graph),self._sum(gradient,self.element_graph)))

    def case_losses(self, field, kind):
        field = torch.where(self.prescribed,self.prescribed_values,field)
        if kind == 'L2':
            return (self._p1_integrals(field-self.targets)/self.reference_integrals).sum(0)
        values = field[self.tri]
        action = torch.einsum('eij,ej->ei',self.matrices,values)
        if kind == 'L0':
            local = ((action-2*self.loads)*values).sum(1)
            return (self._sum(local,self.element_graph)-
                    2*self._sum(self.edge_load*field,self.graph))/self.case_scale
        if kind != 'mass':
            raise ValueError(f'unsupported loss: {kind}')
        residual = torch.zeros_like(field).index_add(0,self.tri.flatten(),(action-self.loads).flatten())-self.edge_load
        return (self._sum(residual[self.free].square()/self.mass[self.free],self.graph[self.free])*
                self.mass_factor/self.case_scale)


def _group_key(example):
    return (example.row['family'],
            'dirichlet' if example.row['category']=='dirichlet' else 'mixed',example.resolution)


def case_weights(examples, match_mixture):
    if not match_mixture:
        return np.full(len(examples),1/len(examples))
    from collections import Counter
    groups = [_group_key(example) for example in examples]
    counts = Counter(groups)
    return np.array([1/(len(counts)*counts[key]) for key in groups])


def batches(examples, normal, weights, maximum=8):
    return [GraphBatch(examples[lo:lo+maximum],normal,weights[lo:lo+maximum])
            for lo in range(0,len(examples),maximum)]


def _measure(model, data, split):
    values = []
    with torch.no_grad():
        for batch in data:
            field = batch(model)
            score = batch.case_losses(field,'mass')
            for index, (example, section) in enumerate(zip(batch.examples,batch.node_slices)):
                row_field = field[section]
                l2,h1 = example.errors(row_field.numpy())
                operator = example.sample.operator
                boundary_error = (row_field[operator.prescribed]-operator.values[operator.prescribed]).abs().max()
                values.append(example.metadata | dict(relative_fem_l2=l2,relative_fem_h1=h1,
                              free_dofs=len(operator.free), max_dirichlet_error=float(boundary_error),
                              split=split,selection_score=score[index].item()))
    return values


def _score(model, data):
    with torch.no_grad():
        values = [batch.case_losses(batch(model),'mass') for batch in data]
    return float(torch.cat(values).mean())


def _backprop(model, data, kind, optimizer):
    optimizer.zero_grad()
    total = 0.
    for batch in data:
        loss = batch.case_losses(batch(model),kind).dot(batch.weights)
        loss.backward()
        total += loss.detach().item()
    if not np.isfinite(total):
        raise FloatingPointError('nonfinite ceiling loss')
    return total


class PolishLimit(Exception):
    pass


def _polish(model, train, dev, kind, closure_cap, deadline):
    candidate = deepcopy(model)
    optimizer = torch.optim.LBFGS(candidate.parameters(),lr=1.,max_iter=4,max_eval=closure_cap,
                                  history_size=10,line_search_fn='strong_wolfe')
    closures = 0

    def closure():
        nonlocal closures
        if closures >= closure_cap or perf_counter() >= deadline:
            raise PolishLimit
        closures += 1
        return _backprop(candidate,train,kind,optimizer)

    before = _score(model,dev)
    try:
        optimizer.step(closure)
    except PolishLimit:
        # LBFGS can be interrupted inside a trial line-search point. Retain the Adam state.
        return None,dict(closures=closures,status='CAPPED',score_before=before)
    score = _score(candidate,dev)
    if not np.isfinite(score):
        return None,dict(closures=closures,status='NONFINITE',score_before=before)
    return candidate,dict(closures=closures,status='COMPLETE',score_before=before,score_after=score)


def fit_ceiling(training, development, settings, make_model, destination, *, normalization_training=None):
    """Use the original checkpoint score, with terminal diagnostics independent of selection."""
    if {e.sample.identity for e in training} & {e.sample.identity for e in development}:
        raise ValueError('development fit has overlapping physical identities')
    kind = settings['class']
    if any(e.sample.target is not None for e in development) or any(
        (e.sample.target is not None) != (kind=='L2') for e in training
    ):
        raise ValueError('unexpected FEM labels for declared training class')
    torch.manual_seed(settings['seed'])
    normal_examples = training if normalization_training is None else normalization_training
    if not {e.sample.identity for e in normal_examples} <= {e.sample.identity for e in training}:
        raise ValueError('normalization reference must be from the training split')
    normal = fit_input_normalization([e.sample for e in normal_examples],'identity_balanced')
    model = make_model(training[0].sample)
    train = batches(training,normal,case_weights(training,settings.get('match_mixture',False)))
    dev = batches(development,normal,np.full(len(development),1/len(development)))
    order = settings.get('resolution_order')
    scheduled = {}
    if order is not None:
        available = {e.resolution for e in training}
        if len(order) != max(settings['budgets']) or set(order) != available:
            raise ValueError('resolution order must cover the declared training resolutions and updates')
        for resolution in sorted(available):
            subset = [e for e in training if e.resolution == resolution]
            weights = case_weights(subset,settings.get('match_mixture',False))
            scheduled[resolution] = batches(subset,normal,weights)
    adam = torch.optim.Adam(model.parameters(),lr=.003,foreach=False)
    destination = Path(destination)
    destination.mkdir(parents=True)
    start = perf_counter()
    deadline = start+settings['seconds']
    reserve = min(8.,settings['seconds']*.18)
    maximum = max(settings['budgets'])
    history, checkpoints, epochs = [], [], 0
    best_epoch, best_score, best_model, best_stage = 0,float('inf'),None,None

    def consider(candidate, epoch, stage):
        nonlocal best_epoch,best_score,best_model,best_stage
        score = _score(candidate,dev)
        if score < best_score:
            best_epoch,best_score,best_stage = epoch,score,stage
            best_model = deepcopy(candidate)
        history.append(dict(epoch=epoch,stage=stage,selection_score=score))

    def observe(epoch, milestone):
        raw = _measure(model,train,'train')+_measure(model,dev,'dev')
        polish, status = _polish(model,train,dev,kind,settings['closures'],deadline)
        if polish is not None:
            consider(polish,epoch,'polish')
        rows = {'adam_terminal':raw,'selected':_measure(best_model,train,'train')+_measure(best_model,dev,'dev')}
        if polish is not None:
            rows['polished_terminal'] = _measure(polish,train,'train')+_measure(polish,dev,'dev')
        path = destination/f'epoch_{epoch}.pt'
        torch.save({'model':best_model.state_dict(),'last_model':model.state_dict(),'adam':adam.state_dict(),
                    'polished_model':None if polish is None else polish.state_dict(),
                    'normalization':normal,'best_epoch':best_epoch,'best_score':best_score,'best_stage':best_stage,
                    'completed_epoch':epoch,'settings':settings,'rng':torch.get_rng_state()},path)
        checkpoints.append(dict(epoch=epoch,milestone=milestone,rows=rows,polish=status,
                                selected_epoch=best_epoch,selected_stage=best_stage,selection_score=best_score,
                                checkpoint=path.name,checkpoint_sha256=checksum(path)))

    for epoch in range(1,maximum+1):
        if epoch > 1 and perf_counter() >= deadline-reserve:
            break
        epoch_train = train if order is None else scheduled[order[epoch-1]]
        value = _backprop(model,epoch_train,kind,adam)
        adam.step()
        epochs = epoch
        if epoch == 1 or epoch%10 == 0 or epoch in settings['budgets']:
            consider(model,epoch,'adam')
            history[-1]['training_loss'] = value
        if epoch in settings['budgets']:
            observe(epoch,True)
    if not checkpoints or checkpoints[-1]['epoch'] != epochs:
        observe(epochs,False)
    return dict(settings=settings,completed_epoch=epochs,elapsed_seconds=perf_counter()-start,
                parameters=sum(p.numel() for p in model.parameters()),checkpoints=checkpoints,history=history,
                status='COMPLETE' if epochs==maximum else 'BUDGET_EXHAUSTED')
