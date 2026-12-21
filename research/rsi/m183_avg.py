#!/usr/bin/env python3
"""M183: the averaged-weights arm AVG-287 -- saving the phase-end weights of 276..287 (one full 12-phase schedule cycle) and their plain mean. Pure functions + files.

Brief claude/taisei-rsi-worker-brief-20261222.md, lane A 2. READ-ONLY for the training: the phase child copies the weights it has just written; nothing here is read by a
later phase. Every parameter tensor is averaged alike (policy, skill and value heads, skip layer, and add_in when the base has it); no Adam state is kept or averaged.
Files: <chain dir>/avg/weights_phase<j>.pt = {phase, source_sha256, model, meta}. The name has no 'model_phase' in it on purpose: m175_continue copies it into the chain
dir of a continuation (its rule never copies a model_phase file).
"""
from __future__ import annotations

import hashlib
import pathlib

LO, HI = 276, 287
PHASES = tuple(range(LO, HI + 1))
META = ('input_dim', 'actions', 'skills', 'width', 'policy_type', 'architecture', 'skill_action_mask_version')        # the last one picks the native skill mask in evaluation


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def weights_file(cdir, j):
    return pathlib.Path(cdir) / 'avg' / f'weights_phase{j}.pt'


def save_weights(work, cdir, j):
    """The phase-end model of index j without its Adam state."""
    import torch
    src = pathlib.Path(work) / f'model_phase{j}.pt'
    o = torch.load(src, map_location='cpu', weights_only=False)
    f = weights_file(cdir, j)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'phase': int(j), 'source_sha256': sha256(src), 'model': o['model'], 'meta': {k: o[k] for k in META if k in o}}, f)
    return f


def check_set(objs, phases=PHASES):
    """Exactly the wanted phases, once each, with the same meta data, tensor names (same order), shapes and types, all finite. Fails closed."""
    import torch
    if [o['phase'] for o in objs] != list(phases):
        raise RuntimeError(f'AVG: phases {[o["phase"] for o in objs]}, wanted {list(phases)}')
    a = objs[0]
    for o in objs:
        if o['meta'] != a['meta'] or list(o['model']) != list(a['model']):
            raise RuntimeError(f'AVG: phase {o["phase"]} has another architecture')
        for k, v in o['model'].items():
            if v.shape != a['model'][k].shape or v.dtype != a['model'][k].dtype or not v.dtype.is_floating_point or not bool(torch.isfinite(v).all()):
                raise RuntimeError(f'AVG: phase {o["phase"]}, tensor {k}')


def average(objs, phases=PHASES):
    """The plain mean of every tensor (summed in float64 in phase order, then the tensor's own type), as a checkpoint the evaluation child can load."""
    import torch
    check_set(objs, phases)
    model = {k: (sum(o['model'][k].to(torch.float64) for o in objs) / len(objs)).to(v.dtype) for k, v in objs[0]['model'].items()}
    return dict(objs[0]['meta'], model=model, averaged_phases=list(phases), source_sha256=[o['source_sha256'] for o in objs])


def load_set(cdir, phases=PHASES):
    import torch
    return [torch.load(weights_file(cdir, j), map_location='cpu', weights_only=False) for j in phases]


def same_model(a, b):
    import torch
    return list(a['model']) == list(b['model']) and all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])


def export(cdir, last_model, out):
    """Write AVG-287 of one chain to `out`. The last of the twelve must be the chain's own LAST model (tensor for tensor, and by its sha)."""
    import torch
    objs = load_set(cdir)
    last = torch.load(last_model, map_location='cpu', weights_only=False)
    if objs[-1]['source_sha256'] != sha256(last_model) or not same_model(objs[-1], last):
        raise RuntimeError('AVG: the last saved weights are not the chain\'s last model')
    avg = average(objs)
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(avg, out)
    dist = {k: float(torch.linalg.vector_norm(avg['model'][k].double() - last['model'][k].double())) for k in avg['model']}
    return {'sha256': sha256(out), 'phases': list(PHASES), 'weights_sha256': [sha256(weights_file(cdir, j)) for j in PHASES], 'last_model_sha256': sha256(last_model),
            'distance_to_last': dist, 'tensors': len(dist)}


def gate(cdir, last_model, f, want):
    """True iff the committed average file has the recorded sha and equals the mean computed again from the twelve committed weight files."""
    import torch
    f = pathlib.Path(f)
    if not f.exists() or sha256(f) != want or not all(weights_file(cdir, j).exists() for j in PHASES):
        return False
    objs = load_set(cdir)
    return objs[-1]['source_sha256'] == sha256(last_model) and same_model(average(objs), torch.load(f, map_location='cpu', weights_only=False))
