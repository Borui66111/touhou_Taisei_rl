#!/usr/bin/env python3
"""QA-21 (audit run 34, MINOR): one DATASET_CARD.json per refit dataset of M168 / M169.

A refit dataset = the replayed rows of OWN-215's committed rollouts, phases 204..215, of one lineage (fit 204..209, held out 210..215).
  48600: M168's gate (evidence/m168_safe_set_20261218/gate/), reused by M169 (its two fits checked by sha256).
  48500, 48700: M169's offline gate (evidence/m169_safe_refit_20261218/offline/<lineage>/).
Cards only: no model, no fit, no gate number and no file that lane A imports is changed. Everything is read from committed files:
the OWN-215 chains (phases.jsonl, steps, skill rows), the replay records, the gate records and the fits' own metadata.
Usage:  python3 research/rsi/qa21_refit_cards.py [--check]   (--check: recompute and compare with the committed cards, write nothing)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
EV = HERE / 'evidence'
M168 = EV / 'm168_safe_set_20261218'
M169 = EV / 'm169_safe_refit_20261218'
CHAIN = 'fanout/results/m165-train-20261217/train-own-{p}/m165_own_of_{p}'
FIT, HOLD = list(range(204, 210)), list(range(210, 216))
SCHEDULE = {0: (3, 3), 1: (5, 1), 2: (4, 3), 3: (3, 4), 4: (6, 1), 5: (2, 3), 6: (3, 3), 7: (5, 2), 8: (4, 4), 9: (2, 4), 10: (6, 1), 11: (4, 3)}  # M165 card
ROLLOUT_SEEDS = {48500: [176000, 176799], 48600: [176800, 177599], 48700: [177600, 178399]}                                          # M165 card
H_FREE = 30
S_DEF = ('S = the moves the wall mask allows AND whose stored time-to-impact input is free for the shield\'s horizon: with v = x[552:570] '
         '(stored as 1 - t/60, 0 = no hit within 60 frames), a move a is free iff v[a] <= 1e-6 or rint(60 * (1 - v[a])) > 30 '
         '(m168_safe_set.safe_set; checked row by row against the shield\'s own pinned decoder tti_shield.predicted_first_hit and against the committed '
         'shield rows of every phase, rows_agree)')
COUNTING = ('a row counts iff the player is alive, S is not empty, and at least one move the wall mask allows is not in S '
            '(otherwise L_safe is constant or undefined). Unsafe share = counting rows whose greedy masked move is not in S.')


def sha(f):
    return hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()


def rows(f):
    with gzip.open(f, 'rt') as h:
        return [json.loads(x) for x in h if x.strip()]


def per_phase(p, replay):
    c = HERE / CHAIN.format(p=p)
    meta = {json.loads(x)['phase']: json.loads(x) for x in (c / 'phases.jsonl').read_text().splitlines() if x.strip()}
    out = {}
    for i in FIT + HOLD:
        m, st, sk = meta[i], rows(c / 'steps' / f'phase{i}.steps.jsonl.gz'), rows(c / 'skill' / f'phase{i}.rows.jsonl.gz')
        stage, diff = SCHEDULE[(i - 180) % 12]
        if m['stage'] != stage or len(st) != m['decisions'] or len(sk) != len(st):
            sys.exit(f'{p} phase {i}: chain disagrees with the schedule or row counts')
        rp = replay['per_phase'][str(i)]
        out[str(i)] = {'split': 'fit' if i in FIT else 'held_out', 'stage': stage, 'difficulty': diff, 'game_seeds': m['game_seeds'], 'torch_seed': m['torch_seed'],
                       'rows': len(st), 'alive_rows': sum(bool(s['alive']) for s in st), 'overridden_rows': sum(bool(r[2]) for r in sk),
                       'steps_file_sha256': sha(c / 'steps' / f'phase{i}.steps.jsonl.gz'), 'replay_digest_mismatches': rp['digest_mismatches'],
                       'replay_inputs_equal': rp['inputs_equal'], 'replay_tti_equal': rp['tti_equal'], 'independent_recompute_mismatches': rp['independent_mismatches'],
                       'replayed_features_sha256': rp['features_sha256'], 'replayed_masks_sha256': rp['masks_sha256']}
    return out, c


def split_sum(pp, split, key):
    return sum(v[key] for v in pp.values() if v['split'] == split)


def fit_meta(f):
    import torch
    z = torch.load(f, map_location='cpu', weights_only=False)
    return {'arm': z['arm'], 'steps': z['steps'], 'fit_rows': z['fit_rows'], 'fit_counting': z['fit_counting'], 'start_sha256': z['start_sha256'], 'sha256': sha(f)}


def card(p):
    if p == 48600:
        gdir, gate = M168 / 'gate', json.loads((M168 / 'gate' / 'gate.json').read_text())
        replay = json.loads((gdir / 'replay.json').read_text())
        held_counting, start = gate['held_out_counting'], gate['start_model_sha256']
        held_unsafe = {a: gate['arms'][a]['unsafe'] for a in ('start', 'ce', 'safe', 'safe_skip')}
        fits = {a: gdir / 'fits' / f'gate_{a}.pt' for a in ('ce', 'safe', 'safe_skip')}
        used_by = ['M168 offline gate (H168 FALSIFIED at the gate, T-20261128-554; arms ce / safe / safe_skip)',
                   'M169: its fits ce and safe_skip are the 48600 refits (checked by sha256; known numbers, so 48600 does not count in M169\'s gate), exported as models/m169_*_of_48600.pt',
                   'M169 CP1 (both arms), M171 arms and M172\'s start through those exported models']
        out = gdir / 'DATASET_CARD.json'
        task = 'M168'
    else:
        gdir, g = M169 / 'offline' / str(p), json.loads((M169 / 'offline' / 'gate.json').read_text())
        replay = json.loads((gdir / 'gate' / 'replay.json').read_text())
        gl = g['per_lineage'][str(p)]
        held_counting, start = gl['counts']['counting'], gl['start_model_sha256']
        held_unsafe = {a: gl['arms'][a]['unsafe'] for a in ('start', 'ce', 'safe_skip')}
        fits = {a: gdir / 'fits' / f'gate_{a}.pt' for a in ('ce', 'safe_skip')}
        used_by = ['M169 offline gate (PASS, pooled with the other unseen lineage)', 'M169 CP1 (both arms), M171 arms and M172\'s start through models/m169_*_of_%d.pt' % p]
        out = gdir / 'DATASET_CARD.json'
        task = 'M169'
    if not replay['ok'] or replay['errors']:
        sys.exit(f'{p}: replay record not ok')
    pp, c = per_phase(p, replay)
    fm = {a: fit_meta(f) for a, f in fits.items()}
    fit_counting = {v['fit_counting'] for v in fm.values()}
    if len(fit_counting) != 1 or any(v['start_sha256'] != start or v['fit_rows'] != split_sum(pp, 'fit', 'rows') for v in fm.values()):
        sys.exit(f'{p}: fits disagree with each other or with the chain')
    models = json.loads((M169 / 'models' / 'models.json').read_text())
    exported = {k: {'file': v['file'], 'sha256': v['sha256'], 'fit_sha256': v['fit_sha256']} for k, v in models.items() if k.startswith(str(p))}
    for k, v in exported.items():
        arm = k.split('_', 1)[1]
        if fm[arm]['sha256'] != v['fit_sha256']:
            sys.exit(f'{p}: exported model {k} is not from this fit')
    return out, {
        'name': f'{task} refit dataset of lineage {p}: replayed OWN-215 rollouts, phases 204..215, with the safe-set labels S (fit 204..209, held out 210..215)',
        'task': task, 'qa_finding': 'QA-21 (audit run 34): card written afterwards from committed files; no number changed',
        'created_by': 'lane B worker', 'generator': 'research/rsi/qa21_refit_cards.py', 'licence': 'project-internal research data',
        'lineage': p,
        'source_chain': {'policy': f'OWN-215 of {p} (M165 ARM: M163\'s recipe from DBT-179, the policy\'s own sampled move executed, the shield only labels)',
                         'chain_dir': f'research/rsi/{CHAIN.format(p=p)}', 'start_model': 'cp1_model_phase215.pt (+ its Adam state)', 'start_model_sha256': start,
                         'm165_dataset_card': 'research/rsi/evidence/m165_own_moves_20261217/train/DATASET_CARD.json', 'phases': FIT + HOLD,
                         'note': 'these are the last 12 phases of OWN-215\'s own training; the refits are supervised continuations of the same policy on its own rollouts'},
        'replay': {'how': 'M165\'s pinned audit child (`m165_own_moves.py restore --audit`), one process per phase; native digest checked on every decision; stored inputs = replayed inputs; '
                          'x[552:570] recomputed independently (swept test) on every row', 'decisions': replay['decisions'], 'library_sha256': replay['library_sha256'],
                   'all_ok': replay['ok'], 'record': str((gdir / 'gate' / 'replay.json' if p != 48600 else gdir / 'replay.json').relative_to(HERE.parents[1]))},
        'per_phase': pp,
        'splits': {s: {'phases': FIT if s == 'fit' else HOLD, 'rows': split_sum(pp, s, 'rows'), 'alive_rows': split_sum(pp, s, 'alive_rows'),
                       'overridden_rows': split_sum(pp, s, 'overridden_rows'),
                       'counting_rows': next(iter(fit_counting)) if s == 'fit' else held_counting} for s in ('fit', 'held_out')},
        'features': 'x = the recipe\'s 570 inputs as stored and replayed (x[552:570] = first-hit frames of the swept projectile test, tti_fork_swept 1cef4bff, + v1 lasers); '
                    'M = the 18-move wall mask; alive from the committed steps',
        'labels': {'movement_Y': 'the recipe\'s stored movement label (v3.1 on Stage 3, v3-m3 on Stages 2/4/5/6), replaced by the shield\'s move wherever the shield would have overridden '
                                 'the played move (M165)', 'safe_set_S': S_DEF, 'horizon_frames': H_FREE, 'counting_row_rule': COUNTING},
        'losses': {'ce': 'the recipe\'s movement label loss alone (draws default_rng([lineage, 168, 0]))',
                   'safe': 'ce + 1.0 x mean over 64 counting rows of -log sum_{a in S} pi(a), pi under the wall mask (draws default_rng([lineage, 168, 1]))',
                   'safe_skip': 'safe + a zero-initialised 18x18 linear layer (no bias) from x[552:570] to the movement logits'},
        'fit': {'updates': 18816, 'lr': 1e-4, 'grad_clip': 0.5, 'adam': 'OWN-215\'s restored', 'fits': fm},
        'held_out_unsafe_share': held_unsafe,
        'exported_models': exported,
        'seeds': {'game_seeds_by_phase': {k: v['game_seeds'] for k, v in pp.items()}, 'rollout_block_of_lineage': ROLLOUT_SEEDS[p],
                  'note': 'training seeds of OWN-215\'s own rollouts; no dev seed (42152-42167), no sealed seed (43000-43099), no evaluation seed'},
        'used_by': used_by,
    }


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument('--check', action='store_true')
    a = a.parse_args(argv)
    bad = 0
    for p in (48600, 48500, 48700):
        out, c = card(p)
        txt = json.dumps(c, indent=1, sort_keys=True) + '\n'
        if a.check:
            same = out.exists() and out.read_text() == txt
            bad += not same
            print(p, 'equal' if same else 'DIFFERS', out.relative_to(HERE.parents[1]))
        else:
            out.write_text(txt)
            s = c['splits']
            print(p, out.relative_to(HERE.parents[1]), {k: {q: v[q] for q in ('rows', 'alive_rows', 'overridden_rows', 'counting_rows')} for k, v in s.items()})
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
