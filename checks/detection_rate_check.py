"""Detection rate vs false-alarm rate of the two detector settings on the known CASE1 change (2005).

CASE1 (Gene-Disease, cutoff 2002; the disease group changes in 2005). One embedding of the whole CASE1 graph
(cutoff KG + every stream triple), Antoine's embedding settings (32 dims, 2 epochs, lr 0.001, seed 42), so every
triple is in the same vector space and re-embedding plays no part. Pools: BEFORE = monitored triples dated before
2005 (initial stream + stream before 2005), AFTER = stream triples from 2005. Per repetition (200):
  fit set      250 random BEFORE triples -> OCSVM; in-sample baseline = its outlier rate on these 250
  held-out     250 other BEFORE triples -> held-out baseline
  control      n other BEFORE triples (no change)            -> false alarm if the Z-test alarms
  change       the n AFTER triples                           -> detection if the Z-test alarms
with n = number of AFTER triples. Settings: Antoine (no scaling, gamma 0.5) and Phase 1 (StandardScaler, gamma 'scale').

    python checks/detection_rate_check.py --models TransE TransH
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'phase1'))
sys.path.insert(0, str(ROOT / 'checks'))
os.environ.setdefault('PYSTOW_HOME', str(ROOT / 'phase1' / '.pystow'))
import drift_sphere as ds  # noqa: E402
from rebuild_movement_check import make_cfg  # noqa: E402

SETTINGS = {'Antoine (no scaling, gamma 0.5)': {'standardize': False, 'gamma': 0.5},
            'Phase 1 (StandardScaler, gamma scale)': {'standardize': True, 'gamma': 'scale'}}
REPS, FIT = 200, 250


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=['TransE', 'TransH'])
    p.add_argument('--change-year', type=int, default=2005)
    args = p.parse_args()
    cfg0 = make_cfg('case1', args.models[0])
    t = ds.load_temporal_triples(ROOT / 'data' / cfg0['data_file'])
    initial_kg, initial_stream, future, lk = ds.build_initial_knowledge_graph(t, cfg0['cutoff_year'], cfg0['target_type'])
    fut = future.reset_index(drop=True)
    after_mask = fut['event_year'] >= args.change_year
    first_after = int(np.argmax(after_mask.to_numpy())) + 1
    before_rows = initial_stream.to_dict('records') + fut[~after_mask].to_dict('records')
    after_rows = fut[after_mask].to_dict('records')
    n = len(after_rows)
    print(f'CASE1: stream {len(fut)} triples, change ({args.change_year}) from stream triple {first_after}; '
          f'BEFORE pool {len(before_rows)}, AFTER {n}; {REPS} repetitions; window n = {n}', flush=True)
    detector, src = ds.make_detector('ztest', cfg0['alpha'], ROOT / 'adazor' / 'src')

    for model in args.models:
        cfg = make_cfg('case1', model)
        kg = ds.KnowledgeGraph(initial_kg)
        lookup = {'nodes': set(lk['nodes']), 'edge_types': set(lk['edge_types'])}
        for r in fut.to_dict('records'):
            kg, lookup = ds.update_knowledge_graph(kg, r, lookup)
        E = ds.generate_embeddings_from_kg(kg, cfg)
        for comp in ('hadamard', 'concatenation'):
            Xb = ds.rows_to_features(before_rows, E, comp)
            Xa = ds.rows_to_features(after_rows, E, comp)
            print(f'\n===== {model}, {comp} (embedding: {cfg["epochs"]} epochs, lr {cfg["learning_rate"]}, dim {cfg["real_dim"]})')
            for name, s in SETTINGS.items():
                rng = np.random.default_rng(0)
                c = {**cfg, **s}
                res = {k: [] for k in ('ins', 'held', 'ctrl', 'chg')}
                al = {k: 0 for k in ('ctrl_ins', 'chg_ins', 'ctrl_held', 'chg_held')}
                for _ in range(REPS):
                    idx = rng.choice(len(Xb), 2 * FIT + n, replace=False)
                    Xf, Xh, Xc = Xb[idx[:FIT]], Xb[idx[FIT:2 * FIT]], Xb[idx[2 * FIT:]]
                    svm, scaler, ff = ds.train_classifier(Xf, c)
                    fh, fc, fa = (ds.outlier_flags(svm, scaler, X) for X in (Xh, Xc, Xa))
                    for k, v in (('ins', ff), ('held', fh), ('ctrl', fc), ('chg', fa)):
                        res[k].append(v.mean())
                    for base, bname in ((ff, 'ins'), (fh, 'held')):
                        detector.reset(base)
                        al[f'ctrl_{bname}'] += bool(detector.detect(list(fc)))
                        detector.reset(base)
                        al[f'chg_{bname}'] += bool(detector.detect(list(fa)))
                m = {k: np.mean(v) for k, v in res.items()}
                print(f'--- {name}\n'
                      f'   mean outlier share: in-sample baseline {m["ins"]:.3f} | held-out baseline {m["held"]:.3f} | '
                      f'control window (before {args.change_year}) {m["ctrl"]:.3f} | change window (from {args.change_year}) {m["chg"]:.3f}\n'
                      f'   held-out baseline:  false alarms {al["ctrl_held"]}/{REPS} | detections {al["chg_held"]}/{REPS}\n'
                      f'   in-sample baseline: false alarms {al["ctrl_ins"]}/{REPS} | detections {al["chg_ins"]}/{REPS}',
                      flush=True)


if __name__ == '__main__':
    main()
