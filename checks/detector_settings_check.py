"""Direct tests of the two detector settings (Antoine: no scaling, gamma 0.5; ours: StandardScaler, gamma 'scale'),
on the full data, Hadamard, Antoine's embedding settings (32 dims, 2 epochs, lr 0.001, seed 42). Per model:

T1 kernel   RBF kernel value between pairs of reference triples (1 = the SVM sees them as identical).
T2 baseline No drift by construction: two disjoint random sets of 250 triples from the reference period
            (before the cutoff). The SVM is fitted on set 1, its outlier rate on set 1 is the in-sample baseline
            (as in the runs), set 2 is the "window". Repeated 200 times: mean rates and how often the ADAZOR Z-test
            alarms. A second baseline is also scored: a held-out set 3 (not used to fit) -> held-out vs window.
T3 rebuild  The SVM fitted on the cutoff embedding; window = last 250 initial triples after one rebuild from scratch
            (first stream triple with a new entity), as in the runs. Outlier share under the old SVM.

    python checks/detector_settings_check.py --models TransE TransH
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'phase1'))
sys.path.insert(0, str(ROOT / 'checks'))
os.environ.setdefault('PYSTOW_HOME', str(ROOT / 'phase1' / '.pystow'))
import drift_sphere as ds  # noqa: E402
from rebuild_movement_check import make_cfg  # noqa: E402

SETTINGS = {'Antoine (no scaling, gamma 0.5)': {'standardize': False, 'gamma': 0.5},
            'ours (StandardScaler, gamma scale)': {'standardize': True, 'gamma': 'scale'}}
REPS, W = 200, 250


def fit(X, cfg, s):
    return ds.train_classifier(X, {**cfg, **s})


def flags(svm, scaler, X):
    return ds.outlier_flags(svm, scaler, X)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=['TransE', 'TransH'])
    args = p.parse_args()
    cfg0 = make_cfg('full', args.models[0])
    t = ds.load_temporal_triples(ROOT / 'data' / cfg0['data_file'])
    initial_kg, initial_stream, future, lk = ds.build_initial_knowledge_graph(t, cfg0['cutoff_year'], cfg0['target_type'])
    del t
    rows = initial_stream.to_dict('records')
    ref_rows, win_rows = rows[:-W], rows[-W:]
    lookup = {'nodes': set(lk['nodes']), 'edge_types': set(lk['edge_types'])}
    new_row = next(r for r in future.to_dict('records') if ds.triple_has_unseen_elements(r, lookup))
    detector, src = ds.make_detector('ztest', cfg0['alpha'], ROOT / 'adazor' / 'src')
    print(f'full: reference period {len(ref_rows)} triples; detector {src} z-test alpha {cfg0["alpha"]}; {REPS} repetitions', flush=True)

    for model in args.models:
        cfg = make_cfg('full', model)
        kg = ds.KnowledgeGraph(initial_kg)
        A = ds.generate_embeddings_from_kg(kg, cfg)
        Xref = ds.rows_to_features(ref_rows, A, 'hadamard')
        kg, _ = ds.update_knowledge_graph(kg, new_row, {'nodes': set(lookup['nodes']), 'edge_types': set(lookup['edge_types'])})
        B = ds.generate_embeddings_from_kg(kg, cfg)
        Xwin_b = ds.rows_to_features(win_rows[1:] + [new_row], B, 'hadamard')
        print(f'\n===== {model}   Hadamard feature values: median |x| {np.median(np.abs(Xref)):.5f}, '
              f'median distance between two triples {np.median(np.linalg.norm(Xref[:500] - Xref[500:1000], axis=1)):.5f}')
        rng = np.random.default_rng(0)
        for name, s in SETTINGS.items():
            # T1
            sub = Xref[rng.choice(len(Xref), 500, replace=False)]
            if s['standardize']:
                from sklearn.preprocessing import StandardScaler
                sub_k, g = StandardScaler().fit_transform(sub), 1.0 / (sub.shape[1] * StandardScaler().fit_transform(sub).var())
            else:
                sub_k, g = sub, s['gamma']
            K = rbf_kernel(sub_k, gamma=g)[np.triu_indices(len(sub_k), 1)]
            # T2
            ins, win, held, alarm_ins, alarm_held = [], [], [], 0, 0
            for _ in range(REPS):
                idx = rng.choice(len(Xref), 3 * W, replace=False)
                X1, X2, X3 = Xref[idx[:W]], Xref[idx[W:2 * W]], Xref[idx[2 * W:]]
                svm, scaler, f1 = fit(X1, cfg, s)
                f2, f3 = flags(svm, scaler, X2), flags(svm, scaler, X3)
                ins.append(f1.mean()); win.append(f2.mean()); held.append(f3.mean())
                detector.reset(f1); alarm_ins += bool(detector.detect(list(f2)))
                detector.reset(f3); alarm_held += bool(detector.detect(list(f2)))
            # T3
            svm, scaler, fr = fit(Xref, cfg, s)
            share_a = flags(svm, scaler, ds.rows_to_features(win_rows, A, 'hadamard')).mean()
            share_b = flags(svm, scaler, Xwin_b).mean()
            print(f'--- {name}\n'
                  f'T1 kernel between two triples: median {np.median(K):.4f}, 5th-95th percentile {np.percentile(K, 5):.4f}-{np.percentile(K, 95):.4f}\n'
                  f'T2 no drift: in-sample baseline {np.mean(ins):.3f} | window (unseen, same period) {np.mean(win):.3f} | '
                  f'held-out baseline {np.mean(held):.3f}\n'
                  f'   Z-test alarms: in-sample baseline {alarm_ins}/{REPS} | held-out baseline {alarm_held}/{REPS}\n'
                  f'T3 rebuild: old SVM on the window, before {share_a:.3f} -> after one rebuild {share_b:.3f} (reference {fr.mean():.3f})',
                  flush=True)


if __name__ == '__main__':
    main()
