"""How much does one cold-start rebuild change the vector space, per model, and what does the old OCSVM see?

Antoine's settings (preset 'antoine': 32 dims, 2 epochs, lr 0.001, gamma 0.5, no scaling), Hadamard,
the same functions as phase1/drift_sphere.py. Per model:
  A        embedding of the cutoff KG; the OCSVM is fitted on the reference (initial stream minus the last 250)
  control  the same KG embedded again (same seed): is training repeatable?
  B        the KG plus the first stream triple with a new entity, embedded again from scratch (what a run does)
Reported: outlier share of the window (last 250 initial triples; for B the window moves on by the new triple)
under the OLD OCSVM, and under an OCSVM refitted on the new embedding; how similar the vectors are
(cosine A vs control / B) for entities, for the monitored relation and for the window's feature vectors.

    python checks/rebuild_movement_check.py --dataset full --models TransE TransH
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'phase1'))
os.environ.setdefault('PYSTOW_HOME', str(ROOT / 'phase1' / '.pystow'))
import configs  # noqa: E402
import drift_sphere as ds  # noqa: E402


def make_cfg(dataset, model):
    a = argparse.Namespace(dataset=dataset, model=model, composition='hadamard', preset='antoine', version='v1',
                           retrain_policy='sphere', sphere_k=1.0, retrain_every=None, warm_epochs=None,
                           warm_learning_rate=None, detector='ztest', device='cpu', embedder='pykeen',
                           max_stream=None, no_drift_windows=True, gamma='0.5', standardize='no', cutoff_year=None,
                           real_dim=None, learning_rate=None, epochs=None, batch_size=None, seed=None,
                           window_size=None, nu=None, alpha=None, keep_fraction_after_drift=None)
    return ds.build_config(a)


def cos_rows(X, Y):
    nx, ny = np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1)
    return (X * Y).sum(1) / np.where(nx * ny == 0, 1, nx * ny)


def compare(A, B, entities, relation, rows):
    ea = A.entity_matrix[[A.entity_index[e] for e in entities]]
    eb = B.entity_matrix[[B.entity_index[e] for e in entities]]
    ce = cos_rows(ea, eb)
    cr = float(cos_rows(A.relation_matrix[[A.relation_index[relation]]], B.relation_matrix[[B.relation_index[relation]]])[0])
    fa, fb = ds.rows_to_features(rows, A, 'hadamard'), ds.rows_to_features(rows, B, 'hadamard')
    cf = cos_rows(fa, fb)
    return {'entity_cos_median': np.median(ce), 'relation_cos': cr, 'feature_cos_median': np.median(cf),
            'feature_norm_ratio': np.median(np.linalg.norm(fb, axis=1)) / np.median(np.linalg.norm(fa, axis=1))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='full')
    p.add_argument('--models', nargs='+', default=['TransE', 'TransH'])
    args = p.parse_args()

    cfg0 = make_cfg(args.dataset, args.models[0])
    t = ds.load_temporal_triples(ROOT / 'data' / cfg0['data_file'])
    initial_kg, initial_stream, future, lookup0 = ds.build_initial_knowledge_graph(t, cfg0['cutoff_year'], cfg0['target_type'])
    del t
    rows = initial_stream.to_dict('records')
    W = cfg0['window_size']
    ref_rows, win_rows = rows[:-W], rows[-W:]
    relation = rows[0]['edge_type']
    lookup = {'nodes': set(lookup0['nodes']), 'edge_types': set(lookup0['edge_types'])}
    new_row = next(r for r in future.to_dict('records') if ds.triple_has_unseen_elements(r, lookup))
    win_b = win_rows[1:] + [new_row]
    print(f'{args.dataset}: KG {len(initial_kg)} rows, reference {len(ref_rows)}, window {len(win_rows)}; '
          f'rebuild triggered by file row {new_row["row_number"]}', flush=True)

    for model in args.models:
        cfg = make_cfg(args.dataset, model)
        print(f'\n=== {model}  (epochs {cfg["epochs"]}, lr {cfg["learning_rate"]}, dim {cfg["real_dim"]}, '
              f'gamma {cfg["gamma"]}, standardize {cfg["standardize"]}, seed {cfg["seed"]})', flush=True)
        kg = ds.KnowledgeGraph(initial_kg)
        t0 = time.time(); A = ds.generate_embeddings_from_kg(kg, cfg); print(f'A embedded in {time.time()-t0:.0f}s', flush=True)
        svm, scaler, ref_flags = ds.train_classifier(ds.rows_to_features(ref_rows, A, 'hadamard'), cfg)
        share = lambda st, w, m=svm: float(ds.outlier_flags(m, None, ds.rows_to_features(w, st, 'hadamard')).mean())
        print(f'reference outlier share {ref_flags.mean():.3f} | window, same embedding A: {share(A, win_rows):.3f}')

        C = ds.generate_embeddings_from_kg(kg, cfg)
        ents = sorted({r['subject'] for r in win_rows} | {r['object'] for r in win_rows})
        m = compare(A, C, ents, relation, win_rows)
        print(f'CONTROL (same KG again): window share under old OCSVM {share(C, win_rows):.3f} | '
              + ' | '.join(f'{k} {v:.3f}' for k, v in m.items()), flush=True)

        lk = {'nodes': set(lookup0['nodes']), 'edge_types': set(lookup0['edge_types'])}
        kg, lk = ds.update_knowledge_graph(kg, new_row, lk)
        B = ds.generate_embeddings_from_kg(kg, cfg)
        m = compare(A, B, ents, relation, win_rows)
        svm_b, _, ref_b = ds.train_classifier(ds.rows_to_features(ref_rows, B, 'hadamard'), cfg)
        print(f'REBUILD (+1 triple, from scratch): window share under OLD OCSVM {share(B, win_b):.3f} | '
              f'under an OCSVM refitted on B {share(B, win_b, svm_b):.3f} (its reference {ref_b.mean():.3f})')
        print('   ' + ' | '.join(f'{k} {v:.3f}' for k, v in m.items()), flush=True)
        # Entity numbering: how many entities change position when the new entity is added?
        moved = sum(A.entity_index[e] != B.entity_index[e] for e in A.entity_index)
        print(f'   entities whose index changed: {moved} of {len(A.entity_index)}', flush=True)


if __name__ == '__main__':
    main()
