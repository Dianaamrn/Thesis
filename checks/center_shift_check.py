"""Why does the old OCSVM (Antoine's setting: no scaling, gamma 0.5) catch a TransH rebuild (83%) but not a TransE
rebuild (9%)? Hypothesis: with a kernel of about 1 for every pair, the RBF OCSVM works like a 'distance from the
centre of the reference' detector (a sphere). It then catches a rebuild only if the centre of the feature cloud moves
far compared with the cloud's size. Tested on the full data, Hadamard, Antoine's embedding settings:

  cloud      centre of the reference features (norm of the mean) and size (median distance of a triple to the centre)
  shift      distance between the old centre and the centre of the window after one rebuild, in units of that size
  sphere     a plain sphere detector: outlier = farther from the old centre than 90% of the reference
             -> outlier share of the window before / after the rebuild, next to the OCSVM's share
  agreement  how often the OCSVM and the sphere flag the same triples; correlation of the OCSVM score with the
             distance to the centre on the reference (about -1 = the OCSVM is a sphere detector)

    python checks/center_shift_check.py --models TransE TransH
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

W = 250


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
    win_b_rows = win_rows[1:] + [new_row]

    for model in args.models:
        cfg = make_cfg('full', model)   # Antoine: standardize False, gamma 0.5
        kg = ds.KnowledgeGraph(initial_kg)
        A = ds.generate_embeddings_from_kg(kg, cfg)
        kg, _ = ds.update_knowledge_graph(kg, new_row, {'nodes': set(lookup['nodes']), 'edge_types': set(lookup['edge_types'])})
        B = ds.generate_embeddings_from_kg(kg, cfg)
        Xref = ds.rows_to_features(ref_rows, A, 'hadamard')
        Xwa = ds.rows_to_features(win_rows, A, 'hadamard')
        Xwb = ds.rows_to_features(win_b_rows, B, 'hadamard')

        c = Xref.mean(0)
        dist = lambda X: np.linalg.norm(X - c, axis=1)
        size = np.median(dist(Xref))
        r90 = np.quantile(dist(Xref), 0.90)
        svm, scaler, _ = ds.train_classifier(Xref, cfg)
        f_svm_a, f_svm_b = ds.outlier_flags(svm, scaler, Xwa), ds.outlier_flags(svm, scaler, Xwb)
        f_sph_a, f_sph_b = dist(Xwa) > r90, dist(Xwb) > r90
        score = svm.decision_function(Xref[:5000])
        corr = np.corrcoef(score, dist(Xref[:5000]))[0, 1]
        print(f'\n===== {model} (Antoine setting: standardize {cfg["standardize"]}, gamma {cfg["gamma"]})\n'
              f'cloud before: centre norm {np.linalg.norm(c):.5f} | size (median distance to centre) {size:.5f} '
              f'| centre / size {np.linalg.norm(c) / size:.2f}\n'
              f'window after rebuild: centre norm {np.linalg.norm(Xwb.mean(0)):.5f} | size {np.median(np.linalg.norm(Xwb - Xwb.mean(0), axis=1)):.5f}\n'
              f'shift of the centre (old -> after rebuild) {np.linalg.norm(Xwb.mean(0) - c):.5f} = {np.linalg.norm(Xwb.mean(0) - c) / size:.2f} x size '
              f'| window before rebuild: {np.linalg.norm(Xwa.mean(0) - c) / size:.2f} x size\n'
              f'outlier share  OCSVM: before {f_svm_a.mean():.3f} -> after {f_svm_b.mean():.3f} | '
              f'sphere (90% radius): before {f_sph_a.mean():.3f} -> after {f_sph_b.mean():.3f}\n'
              f'OCSVM and sphere flag the same: before {(f_svm_a == f_sph_a).mean():.3f}, after {(f_svm_b == f_sph_b).mean():.3f} '
              f'| correlation OCSVM score vs distance to centre (reference): {corr:.3f}', flush=True)


if __name__ == '__main__':
    main()
