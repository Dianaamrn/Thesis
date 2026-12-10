"""Space-movement check: do the warm updates move the embedding space under a fixed detector?

Question. checks/separability_check.py (--vectors stream) found that vectors made at different moments of the
warm-update stream can be told apart even when the topic does not change (comparison B, time only). A possible cause:
every warm update moves the vectors of the entities that were already there, so the one-class SVM fitted on the first
embedding no longer matches vectors made later, although the triples themselves have not changed.

Method. Nothing of the drift pipeline is changed. The script replays the v3 stream (pipeline v3, warm start):
  - first embedding of the starting graph only (Phase 1 settings);
  - reference triples and the no-drift window chosen as in phase1/drift_sphere.run_stream: the monitored triples up to
    the cutoff, the last `window_size` of them form the first window, the rest the reference;
  - one-class SVM fitted ONCE on the reference vectors of the first embedding (RBF, nu, gamma, StandardScaler from
    configs.PRESETS['phase1']), and never refitted;
  - walking the stream, every triple with a new entity triggers a warm update of the whole graph with the v3 warm
    epochs and learning rate (warm_check/<dataset>__chosen.csv, per composition), as in separability_check.py.
After every update the SAME pre-cutoff triples are scored again with the current vectors:
  old_cosine                 mean cosine between each starting-graph entity's current and first vector
  reference_outlier_rate     share of the reference triples the fixed SVM flags (fitted on them: about nu at update 0)
  window_outlier_rate        share of the first-window triples (pre-cutoff, no topic change) the fixed SVM flags
Reading: if the two outlier rates stay near their update-0 values, the updates do not move the space as the detector
sees it. If they rise, the detector flags unchanged triples only because their vectors moved.

Run (repository root):
    python checks/space_movement_check.py --dataset case2 --model TransH --compositions hadamard --device cpu
Output: checks/space_movement/<dataset>__<model>__<composition>.csv (one row per update) and a printed summary.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'phase1'))
sys.path.insert(0, str(ROOT / 'checks'))
import configs  # noqa: E402
import drift_sphere as ds  # noqa: E402
from separability_check import training_cfg, warm_settings  # noqa: E402


def old_cosine(first, current):
    labels = list(first.entity_index)
    a = first.entity_matrix[[first.entity_index[l] for l in labels]]
    b = current.entity_matrix[[current.entity_index[l] for l in labels]]
    return float(np.mean(np.sum(a * b, axis=1)))  # rows are unit length


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dataset', default='case2', choices=['case1', 'case2'])
    ap.add_argument('--model', default='TransH')
    ap.add_argument('--compositions', nargs='+', default=configs.COMPOSITIONS)
    ap.add_argument('--embedder', default='pykeen', choices=['pykeen', 'random'])
    ap.add_argument('--max_updates', type=int, default=None, help='stop after this many updates (smoke test)')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)

    d = configs.DATASETS[a.dataset]
    triples = ds.load_temporal_triples(ROOT / 'data' / d['file'])
    initial_kg, initial_stream, stream, _ = ds.build_initial_knowledge_graph(triples, d['cutoff_year'], d['target_type'])
    preset = configs.PRESETS['phase1']
    det = {k: preset[k] for k in ('nu', 'gamma', 'standardize')}
    seed_window = min(preset['window_size'], len(initial_stream) - 1)
    pre = initial_stream.to_dict('records')
    reference_rows, window_rows = pre[:-seed_window], pre[-seed_window:]
    rows = stream.to_dict('records')
    print(f'{a.dataset} {a.model}: starting graph {len(initial_kg):,} triples, reference {len(reference_rows):,}, '
          f'first window {len(window_rows):,}, stream {len(rows):,}; detector {det}', flush=True)

    out = ROOT / 'checks' / 'space_movement'
    out.mkdir(parents=True, exist_ok=True)
    first = None
    for comp in a.compositions:
        warm = (warm_settings(a.dataset, a.model, comp) if a.embedder == 'pykeen'
                else {'warm_epochs': 1, 'warm_learning_rate': 0.001})
        cfg = training_cfg(a.dataset, a.model, a.embedder, a.device, warm)
        if first is None:
            t0 = time.time()
            first = ds.generate_embeddings_from_kg(ds.KnowledgeGraph(initial_kg), cfg)
            print(f'  first embedding in {time.time() - t0:.0f} s', flush=True)
        ocsvm, scaler, _ = ds.train_classifier(ds.rows_to_features(reference_rows, first, comp), det)

        def measure(state, n_upd, stream_pos):
            return {'dataset': a.dataset, 'model': a.model, 'composition': comp, 'update': n_upd,
                    'stream_triples_added': stream_pos,
                    'warm_epochs': warm['warm_epochs'], 'warm_learning_rate': warm['warm_learning_rate'],
                    'old_cosine': old_cosine(first, state),
                    'reference_outlier_rate': float(ds.outlier_flags(ocsvm, scaler, ds.rows_to_features(reference_rows, state, comp)).mean()),
                    'window_outlier_rate': float(ds.outlier_flags(ocsvm, scaler, ds.rows_to_features(window_rows, state, comp)).mean())}

        records = [measure(first, 0, 0)]
        kg, lookup, state, n_upd, t0 = ds.KnowledgeGraph(initial_kg), ds.build_lookup_sets(initial_kg), first, 0, time.time()
        for pos, row in enumerate(rows, start=1):
            new = ds.triple_has_unseen_elements(row, lookup)
            kg, lookup = ds.update_knowledge_graph(kg, row, lookup)
            if not new:
                continue
            state = ds.generate_embeddings_from_kg(kg, cfg, previous=state)
            n_upd += 1
            records.append(measure(state, n_upd, pos))
            r = records[-1]
            if n_upd % 20 == 0 or n_upd <= 3:
                print(f'  {comp}: update {n_upd:3d}  old cosine {r["old_cosine"]:.4f}  reference outliers '
                      f'{r["reference_outlier_rate"]:.3f}  first-window outliers {r["window_outlier_rate"]:.3f}  '
                      f'({(time.time() - t0) / 60:.0f} min)', flush=True)
            if a.max_updates and n_upd >= a.max_updates:
                break
        t = pd.DataFrame(records)
        name = f'{a.dataset}__{a.model}__{comp}' + ('' if a.embedder == 'pykeen' else f'__{a.embedder}') + '.csv'
        t.to_csv(out / name, index=False)
        print(f'  {comp}: {n_upd} updates in {(time.time() - t0) / 60:.0f} min, saved {out / name}', flush=True)
        print(t.iloc[[0, 1, len(t) // 4, len(t) // 2, 3 * len(t) // 4, len(t) - 1]][
            ['update', 'stream_triples_added', 'old_cosine', 'reference_outlier_rate', 'window_outlier_rate']]
              .round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
