"""Why is the space after one cold-start rebuild unrelated to the old one? Random start or training?

Same training as phase1/drift_sphere.generate_embeddings_from_kg (PyKEEN, seed 42, SLCWA, Adam, Antoine's
settings: 32 dims, 2 epochs, lr 0.001, batch 2048), on the full cutoff KG (KG0) and on KG0 plus the first stream
triple with a new entity (KG1). The entity vectors are saved right after PyKEEN draws the random start (it
re-draws every weight at the start of train()) and after training. Reported (median cosine over entities):
  start KG0 vs start KG1, by entity name      -> does the random start change when one triple is added?
  start KG0 vs start KG1, by row position     -> is it the same random numbers, given to other entities?
  start vs trained (KG0)                      -> how far 2 epochs move a vector from its random start
  trained KG0 vs trained KG1, by entity name  -> the rebuild (as in the runs)

    python checks/rebuild_init_check.py --models TransE TransH
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'phase1'))
os.environ.setdefault('PYSTOW_HOME', str(ROOT / 'phase1' / '.pystow'))
import drift_sphere as ds  # noqa: E402
from rebuild_movement_check import make_cfg, cos_rows  # noqa: E402


def train(kg, cfg):
    import torch
    from pykeen import models as pm
    from pykeen.training import SLCWATrainingLoop
    from pykeen.triples import TriplesFactory
    tf = TriplesFactory.from_labeled_triples(kg.triples().astype(str))
    model = getattr(pm, cfg['model'])(triples_factory=tf, embedding_dim=cfg['real_dim'], random_seed=cfg['seed'])
    labels = sorted(tf.entity_to_id, key=tf.entity_to_id.get)
    snap = {}
    original = model.reset_parameters_

    def reset_and_save(*a, **k):
        out = original(*a, **k)
        snap['start'] = ds._representation_to_numpy(model.entity_representations).copy()
        return out
    model.reset_parameters_ = reset_and_save
    loop = SLCWATrainingLoop(model=model, triples_factory=tf, optimizer='Adam', optimizer_kwargs={'lr': cfg['learning_rate']})
    loop.train(triples_factory=tf, num_epochs=cfg['epochs'], batch_size=min(cfg['batch_size'], max(32, len(kg))),
               use_tqdm=False, use_tqdm_batch=False, pin_memory=False, num_workers=0)
    with torch.no_grad():
        trained = ds._representation_to_numpy(model.entity_representations)
    return labels, snap['start'], trained


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=['TransE', 'TransH'])
    args = p.parse_args()
    cfg0 = make_cfg('full', args.models[0])
    t = ds.load_temporal_triples(ROOT / 'data' / cfg0['data_file'])
    initial_kg, _, future, lk = ds.build_initial_knowledge_graph(t, cfg0['cutoff_year'], cfg0['target_type'])
    del t
    lookup = {'nodes': set(lk['nodes']), 'edge_types': set(lk['edge_types'])}
    new_row = next(r for r in future.to_dict('records') if ds.triple_has_unseen_elements(r, lookup))
    print(f'KG0 {len(initial_kg)} rows; KG1 adds file row {new_row["row_number"]}', flush=True)

    for model in args.models:
        cfg = make_cfg('full', model)
        kg0 = ds.KnowledgeGraph(initial_kg)
        l0, s0, t0 = train(kg0, cfg)
        kg1, _ = ds.update_knowledge_graph(ds.KnowledgeGraph(initial_kg), new_row, dict(lookup, nodes=set(lookup['nodes'])))
        l1, s1, t1 = train(kg1, cfg)
        i1 = {e: i for i, e in enumerate(l1)}
        shared = [e for e in l0 if e in i1]
        idx0 = np.array([i for i, e in enumerate(l0)])
        idx1 = np.array([i1[e] for e in l0])
        n = min(len(l0), len(l1))
        med = lambda x: float(np.median(x))
        print(f'\n=== {model}  ({len(shared)} shared entities, {int((idx0 != idx1).sum())} with a different row)')
        print(f'start KG0 vs start KG1, by entity name:  {med(cos_rows(s0[idx0], s1[idx1])):.3f}')
        print(f'start KG0 vs start KG1, by row position: {med(cos_rows(s0[:n], s1[:n])):.3f}')
        print(f'start vs trained, KG0:                   {med(cos_rows(s0, t0)):.3f}')
        print(f'trained KG0 vs trained KG1, by name:     {med(cos_rows(t0[idx0], t1[idx1])):.3f}', flush=True)
        L = lambda X: med(np.linalg.norm(X, axis=1))
        print(f'vector length: start {L(s0):.4f} -> trained {L(t0):.4f}; '
              f'change per vector (median |trained - start|) {med(np.linalg.norm(t0 - s0, axis=1)):.4f}', flush=True)


if __name__ == '__main__':
    main()
