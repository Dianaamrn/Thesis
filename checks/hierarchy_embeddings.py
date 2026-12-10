"""First embeddings of the CASE1 / CASE2 starting graphs with and without the disease hierarchy (3 Dec 2026).

The CASE files hold no 'Disease - subclassof - Disease' edges (the full file has 44,508 before its cutoff), so no disease of
the new topic is in the starting graph. Here those edges of the full file (undated, or dated up to the CASE cutoff) are added
to the starting graph and the model is trained once, with the Phase 1 settings (64 real dimensions; learning rate and
epochs were chosen on the graph without the hierarchy). No stream triple is used.
    python checks/hierarchy_embeddings.py case2 hierarchy
"""
import os, pickle, sys, time
from pathlib import Path
import pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'phase1'))
import configs, drift_sphere as ds
OUT = Path(os.environ.get('HE_OUT', 'C:/Users/diana/experiments/hierarchy_embeddings_2026-12-03'))
HIER = 'Disease - subclassof - Disease'

if __name__ == '__main__':
    data, variant = sys.argv[1:3]; models = sys.argv[3:] or configs.MODELS
    torch.set_num_threads(3)
    d = configs.DATASETS[data]; t = ds.load_temporal_triples(ROOT / 'data' / d['file'])
    start, _, stream, _ = ds.build_initial_knowledge_graph(t, d['cutoff_year'], d['target_type'])
    if variant == 'hierarchy':
        f = ds.load_temporal_triples(ROOT / 'data' / configs.DATASETS['full']['file']); h = f[f['type'].eq(HIER)]
        print('hierarchy edges', len(h), 'undated', int(h.event_year.isna().sum()), 'dated after cutoff', int((h.event_year > d['cutoff_year']).sum()))
        h = h[~(h.event_year > d['cutoff_year'])]; start = pd.concat([start, h], ignore_index=True)
    ents = set(start.subject) | set(start.object); sw = stream.event_year >= d['switch_year']
    for n, q in (('before', stream[~sw]), ('after', stream[sw])):
        print(f'{data} {variant}: diseases {n} the change with a vector: {q.object.drop_duplicates().isin(ents).mean():.3f}', flush=True)
    for m in models:
        p = OUT / f'{data}_{variant}' / f'{m}.pkl'; p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists(): continue
        cfg = {**configs.training_settings('phase1', data, m), 'model': m, 'embedder': 'pykeen', 'device': 'cuda' if torch.cuda.is_available() else 'cpu', 'embed_update': 'scratch'}
        t0 = time.time(); s = ds.generate_embeddings_from_kg(ds.KnowledgeGraph(start), cfg)
        p.write_bytes(pickle.dumps({k: getattr(s, k) for k in ('entity_index', 'entity_matrix', 'relation_index', 'relation_matrix')}))
        print(time.strftime('%H:%M'), data, variant, m, cfg['epochs'], 'epochs', f'{(time.time()-t0)/60:.1f} min', flush=True)
