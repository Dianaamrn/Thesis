"""Writes detector_pipeline/detector_pipeline.ipynb: a separate copy of the pipeline with another drift detector
(3 Dec 2026). The one-class SVM and the ADAZOR test are replaced by two permutation tests on the disease vectors; see
reports/Results 2026-12-03 new detector.md. final_pipeline/ is not changed and nothing here imports it: the loading, graph,
embedding and MRR cells are copies.

    python detector_pipeline/build_notebook.py

Run on the server, once per dataset (from the folder that holds detector_pipeline/, data/ and phase1/):
    NB_DATASET=case1 jupyter nbconvert --to notebook --execute detector_pipeline/detector_pipeline.ipynb \
        --output detector_case1 --output-dir detector_pipeline/executed --ExecutePreprocessor.timeout=-1

Environment variables:
    NB_DATASET    case1 | case2 | full          (default case1)
    NB_OUT        output folder                 (default detector_pipeline/output/<dataset>)
    NB_UPDATE_SCEN scenarios of the runs that re-embed (default real,dates; also triples, kept, renamed)
    NB_CLONES     1 = control: the renamed diseases are in the hierarchy, next to the originals (cases, with the hierarchy)
    NB_HIERARCHY  1 = add the 'Disease - subclassof - Disease' edges of the full file to the starting graph
                  (default: 1 on the cases, whose files lack them; 0 on full, which has them)
    NB_UPDATES    comma list of fixed,alarm,batch: when the graph is embedded again (default fixed,alarm)
    NB_SEEDS      comma list of training seeds  (default 42,43,44)
    NB_MODELS     comma list of models          (default all five)
    NB_JOBS       parallel processes for the runs without re-embedding (default 4; 1 on Windows)
Every training and every run is saved and skipped when its result exists.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = []


def md(text):
    CELLS.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')})


def code(text):
    CELLS.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': text.strip('\n')})


md(r"""
# Drift detection on a knowledge-graph stream with two permutation tests

A copy of the final pipeline with a different detector. The stream, the starting graph, the embedding models, the window
(250), the batches (20) and the rule after an alarm (keep 25, refill 225 untested) are the same. The one-class SVM and
the outlier share are gone.

**Detector.** Once per batch, the diseases of the reference (250 triples) and of the window (the last 250 triples) are
compared by the maximum mean discrepancy (MMD) of their vectors. An alarm needs **both** tests at or below alpha = 0.001:

| Test | Null distribution | What it rules out |
|---|---|---|
| disease shuffle | shuffle which vector belongs to which disease | new diseases that lie where the old ones lie |
| date shuffle | deal whole dates out to the two samples again | a burst: many triples of one date about few topics |

**What the detector does not see:** a change of the genes or miRNAs alone; a single new disease.

| Part | What |
|---|---|
| 0 | Settings |
| 1 | Functions |
| 2 | Data |
| 3 | First embedding: learning rate and epochs (validation MRR), training |
| 4 | Runs: real order, controls without a change, control with random vectors, inserted change (full data) |
| 5 | Results |
| 6 | The p-values along the stream and the diseases behind the alarms |
""")

md(r"""
# Part 0 — Settings

Every parameter of the pipeline in one place.
""")
code(r"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import re, sys, json, time, math, pickle, warnings, logging, multiprocessing
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

warnings.filterwarnings('ignore'); logging.getLogger('pykeen').setLevel(logging.ERROR)
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)
ROOT = Path.cwd()
while not (ROOT / 'detector_pipeline').exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
show = display if 'display' in dir() else (lambda x: print(x.to_string() if hasattr(x, 'to_string') else x))

DATASET = os.environ.get('NB_DATASET', 'case1')
DATA_DIR = ROOT / 'data'
OUT = Path(os.environ.get('NB_OUT', ROOT / 'detector_pipeline' / 'output' / DATASET)); OUT.mkdir(parents=True, exist_ok=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
GENE_DISEASE = 'Gene - causes_or_contributes_to_condition - Disease'
MIRNA_DISEASE = 'miRNA - causes_or_contributes_to_condition - Disease'
DATASETS = {
    'case1': {'file': 'filtered_drifting_edgesCASE1.tsv', 'cutoff': 2002, 'type': GENE_DISEASE, 'switch_year': 2005},
    'case2': {'file': 'filtered_drifting_edgesCASE2.tsv', 'cutoff': 2018, 'type': MIRNA_DISEASE, 'switch_year': 2022},
    'full':  {'file': 'drifting_edges_timestamp.tsv',     'cutoff': 2010, 'type': GENE_DISEASE, 'switch_year': None},
}
D = DATASETS[DATASET]
HIERARCHY = os.environ.get('NB_HIERARCHY', '0' if DATASET == 'full' else '1') == '1'
HIERARCHY_TYPE = 'Disease - subclassof - Disease'
MODELS = ['TransE', 'TransH', 'DistMult', 'ComplEx', 'RotatE']
if os.environ.get('NB_MODELS'):
    MODELS = [m for m in MODELS if m in os.environ['NB_MODELS'].split(',')]
COMPLEX_MODELS = {'ComplEx', 'RotatE'}                       # 32 complex numbers = 64 real numbers
SEEDS = [int(x) for x in os.environ.get('NB_SEEDS', '42,43,44').split(',')]
UPDATES = os.environ.get('NB_UPDATES', 'fixed,alarm').split(',')
JOBS = int(os.environ.get('NB_JOBS', 4)) if sys.platform != 'win32' else 1
S = {'real_dim': 64, 'batch_size': 2048, 'seed': 42, 'window': 250, 'keep': 25, 'batch': 20,
     'alpha': 0.001, 'perms': 1999, 'perms_first': 399, 'warm_epochs': 1}
MRR = {'learning_rates': [0.001, 0.01, 0.05], 'max_epochs': 100, 'every': 10, 'patience': 2, 'min_gain': 0.01,
       'eval_sample': 2000, 'split': [0.96, 0.02, 0.02]}
CONTROLS = {'date_orders': 5, 'triple_orders': 3, 'random_matrices': 20, 'inserted': 10}
print(json.dumps({'dataset': DATASET, 'data': D, 'hierarchy added': HIERARCHY, 'models': MODELS, 'seeds': SEEDS,
                  'updates': UPDATES, 'settings': S, 'controls': CONTROLS, 'device': DEVICE}, indent=1))
""")

md(r"""
# Part 1 — Functions

The next three cells are copies from the final pipeline. First: reading a file and sorting it in time.
""")
code(r"""
def load_triples(path):
    df = pd.read_csv(path, sep='\t')
    rel = 'edge_type' if 'edge_type' in df.columns else 'predicate'
    df = df.rename(columns={rel: 'edge_type'})
    df['row_number'] = np.arange(1, len(df) + 1)
    df['timestamp'] = df['timestamp'].fillna('').astype(str)
    if 'type' not in df.columns:
        df['type'] = ''
    year = pd.to_numeric(df['year'], errors='coerce') if 'year' in df.columns else pd.Series(np.nan, index=df.index)
    ts_year = pd.to_numeric(df['timestamp'].str.extract(r'(\d{4})', expand=False), errors='coerce')
    df['event_year'] = year.fillna(ts_year)
    numeric_ts = pd.to_numeric(df['timestamp'].where(df['timestamp'].ne(''), '0'), errors='coerce').fillna(0)
    df = df.assign(_undated=df['timestamp'].eq(''), _ts=numeric_ts).sort_values(
        ['_undated', 'event_year', '_ts', 'row_number'], ascending=[False, True, True, True], kind='stable')
    df = df.drop(columns=['_undated', '_ts']).reset_index(drop=True)
    df['stream_position'] = np.arange(1, len(df) + 1)
    return df
""")
md(r"""
The next cell splits the data into the starting graph and the stream, and keeps the graph that grows with the stream.
""")
code(r"""
def split_graph(df, cutoff, target_type):
    known = df['event_year'].isna() | (df['event_year'] <= cutoff)
    start, future = df[known].reset_index(drop=True), df[~known].reset_index(drop=True)
    monitored_before = start[start['type'].eq(target_type)].reset_index(drop=True)
    stream = future[future['type'].eq(target_type)].reset_index(drop=True)
    lookup = {'nodes': set(start['subject']) | set(start['object']), 'relations': set(start['edge_type'])}
    return start, monitored_before, stream, lookup


def is_new(row, lookup):
    # A triple is new if its subject, its object or its relation is not in the graph yet (each part on its own).
    return (row['subject'] not in lookup['nodes'] or row['object'] not in lookup['nodes']
            or row['edge_type'] not in lookup['relations'])


class KnowledgeGraph:
    def __init__(self, start_df):
        self.base = start_df[['subject', 'edge_type', 'object']].dropna().astype(str).to_numpy(dtype=object)
        self.added = []

    def add(self, row, lookup):
        values = (row['subject'], row['edge_type'], row['object'])
        if not any(v is None or (isinstance(v, float) and math.isnan(v)) for v in values):
            self.added.append(tuple(str(v) for v in values))
        lookup['nodes'].update([row['subject'], row['object']]); lookup['relations'].add(row['edge_type'])

    def __len__(self):
        return len(self.base) + len(self.added)

    def triples(self):
        return np.vstack([self.base, np.asarray(self.added, dtype=object)]) if self.added else self.base
""")
md(r"""
The next cell trains a PyKEEN model, either from scratch or continuing from earlier vectors (warm start).
""")
code(r"""
class Embedding:
    def __init__(self, entity_index, entity_matrix, relation_index, relation_matrix, kg_rows, seconds, raw):
        self.entity_index, self.entity_matrix = entity_index, entity_matrix
        self.relation_index, self.relation_matrix = relation_index, relation_matrix
        self.kg_rows, self.seconds, self.raw = kg_rows, seconds, raw


def unit_rows(m):
    m = np.asarray(m, dtype=np.float64); n = np.linalg.norm(m, axis=1, keepdims=True); n[n == 0] = 1.0
    return m / n


def to_numpy(representations):
    rep = representations
    if not hasattr(rep, '_embeddings') and hasattr(rep, '__getitem__'):
        rep = rep[0]
    with torch.no_grad():
        x = rep(indices=None)
    if torch.is_complex(x):
        x = torch.cat([x.real, x.imag], dim=-1)          # complex -> [real, imaginary]
    return x.reshape(x.shape[0], -1).detach().cpu().numpy().astype(np.float64)


def model_weights(model, tf):
    tables = lambda reps: [r._embeddings.weight.detach().cpu().numpy().copy() for r in reps]
    return {'entity_labels': sorted(tf.entity_to_id, key=tf.entity_to_id.get),
            'relation_labels': sorted(tf.relation_to_id, key=tf.relation_to_id.get),
            'entity': tables(model.entity_representations), 'relation': tables(model.relation_representations)}


def copy_weights(model, tf, raw):
    for reps, labels, new_ids, old_tables in ((model.entity_representations, raw['entity_labels'], tf.entity_to_id, raw['entity']),
                                              (model.relation_representations, raw['relation_labels'], tf.relation_to_id, raw['relation'])):
        old_rows = [i for i, label in enumerate(labels) if label in new_ids]
        new_rows = torch.tensor([new_ids[labels[i]] for i in old_rows], dtype=torch.long)
        for rep, old in zip(reps, old_tables):
            w = rep._embeddings.weight
            with torch.no_grad():
                w.data[new_rows.to(w.device)] = torch.as_tensor(old[old_rows]).to(w.device, w.dtype)


def new_model(name, tf, seed=None):
    import pykeen.models as pm
    dim = S['real_dim'] // 2 if name in COMPLEX_MODELS else S['real_dim']
    return getattr(pm, name)(triples_factory=tf, embedding_dim=dim, random_seed=S['seed'] if seed is None else seed).to(DEVICE)


def train_epochs(model, tf, lr, epochs, loop=None, done=0):
    from pykeen.training import SLCWATrainingLoop
    loop = loop or SLCWATrainingLoop(model=model, triples_factory=tf, optimizer='Adam', optimizer_kwargs={'lr': lr})
    loop.train(triples_factory=tf, num_epochs=done + epochs, batch_size=min(S['batch_size'], max(32, tf.num_triples)),
               continue_training=done > 0, use_tqdm=False, use_tqdm_batch=False, pin_memory=False, num_workers=0)
    return loop


def state_from_model(model, tf, kg_rows, seconds, keep_raw):
    ents = list(tf.entity_to_id); rels = list(tf.relation_to_id)
    em = unit_rows(to_numpy(model.entity_representations)[[tf.entity_to_id[e] for e in ents]])
    rm = unit_rows(to_numpy(model.relation_representations)[[tf.relation_to_id[r] for r in rels]])
    return Embedding({e: i for i, e in enumerate(ents)}, em, {r: i for i, r in enumerate(rels)}, rm,
                     kg_rows, seconds, model_weights(model, tf) if keep_raw else None)


def embed(kg, model_name, lr, epochs, previous=None, warm_epochs=None, warm_lr=None):
    # Cold if previous is None, warm otherwise. Returns an Embedding.
    triples = kg.triples().astype(str)
    from pykeen.triples import TriplesFactory
    t0 = time.time()
    tf = TriplesFactory.from_labeled_triples(triples)
    model = new_model(model_name, tf)
    if previous is not None:
        copy_weights(model, tf, previous.raw)
        model.reset_parameters_ = lambda *a, **k: model      # keep the copied numbers (PyKEEN would re-initialise them)
        train_epochs(model, tf, warm_lr, warm_epochs)
    else:
        train_epochs(model, tf, lr, epochs)
    state = state_from_model(model, tf, len(kg), time.time() - t0, keep_raw=True)
    del model
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return state
""")

md(r"""
**The two tests.** Both compare the weighted means of the disease vectors in the space of an RBF kernel (bandwidth: median
squared distance between the diseases present). `mmd` returns w'Kw, where w is the weight of every disease in the window
minus its weight in the reference. The p-value is the share of shuffles (the observed one included) with a value at least
as large.

* `p_disease`: every distinct disease of a sample counts once; the null shuffles w over the diseases.
* `p_date`: every disease counts once per date; the null gives whole dates to the two samples at random.

To save time a test first uses 399 shuffles and is repeated with 1,999 only if the first p-value is at most 0.01.
""")
code(r"""
def rbf_kernel(X):
    X = X - X.mean(0); X = X / np.where(X.std(0) > 0, X.std(0), 1)
    g = (X ** 2).sum(1); d2 = np.maximum(g[:, None] + g[None] - 2 * X @ X.T, 0)
    return np.exp(-d2 / np.median(d2[np.triu_indices(len(X), 1)]))


def mmd(K, w):                                    # w'Kw for every row of w
    return np.einsum('ij,ij->i', w @ K, w)


def p_disease(a, b, V, rng, perms):
    # a, b: disease numbers of the reference and the window; V: one vector per disease number
    ids = np.unique(np.r_[a, b]); in_a, in_b = np.isin(ids, a).astype(float), np.isin(ids, b).astype(float)
    w = in_b / in_b.sum() - in_a / in_a.sum()
    s = mmd(rbf_kernel(V[ids]), np.vstack([w] + [rng.permutation(w) for _ in range(perms)]))
    return float((s >= s[0] - 1e-12).mean())


def p_date(a, da, b, db, V, rng, perms):
    # da, db: the dates of the triples. One row per date, 1 for every disease of that date.
    ids = np.unique(np.r_[a, b]); parts = []
    for e, d in ((a, da), (b, db)):
        u, g = np.unique(d, return_inverse=True)
        m = np.zeros((len(u), len(ids))); m[g, np.searchsorted(ids, e)] = 1; parts.append(m)
    na = len(parts[0]); M = np.vstack(parts); n = len(M)
    if min(na, n - na) < 4:                       # too few dates to judge a burst
        return 1.0
    lab = np.zeros((perms + 1, n)); lab[0, na:] = 1
    for i in range(1, perms + 1):
        lab[i, rng.permutation(n)[na:]] = 1
    w1, w0 = lab @ M, (1 - lab) @ M
    s = mmd(rbf_kernel(V[ids]), w1 / w1.sum(1, keepdims=True) - w0 / w0.sum(1, keepdims=True))
    return float((s >= s[0] - 1e-12).mean())


def two_step(test):
    p = test(S['perms_first'])
    return test(S['perms']) if p <= 0.01 else p
""")

md(r"""
**The stream.** `rows` starts with the 250 triples of the first reference. Positions are counted from the first triple
after it. `update` says when the graph is embedded again:

* `fixed`: never. All comparisons use the first embedding.
* `alarm`: after every alarm, with the triples seen so far added (warm start, `warm_epochs` epochs): "retrain after a detection".
* `batch`: also after every batch that brings a new subject or disease, as in the final pipeline.

Reference and window are always compared with vectors of the same embedding, so a movement of the whole space between two
embeddings cannot cause an alarm. A disease without a vector is left out of the test and counted (`no_vector`).
""")
code(r"""
def run_stream(rows, emb, update='fixed', start=None, model_name=None, lr=None, seed=0, vectors=None):
    W, KEEP, B = S['window'], S['keep'], S['batch']
    ids, names = pd.factorize(rows['object'].astype(str), sort=True); dates = rows['timestamp'].astype(str).to_numpy()

    def vectors_of(e):
        have = np.array([n in e.entity_index for n in names]); V = np.zeros((len(names), e.entity_matrix.shape[1]))
        V[have] = e.entity_matrix[[e.entity_index[n] for n in names[have]]]
        return V, have

    V, have = (vectors, np.ones(len(names), bool)) if vectors is not None else vectors_of(emb)
    updates, added = 0, 0
    if update != 'fixed':
        recs = rows[['subject', 'edge_type', 'object']].to_dict('records'); kg = KnowledgeGraph(start)
        look = {'nodes': set(start['subject']) | set(start['object']), 'relations': set(start['edge_type'])}

    def add_to_graph(upto):                                   # add the triples up to here; is one of them new?
        nonlocal added
        new = False
        for r in recs[added:upto]:
            new = new or is_new(r, look); kg.add(r, look)
        added = max(added, upto)
        return new

    def embed_again():
        nonlocal emb, updates, V, have
        emb = embed(kg, model_name, lr, None, previous=emb, warm_epochs=S['warm_epochs'], warm_lr=lr)
        updates += 1; V, have = vectors_of(emb)

    history, alarms, t0 = [], [], time.time()
    rng = np.random.default_rng(seed); end = W                # end = where the reference ends
    while end < len(rows):
        hit = None
        for pos in range(end + B, len(rows) + 1, B):
            if update != 'fixed' and add_to_graph(pos) and update == 'batch':
                embed_again()
            r, w = np.arange(end - W, end), np.arange(pos - W, pos)
            r, w = r[have[ids[r]]], w[have[ids[w]]]
            p1 = p2 = 1.0
            if min(len(r), len(w)) >= W // 2:                 # at least half of both samples must have vectors
                p1 = two_step(lambda k: p_disease(ids[r], ids[w], V, rng, k))
                p2 = two_step(lambda k: p_date(ids[r], dates[r], ids[w], dates[w], V, rng, k))
            alarm = p1 <= S['alpha'] and p2 <= S['alpha']
            history.append({'position': pos - W, 'timestamp': dates[pos - 1], 'p_disease': p1, 'p_date': p2,
                            'no_vector': int(W - len(w)), 'alarm': alarm})
            if alarm:
                hit = pos; break
        if hit is None:
            break
        alarms.append(hit - W); end = hit + W - KEEP          # keep 25, refill 225 untested: the new reference
        if update != 'fixed' and end < len(rows):
            add_to_graph(end); embed_again()
    return {'alarms': alarms, 'history': pd.DataFrame(history), 'updates': updates, 'minutes': round((time.time() - t0) / 60, 2)}
""")

md(r"""
# Part 2 — Data

The next cell builds the starting graph (everything up to the cutoff plus the undated triples), adds the disease hierarchy on
the cases, and shows how many diseases of the stream have a vector from the start.
""")
code(r"""
df = load_triples(DATA_DIR / D['file'])
start, monitored_before, stream, lookup = split_graph(df, D['cutoff'], D['type'])
added_edges = 0
if HIERARCHY:
    f = load_triples(DATA_DIR / DATASETS['full']['file'])
    h = f[f['type'].eq(HIERARCHY_TYPE)]; h = h[~(h['event_year'] > D['cutoff'])]
    start = pd.concat([start, h], ignore_index=True); added_edges = len(h); del f
ROWS = pd.concat([monitored_before.iloc[-S['window']:], stream], ignore_index=True)     # first reference + stream
SWITCH = int((stream['event_year'] < D['switch_year']).sum()) if D['switch_year'] else None    # stream triples before the change
CLONES = HIERARCHY and bool(SWITCH) and os.environ.get('NB_CLONES', '0') == '1'
if CLONES:    # control: each disease before the change gets a copy '<id>__renamed' with the same parents and no other triples
    pre = set(ROWS['object'].astype(str).iloc[:S['window'] + SWITCH]); c_ = h[h['subject'].astype(str).isin(pre)].copy()
    print('copied diseases', c_['subject'].nunique(), 'of', len(pre), '| copied parent edges', len(c_))
    c_['subject'] = c_['subject'].astype(str) + '__renamed'; start = pd.concat([start, c_], ignore_index=True)
known = set(start['subject']) | set(start['object'])
after = stream['event_year'] >= D['switch_year'] if SWITCH else pd.Series(False, index=stream.index)
cover = lambda q: round(float(q['object'].drop_duplicates().isin(known).mean()), 3) if len(q) else None
show(pd.DataFrame([{'starting graph': len(start), 'hierarchy edges added': added_edges, 'first reference': S['window'],
                    'stream': len(stream), 'stream triples before the change': SWITCH,
                    'diseases before the change with a vector': cover(stream[~after]),
                    'diseases after the change with a vector': cover(stream[after]),
                    'distinct dates in the stream': stream['timestamp'].nunique(),
                    'largest date': int(stream['timestamp'].value_counts().iloc[0])}]).T.rename(columns={0: DATASET}))
""")

md(r"""
# Part 3 — First embedding

The rule of the final pipeline, on this starting graph: split 96 / 2 / 2, learning rates 0.001, 0.01 and 0.05, validation MRR
every 10 epochs, stop after 2 checks without a 1% gain or at 100 epochs, keep the best. On the full data the graph is the same
as in the final pipeline, so its saved results are loaded.
""")
code(r"""
from pykeen.triples import TriplesFactory
from pykeen.evaluation import RankBasedEvaluator

START_KG = KnowledgeGraph(start)
start_triples = START_KG.triples().astype(str)
TF = TriplesFactory.from_labeled_triples(start_triples)
TRAIN, VALID, TESTSET = TF.split(MRR['split'], random_state=S['seed'])
rng = np.random.default_rng(S['seed'])
pick = lambda m, n: m[rng.choice(len(m), n, replace=False)] if len(m) > n else m
VALID_SAMPLE = pick(VALID.mapped_triples, MRR['eval_sample'])
TRAIN_SAMPLE = pick(TRAIN.mapped_triples, MRR['eval_sample'])
KNOWN = [TRAIN.mapped_triples, VALID.mapped_triples, TESTSET.mapped_triples]
EVALUATOR = RankBasedEvaluator(filtered=True)
mrr_of = lambda model, triples, known: float(EVALUATOR.evaluate(model, triples, additional_filter_triples=known, use_tqdm=False, batch_size=256)
                                             .get_metric('both.realistic.inverse_harmonic_mean_rank'))
print(f'starting graph {TF.num_triples} triples, {TF.num_entities} entities; validation sample {len(VALID_SAMPLE)}; '
      f'random-guess MRR {np.log(TF.num_entities) / TF.num_entities:.5f}')
""")
code(r"""
SAVED = ROOT / 'phase1' / 'settings_check'   # phase1/settings_check.py results (same rule, same split; graph without added hierarchy)


def mrr_curve(model_name, lr):
    f = OUT / 'first_embedding' / f'{model_name}__lr{lr:g}.json'
    if f.exists():
        return json.loads(f.read_text())
    saved = SAVED / f'{DATASET}__{model_name}__lr{lr:g}.json'
    if not HIERARCHY and saved.exists():
        r = json.loads(saved.read_text())
        return {'model': model_name, 'lr': lr, 'best_mrr': r['best_mrr'], 'best_epoch': r['best_epoch'],
                'stopped_at': r['stopped_at_epoch'], 'seconds_per_epoch': r['seconds_per_epoch'], 'source': f'loaded: {saved.name}',
                'curve': [{'epoch': c['epoch'], 'validation_mrr': c['mrr']} for c in r['curve']]}
    f.parent.mkdir(parents=True, exist_ok=True)
    model = new_model(model_name, TRAIN); loop, done, curve, best, best_ep, bad = None, 0, [], -1.0, 0, 0
    t0 = time.time()
    while done < MRR['max_epochs']:
        step = min(MRR['every'], MRR['max_epochs'] - done)
        loop = train_epochs(model, TRAIN, lr, step, loop, done); done += step
        m = mrr_of(model, VALID_SAMPLE, KNOWN)
        curve.append({'epoch': done, 'validation_mrr': m})
        if m > best * (1 + MRR['min_gain']):
            best, best_ep, bad = m, done, 0
        else:
            bad += 1
            if bad >= MRR['patience']:
                break
    res = {'model': model_name, 'lr': lr, 'best_mrr': best, 'best_epoch': best_ep, 'stopped_at': done,
           'seconds_per_epoch': (time.time() - t0) / max(done, 1), 'source': 'computed here', 'curve': curve}
    f.write_text(json.dumps(res)); del model
    return res


rows = []
for m in MODELS:
    for lr in MRR['learning_rates']:
        r = mrr_curve(m, lr)
        print(f"{m:9s} lr {lr:<6g} best validation MRR {r['best_mrr']:.4f} at epoch {r['best_epoch']}  ({r.get('source', '')})")
        rows.append(r)
first_table = pd.DataFrame(rows)
CHOSEN = {}
for m, d in first_table.groupby('model', sort=False):
    b = d.sort_values('best_mrr', ascending=False).iloc[0]
    CHOSEN[m] = {'lr': float(b['lr']), 'epochs': int(max(b['best_epoch'], 1))}
pivot = first_table.pivot(index='model', columns='lr', values='best_mrr').round(4)
pivot['chosen lr'] = [CHOSEN[m]['lr'] for m in pivot.index]; pivot['chosen epochs'] = [CHOSEN[m]['epochs'] for m in pivot.index]
show(pivot)
""")
md(r"""
The next cell trains every model on the whole starting graph with the chosen settings, once per training seed.
""")
code(r"""
def first_embedding(model_name, seed):
    f = OUT / 'first_embedding' / f'{model_name}__seed{seed}__state.pkl'
    if f.exists():
        return Embedding(**pickle.loads(f.read_bytes()))
    tf = TriplesFactory.from_labeled_triples(START_KG.triples().astype(str)); t0 = time.time()
    model = new_model(model_name, tf, seed); train_epochs(model, tf, CHOSEN[model_name]['lr'], CHOSEN[model_name]['epochs'])
    e = state_from_model(model, tf, len(START_KG), time.time() - t0, keep_raw=True); del model
    f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(pickle.dumps(vars(e)))
    return e


for m in MODELS:
    for s in SEEDS:
        e = first_embedding(m, s); print(f'{m:9s} seed {s}: {e.entity_matrix.shape[0]} entities, {e.seconds:.0f} s', flush=True)
""")

md(r"""
# Part 4 — Runs

| Scenario | Order of the triples | Meaning of an alarm |
|---|---|---|
| `real` | time order | on the cases: before the change or after it |
| `dates` | first reference and stream pooled, whole dates in random order | false: no lasting change, bursts kept |
| `triples` | first reference as it is, stream triples in random order (the final pipeline's control) | false, except a real difference between reference and stream |
| `topic` (full) | dates in random order: 2,000 non-cancer triples, then 750 cancer triples | after position 1,750: found |
| `no_topic` (full) | the same, then 750 more non-cancer triples | false |

Random vectors: the same runs with a random matrix. An alarm there comes from the names of the diseases, not from meaning.
The runs with `alarm` or `batch` re-embedding do only `real` and `dates`.
""")
code(r"""
def date_order(ts, rng):
    u, g = np.unique(np.asarray(ts, dtype=str), return_inverse=True)
    return np.lexsort((np.arange(len(ts)), rng.permutation(len(u))[g]))


def cancer_flags(objects):                                    # cancer = MONDO descendant of MONDO:0004992
    parents, cur = defaultdict(set), None
    for line in (DATA_DIR / 'mondo.obo').read_text(encoding='utf-8', errors='ignore').splitlines():
        if line.startswith('[Term]'):
            cur = None
        elif line.startswith('id: MONDO:'):
            cur = line[4:].strip()
        elif cur and line.startswith('is_a: MONDO:'):
            parents[cur].add(line[6:].split()[0])

    def is_cancer(iri):
        m = re.search(r'MONDO_(\d+)', str(iri)); todo, seen = (['MONDO:' + m.group(1)] if m else []), set()
        while todo:
            x = todo.pop()
            if x not in seen:
                seen.add(x); todo += list(parents.get(x, ()))
        return 'MONDO:0004992' in seen
    return pd.Series(objects).map({o: is_cancer(o) for o in pd.unique(objects)}).to_numpy(bool)


def scenarios():
    n, W, ts = len(ROWS), S['window'], ROWS['timestamp'].to_numpy()
    yield 'real', 0, np.arange(n), SWITCH
    for i in range(CONTROLS['date_orders']):
        yield 'dates', i, date_order(ts, np.random.default_rng(i)), None
    for i in range(1, CONTROLS['triple_orders'] + 1):
        yield 'triples', i, np.r_[np.arange(W), W + np.random.default_rng(i).permutation(n - W)], None
    if DATASET == 'full':
        c = cancer_flags(ROWS['object'].to_numpy()); non, can = np.flatnonzero(~c), np.flatnonzero(c)
        for i in range(CONTROLS['inserted']):
            r = np.random.default_rng(40 + i); a = non[date_order(ts[non], r)]; b = can[date_order(ts[can], r)][:750]
            yield 'no_topic', i, a[:2750], 2000 - W
            yield 'topic', i, np.r_[a[:2000], b], 2000 - W


def renamed_orders():
    # cases only: the stream BEFORE the change, whole dates in random order. 'renamed': from the middle on every disease gets a
    # new name, so it is unknown to the graph although the topic stays the same. 'kept': the same order without new names.
    n, W = S['window'] + SWITCH, S['window']; ts = ROWS['timestamp'].to_numpy()[:n]
    for i in range(10 if CLONES else 3):
        o = date_order(ts, np.random.default_rng(70 + i)); t = ts[o]
        at = W + (n - W) // 2
        while at < n and t[at] == t[at - 1]:
            at += 1
        yield 'kept', i, o, at - W
        yield 'renamed', i, o, at - W


SCEN = list(scenarios())
UPDATE_SCEN = os.environ.get('NB_UPDATE_SCEN', 'real,dates').split(',')      # scenarios of the runs that re-embed
SCEN_U = [x for x in SCEN + (list(renamed_orders()) if SWITCH else []) if x[0] in UPDATE_SCEN]


def one_run(model, seed, update, scen, rep, order, change, matrix=None):
    f = OUT / 'runs' / f'{model}__s{seed}__{update}__{scen}{rep}'
    if (f / 'summary.json').exists():
        return
    rows = ROWS.iloc[order].reset_index(drop=True)
    if scen == 'renamed':
        k = np.arange(len(rows)) >= change + S['window']; rows.loc[k, 'object'] = rows.loc[k, 'object'].astype(str) + '__renamed'
    vectors = None if matrix is None else np.random.default_rng(300 + matrix).normal(size=(rows['object'].nunique(), S['real_dim']))
    emb = None if matrix is not None else first_embedding(model, seed)
    res = run_stream(rows, emb, update, start, model, CHOSEN.get(model, {}).get('lr'), seed=rep, vectors=vectors)
    f.mkdir(parents=True, exist_ok=True); res['history'].to_csv(f / 'history.tsv.gz', sep='\t', index=False)
    a = res['alarms']; q = [x - change for x in a if x > change] if change is not None else []
    (f / 'summary.json').write_text(json.dumps({
        'dataset': DATASET, 'model': model, 'seed': seed, 'update': update, 'scenario': scen, 'rep': rep,
        'stream_triples': len(rows) - S['window'], 'change': change, 'alarm_positions': [int(x) for x in a], 'alarms': len(a),
        'before': None if change is None else sum(x <= change for x in a), 'delay': int(min(q)) if q else None,
        'reembeds': res['updates'], 'minutes': res['minutes']}))


JOB_LIST = []
if 'fixed' in UPDATES:
    JOB_LIST += [(m, s, 'fixed', *x) for m in MODELS for s in SEEDS for x in SCEN]
    for x in SCEN:
        JOB_LIST += [('random', i, 'fixed', *x, i) for i in (range(CONTROLS['random_matrices']) if x[0] == 'real' else [x[1]])]
if CLONES:                                                    # only the renaming control and the real order
    JOB_LIST = [(m, s, 'fixed', *x) for m in MODELS for s in SEEDS for x in SCEN_U]


def job(i):
    one_run(*JOB_LIST[i])


t0 = time.time()
if JOBS > 1:                                                  # the child processes share the data of this one (fork)
    with multiprocessing.get_context('fork').Pool(JOBS) as pool:
        pool.map(job, range(len(JOB_LIST)), chunksize=1)
else:
    for i in range(len(JOB_LIST)):
        job(i)
print(f'{len(JOB_LIST)} runs without re-embedding: {(time.time() - t0) / 60:.1f} min', flush=True)
for up in [u for u in UPDATES if u != 'fixed']:
    for m in MODELS:
        for s in SEEDS:
            for x in [x for x in SCEN_U if not (CLONES and x[1] >= 3)]:
                one_run(m, s, up, *x)
        print(f'{up} {m} done: {(time.time() - t0) / 60:.1f} min', flush=True)
""")

md(r"""
# Part 5 — Results

The next cell reads every run. `found 250 / 500` = an alarm within 250 / 500 triples after the change. `delay` = triples from
the change to the first alarm after it (mean over the runs that have one).
""")
code(r"""
R = pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUT / 'runs').glob('*/summary.json'))])
for c in ('change', 'before', 'delay'):
    R[c] = pd.to_numeric(R[c], errors='coerce')
R['group'] = np.where(R['model'].eq('random'), 'random vectors', 'embeddings')
for d_ in (250, 500):
    R[f'found {d_}'] = np.where(R['change'].notna(), (R['delay'] <= d_).astype(float), np.nan)
R.to_csv(OUT / 'all_runs.csv', index=False)
COLS = ['alarms', 'before', 'delay', 'found 250', 'found 500', 'reembeds']
table = R.groupby(['scenario', 'update', 'group'])[COLS].mean().round(2)
table.insert(0, 'runs', R.groupby(['scenario', 'update', 'group']).size())
print('mean over models, seeds and orders'); show(table)
print('real order, mean over the training seeds'); show(R[R.scenario.eq('real')].groupby(['update', 'model'])[COLS].mean().round(2))
print('alarm positions, real order' + (f' (change after {SWITCH})' if SWITCH else ''))
show(R[R.scenario.eq('real') & R.model.ne('random')][['update', 'model', 'seed', 'alarm_positions']].reset_index(drop=True))
""")

md(r"""
# Part 6 — The p-values along the stream

The next cell draws both p-values of the real order for the first training seed (update `fixed`). An alarm (black line) needs
both at or below the dashed line (alpha). The red line is the change. After an alarm 225 triples are not tested.
""")
code(r"""
fig, axes = plt.subplots(len(MODELS), 1, figsize=(12, 1.7 * len(MODELS)), sharex=True, squeeze=False)
for ax, m in zip(axes[:, 0], MODELS):
    f = OUT / 'runs' / f'{m}__s{SEEDS[0]}__fixed__real0' / 'history.tsv.gz'
    if not f.exists():
        continue
    h = pd.read_csv(f, sep='\t')
    ax.semilogy(h['position'], h['p_disease'], '.-', lw=0.8, ms=3, color='#2a78d6', label='disease shuffle')
    ax.semilogy(h['position'], h['p_date'], '.-', lw=0.8, ms=3, color='#eb6834', label='date shuffle')
    ax.axhline(S['alpha'], color='0.4', ls='--', lw=0.8)
    for x in h.loc[h['alarm'], 'position']:
        ax.axvline(x, color='k', lw=1)
    if SWITCH:
        ax.axvline(SWITCH, color='#b4452f', lw=1.2, ls='--')
    ax.set_title(m, fontsize=9, loc='left'); ax.set_ylabel('p-value')
axes[0, 0].legend(fontsize=8, loc='lower right'); axes[-1, 0].set_xlabel('stream triple')
plt.tight_layout(); plt.savefig(OUT / 'p_values.png', dpi=130); plt.show()
""")
md(r"""
The next cell names the most frequent diseases in the window of every alarm (first training seed, update `fixed`), next to
those of the 250 triples before it.
""")
code(r"""
names, cur = {}, None
for line in (DATA_DIR / 'mondo.obo').read_text(encoding='utf-8', errors='ignore').splitlines():
    if line.startswith('id: MONDO:'):
        cur = line[4:].strip()
    elif line.startswith('name: ') and cur:
        names[cur] = line[6:].strip(); cur = None
disease = lambda iri: names.get(str(iri).rsplit('/', 1)[-1].replace('_', ':'), str(iri).rsplit('/', 1)[-1])
top = lambda q: ', '.join(f'{disease(k)} ({v})' for k, v in q['object'].value_counts().head(5).items())
out = []
for _, r in R[R.scenario.eq('real') & R['update'].eq('fixed') & R.seed.eq(SEEDS[0]) & R.model.ne('random')].iterrows():
    for a in r['alarm_positions']:
        e = a + S['window']
        out.append({'model': r['model'], 'alarm at': a, 'year': ROWS['event_year'].iloc[e - 1],
                    'window': top(ROWS.iloc[e - 250:e]), '250 before': top(ROWS.iloc[max(0, e - 500):e - 250])})
pd.set_option('display.max_colwidth', 200); show(pd.DataFrame(out) if out else pd.DataFrame({'alarms': ['none']}))
""")


def main():
    nb = {'cells': CELLS, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                       'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    (HERE / 'detector_pipeline.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote detector_pipeline.ipynb', f'({len(CELLS)} cells)')


if __name__ == '__main__':
    main()
