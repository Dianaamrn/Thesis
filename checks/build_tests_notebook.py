"""Builds and executes code_package/4_checks_and_tests.ipynb: every check and test around the final pipeline in one
notebook. Each section: the question, why, how, the code (the script's own source), and its saved results.

    python checks/build_tests_notebook.py

The code cells define the functions only (the heavy runs were done from the terminal; their saved outputs are loaded
and shown under each section). Executed with jupyter_client (no nbconvert needed).
"""
import json
import queue
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'code_package' / '4_checks_and_tests.ipynb'
CELLS = []


def md(text):
    CELLS.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')})


def code(text):
    CELLS.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': text.strip('\n')})


def script(rel, note):
    """A script's own source, made runnable inside the notebook (paths from ROOT; the terminal entry point not run)."""
    s = (ROOT / rel).read_text(encoding='utf-8')
    s = s.replace("HERE = Path(__file__).resolve().parent", "HERE = ROOT / 'phase1'   # (in the file: the folder of this script)")
    s = s.replace("ROOT = Path(__file__).resolve().parents[1]", "# ROOT = the repository folder (set in the first cell)")
    s = s.replace("ROOT = Path(sys.argv[1])", "# ROOT = the repository folder (set in the first cell)")
    s = s.replace("if __name__ == '__main__':", f"if False:   # in the repository this runs from the terminal: python {rel}")
    code(f'# ===== {rel} =====\n# {note}\n' + s)


# =====================================================================================================
md(r"""
# Checks and tests around the final pipeline

Diana Amirian · 26 November 2026

The pipeline itself is in `1_final_pipeline.ipynb`. This notebook collects every check and test made around it, one
section each: **the question, why it was asked, how it was tested, the code, and the result.**

| § | Check | Question |
|---|---|---|
| 1 | Correctness checks | Does the code do exactly what Antoine's method does? |
| 2 | First embedding | Which learning rate and how many epochs per model? |
| 3 | Warm update (one update) | How many epochs / which learning rate for a warm re-embed? |
| 4 | Separability | Is the topic change present in the embedding vectors at all? |
| 5 | Space movement | Do small warm updates move the space enough to break an unrefitted SVM? |
| 6 | Data profile | What do CASE1, CASE2 and the full data look like, period by period? |
| 7 | SVM statistic alone, full data | Does the outlier share react to a topic change (cancer vs non-cancer)? With PCA? |
| 8 | SVM statistic alone, CASE2 | Does it react to the 2022 change? With PCA? |

The code cells contain each script's own source and only define its functions: the runs themselves were made from
the terminal (command at the top of each script), and their saved outputs are loaded in the cell after the code.
The notebook expects the repository layout (the folders `phase1/`, `checks/`, `results/`, `data/`).
""")
code(r"""
import sys, json
from pathlib import Path
import pandas as pd
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 120)
ROOT = Path.cwd()
while not (ROOT / 'phase1').exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / 'phase1'))
print('repository:', ROOT)
""")

# 1 ---------------------------------------------------------------------------------------------------
md(r"""
## 1. Correctness checks

**Question.** Does the code do exactly what Antoine's method says?
**Why.** Every conclusion depends on the code being his method.
**How.** 47 automatic checks in 7 groups: (1) alarm threshold and agreement with ADAZOR's detector, (2) data sizes and one
monitored type, (3) the stream loop for each rule (window, alarm rule, refill, reference, re-embed positions, graph
growth, refits), (4–5) sphere geometry and compositions, (6) warm start copies the old weights, (7) Antoine's own
settings reproduce his alarms (CPU and GPU).
**Result.** 46 of 47 pass; the failing row is the full data file that was missing on the server (fixed 22 Nov).
""")
script('phase1/checks.py', 'run on the server: python phase1/checks.py (inside run_all.sh)')
code(r"""
checks = pd.read_csv(ROOT / 'results/2026-11-22_server-final/checks/checks.csv')
print(checks['passed'].value_counts().to_string()); checks
""")

# 2 ---------------------------------------------------------------------------------------------------
md(r"""
## 2. First embedding: learning rate and epochs

**Question.** How long, and with which learning rate, should each model be trained?
**Why.** At 10 epochs and learning rate 0.001 ComplEx did not learn (earlier setup); one fixed setting is unfair to some models.
**How.** The starting graph is split 96/2/2 (seed 42). Each model is trained at learning rates 0.001, 0.01, 0.05; every
10 epochs the validation MRR is computed; training stops after 2 checks without a 1% gain, or at 100 epochs. Per model,
the learning rate with the best MRR is kept, with the epoch where it was reached. The final pipeline (Part 3) loads these
saved results (same rule).
**Result.** The table below (one row per dataset and model).
""")
script('phase1/settings_check.py', 'run on the server: python phase1/settings_check.py --dataset <case1|case2|full>')
code(r"""
pd.concat([pd.read_csv(ROOT / f'phase1/settings_check/{d}__chosen.csv') for d in ('case1', 'case2', 'full')])[
    ['dataset', 'model', 'learning_rate', 'epochs', 'mrr', 'times_random', 'mrr_by_learning_rate']]
""")

# 3 ---------------------------------------------------------------------------------------------------
md(r"""
## 3. Warm update: epochs and learning rate (one update)

**Question.** A warm re-embed starts from the previous vectors and trains a few more epochs. How many, at which rate?
**Why.** Too few: new facts are not learned. Too many: the old vectors move, the SVM fitted on them no longer fits, and old
knowledge is overwritten (catastrophic forgetting).
**How.** One window of stream triples is added to the starting graph; the old model is trained 1, 2, 3, 5, 10 epochs at
its learning rate and at one fifth of it (Wewer et al. 2021). Rule fixed before measuring: old-graph validation MRR
≥ 95% of before, and the old SVM's outlier share on the reference rises by at most 0.05; among those, the best MRR on the
added triples, then the fewest epochs. If none passes, the gentlest update is taken and marked. Chosen per model and
composition. (The final pipeline repeats this over 30 updates in a row: `1_final_pipeline.ipynb`, Part 4.)
**Result.** With Hadamard, no setting keeps the coordinates on CASE1; concatenation keeps them for 4 of 5 models.
""")
script('phase1/warm_check.py', 'run on the server: python phase1/warm_check.py --dataset <case1|case2|full>')
code(r"""
pd.concat([pd.read_csv(ROOT / f'results/2026-11-22_server-final/warm_check/{d}__chosen.csv') for d in ('case1', 'case2', 'full')])
""")

# 4 ---------------------------------------------------------------------------------------------------
md(r"""
## 4. Separability: is the change in the vectors?

**Question.** Can the triples before and after the CASE2 change be told apart from their feature vectors at all?
**Why.** If not, no detector on these vectors can find the change; if yes, the detector is the bottleneck.
**How.** Classifier two-sample test (Lopez-Paz & Oquab 2016): logistic regression and a random forest learn to tell two
groups apart; ROC AUC on held-out folds whose triples have genes/miRNAs and diseases unseen in training (0.5 = chance).
Comparisons: A change (before vs after 2022), B time only (two halves before the change), C shuffled labels. Random
vectors as a control. Vectors: one embedding of everything ("best"), and the vectors of the warm-start stream ("stream").
**Result.** The change is in the vectors: AUC TransH 0.93, ComplEx 0.88, RotatE 0.81, TransE 0.75, DistMult 0.57; random
0.62; time only 0.40–0.53; shuffled ≈ 0.50.
""")
script('checks/separability_check.py', 'run on the PC: python checks/separability_check.py --dataset case2 [--vectors stream --models TransH]')
code(r"""
display(pd.read_csv(ROOT / 'checks/separability/case2__table.csv'))
pd.read_csv(ROOT / 'checks/separability/case2__table__stream.csv')
""")

# 5 ---------------------------------------------------------------------------------------------------
md(r"""
## 5. Space movement under warm updates

**Question.** If the SVM is not refitted, do small warm updates make it flag unchanged triples?
**Why.** It explains alarms right after re-embeds in warm-start runs, and why Antoine's sphere rule (which looks for large
jumps) never triggers a refit.
**How.** CASE2, TransH, warm settings of v3: the SVM is fitted once on the first embedding and the same pre-cutoff
triples are re-scored after each of the 212 warm updates of the stream.
**Result.** Reference outlier share Hadamard 0.137 → 0.460 after 1 update → 1.000 from update 20 (old vectors cosine
0.9964); concatenation 0.146 → 0.190 → 1.000 (cosine 0.978).
""")
script('checks/space_movement_check.py', 'run on the PC: python checks/space_movement_check.py')
code(r"""
for comp in ('hadamard', 'concatenation'):
    t = pd.read_csv(ROOT / f'checks/space_movement/case2__TransH__{comp}.csv')
    key = 'update' if 'update' in t.columns else t.columns[0]
    print(comp); display(t[t[key].isin([0, 1, 2, 5, 10, 20, 50, 100, 212])])
""")

# 6 ---------------------------------------------------------------------------------------------------
md(r"""
## 6. Data profile

**Question.** What do the three datasets look like, period by period?
**Why.** Every idea has to fit the data (entities, overlaps, novelty).
**How.** The pipeline's own loader and split; per period: triples, entities, overlap with the reference, entities never seen
before, starting-graph degree, dates, and MONDO disease categories (cancer / infectious). The code below runs the
profile directly (a few minutes: it reads the three data files).
**Result.** CASE2's reference has 226 triples on 20 diseases; after the change no disease is shared with the reference and
every disease is new; the CASE2 miRNAs are all in the starting graph; full stream genes are weakly trained (degree 4 vs 39).
""")
script('checks/data_profile_check.py', 'run: python checks/data_profile_check.py <repository folder>  (prints the profile)')

# 7 ---------------------------------------------------------------------------------------------------
md(r"""
## 7. The SVM statistic alone, full data (with and without PCA)

**Question.** Without re-embedding, refits or resets, does the outlier share react to a topic change?
**Why.** On the full data there is no known change, so its alarms cannot be judged; this tests the detector piece alone.
**How.** The 5 first embeddings saved by the final pipeline; StandardScaler + one-class SVM (ν 0.1, γ 'scale') fitted once on
the reference (22,936 triples). A = 200 random blocks of 250 non-cancer stream triples (no change); B = 200 blocks of
cancer triples (change); C = consecutive blocks in time order. Rule fixed before running (0.1002 = ADAZOR's alarm line):
unstable if more than 5% of A blocks are beyond the line from the A mean; sees the change if at least half of the B blocks
are. Random-vector control. Variants: a PCA step (fitted on the reference) before the SVM with 8, 16, 32 components, and
with the number of components fixed in advance as the smallest keeping 90% of the variance.
**Result.** No PCA: 10 of 10 do not see the change; the held-out baseline is 0.099–0.111 (the SVM generalizes), but every
stream block is far above it (0.20–0.54). PCA: 2 passes (DistMult conc. 8, RotatE conc. 16); 90% variance: 1 (RotatE conc.).
""")
script('checks/full_bench_check.py', 'run on the server: python checks/full_bench_check.py [--pca 8 16 32 | --pca v90] [--embedder random]')
code(r"""
B = ROOT / 'checks/full_bench'
cols = ['model', 'composition', 'pca', 'components', 'baseline_held_out', 'A_mean_noncancer', 'A_p2.5', 'A_p97.5',
        'B_mean_cancer', 'B_minus_A', 'B_share_beyond_line', 'verdict', 'C_spearman_outlier_vs_cancer']
for name, real, ctrl in [('no PCA', 'full_bench_table.csv', 'TEST_random/full_bench_table.csv'),
                         ('PCA 8 / 16 / 32', 'pca/full_bench_table.csv', 'TEST_random/pca/full_bench_table.csv'),
                         ('PCA 90% of the variance', 'pca_v90/full_bench_table.csv', 'TEST_random/pca_v90/full_bench_table.csv')]:
    t = pd.concat([pd.read_csv(B / real), pd.read_csv(B / ctrl).assign(model='RANDOM control')])
    print(name); display(t[[c for c in cols if c in t.columns]])
""")

# 8 ---------------------------------------------------------------------------------------------------
md(r"""
## 8. The SVM statistic alone, CASE2 (with and without PCA)

**Question.** Does the outlier share react to the 2022 change when every triple has a fully trained vector?
**How.** One embedding of the starting graph plus the monitored stream (Phase 1 settings), SVM fitted once on the 226
reference triples; outlier share in blocks of 250 before (4 blocks) vs after (10 blocks) the change; the block containing
the change is left out. Rule fixed before running: unstable if a pre-change block is more than 0.1002 from the pre-change
mean; sees the change if at least half of the post-change blocks are. A pass counts only where the random-vector control
does not pass (after 2022 no disease is shared with the reference, so a detector can react to which entities appear).
**Result.** Random vectors pass with Hadamard (no PCA, PCA 32). Clean passes: DistMult Hadamard PCA 16, RotatE concatenation
PCA 8; with 90% of the variance: TransE concatenation. None of the passing settings passes on the full data too.
""")
script('checks/case2_bench_check.py', 'run on the server: python checks/case2_bench_check.py [--from-features --pca v90] [--embedder random --models TransE]')
code(r"""
B = ROOT / 'checks/case2_bench'
cols = ['model', 'composition', 'pca', 'components', 'baseline_in_sample', 'baseline_held_out', 'pre_mean', 'pre_min',
        'pre_max', 'post_mean', 'post_minus_pre', 'post_share_beyond_line', 'verdict', 'verdict_blocks100']
for name, real, ctrl in [('no PCA and PCA 8 / 16 / 32', 'case2_bench_table.csv', 'control_random/case2_bench_table.csv'),
                         ('PCA 90% of the variance', 'pca_v90/case2_bench_table.csv', 'control_random/pca_v90/case2_bench_table.csv')]:
    t = pd.concat([pd.read_csv(B / real), pd.read_csv(B / ctrl).assign(model='RANDOM control')])
    print(name); display(t[[c for c in cols if c in t.columns]])
""")


# ---------------------------------------------------------------------------------------------------- execute
def execute(cells, cwd):
    from jupyter_client.manager import start_new_kernel
    km, kc = start_new_kernel(kernel_name='python3', cwd=str(cwd))
    n = 0
    try:
        for cell in cells:
            if cell['cell_type'] != 'code':
                continue
            n += 1
            msg_id = kc.execute(cell['source'])
            outputs = []
            while True:
                try:
                    msg = kc.get_iopub_msg(timeout=1800)
                except queue.Empty:
                    raise RuntimeError('cell timed out')
                if msg['parent_header'].get('msg_id') != msg_id:
                    continue
                t, c = msg['msg_type'], msg['content']
                if t == 'status' and c['execution_state'] == 'idle':
                    break
                if t == 'stream':
                    if outputs and outputs[-1].get('output_type') == 'stream' and outputs[-1]['name'] == c['name']:
                        outputs[-1]['text'] += c['text']
                    else:
                        outputs.append({'output_type': 'stream', 'name': c['name'], 'text': c['text']})
                elif t in ('execute_result', 'display_data'):
                    o = {'output_type': t, 'data': c['data'], 'metadata': c.get('metadata', {})}
                    if t == 'execute_result':
                        o['execution_count'] = n
                    outputs.append(o)
                elif t == 'error':
                    outputs.append({'output_type': 'error', 'ename': c['ename'], 'evalue': c['evalue'], 'traceback': c['traceback']})
                    print('ERROR in cell', n, c['ename'], c['evalue'])
            cell['outputs'], cell['execution_count'] = outputs, n
            print('cell', n, 'done', flush=True)
    finally:
        kc.stop_channels(); km.shutdown_kernel(now=True)


if __name__ == '__main__':
    execute(CELLS, ROOT)
    nb = {'cells': CELLS, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                       'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote', OUT)
