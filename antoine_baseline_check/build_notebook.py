"""Writes antoine_baseline_check/antoine_baseline_check.ipynb.

Antoine's own notebook (antoine_with_concat__WITH_OUTPUTS_run_2026-10-26.ipynb, CASE1, TransE, 2 epochs, 32 dimensions,
sphere rule) with ONE change: where the baseline outlier rate of the Z-test is measured. His cells are copied word for
word from his file; the only edit to them is the name of the results folder and progress files, so his own results are
not overwritten. Then: the no-drift test that shows the problem, the fix, the same two runs with the fix, and the
comparison.

    python antoine_baseline_check/build_notebook.py
Then open antoine_baseline_check/antoine_baseline_check.ipynb in VS Code and press Run All (it reads the data from
~/experiments/BioDrift, like Antoine's notebook).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANTOINE = Path.home() / 'experiments' / 'BioDrift' / 'antoine_with_concat__WITH_OUTPUTS_run_2026-10-26.ipynb'
src = json.loads(ANTOINE.read_text(encoding='utf-8'))['cells']
his = lambda i: ''.join(src[i]['source'])
CELLS = []


def md(text):
    CELLS.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')})


def code(text):
    CELLS.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': text.strip('\n')})


# Antoine's settings cell: only the output folder and progress files are renamed (not part of the method).
settings = his(1)
for old, new in [("RESULTS_DIR = PROJECT_DIR / 'biomedical_experiment_results4'",
                  "RESULTS_DIR = PROJECT_DIR / 'baseline_check_results'   # renamed so Antoine's results are not overwritten"),
                 ("PROGRESS_FILE = PROJECT_DIR / 'run_progress4.json'", "PROGRESS_FILE = PROJECT_DIR / 'baseline_check_progress.json'   # renamed"),
                 ("PROGRESS_LOG_FILE = PROJECT_DIR / 'run_progress4.log'", "PROGRESS_LOG_FILE = PROJECT_DIR / 'baseline_check_progress.log'   # renamed")]:
    assert old in settings, old
    settings = settings.replace(old, new)

# =====================================================================================================
md(r"""
# Where should the baseline outlier rate be measured?

**Antoine's pipeline, unchanged, with one fix.**

ADAZOR's Z-test compares two numbers:
- the **window outlier rate**: the share of the 250 newest triples that the one-class SVM calls outliers;
- the **baseline outlier rate**: the same share on the reference.

In Antoine's code (and in ADAZOR's Algorithm 1) the one-class SVM is **fitted on the reference** and the baseline rate
is **measured on those same reference triples**. A one-class SVM is fitted so that at most a share ν of its *training*
points lies outside its boundary (Schölkopf et al. 2001); triples it has not seen fall outside more often, even when
nothing has changed. The window always contains triples the SVM has not seen. So the test compares "seen" with "unseen"
and can raise alarms without any drift.

**The fix:** fit the one-class SVM on one half of the reference and measure the baseline rate on the other half, which
it has not seen (a held-out or calibration set: Bates et al. 2023; Vovk et al. 2021). Everything else stays exactly as in
Antoine's notebook: CASE1, TransE, 2 epochs, 32 dimensions, γ = 0.5, no scaling, sphere rule, window 250, α = 0.025,
keep 10% after an alarm.

| Part | What |
|---|---|
| 1 | Antoine's pipeline (his cells, word for word) |
| 2 | Antoine's two runs (Hadamard, concatenation), unchanged |
| 3 | The problem: a stream with no drift at all still raises alarms |
| 4 | The fix (the only changed lines are marked `# CHANGED`) |
| 5 | The same two runs with the fix |
| 6 | Comparison |
""")

# =====================================================================================================
md(r"""
# Part 1 — Antoine's pipeline

The next cell is Antoine's settings cell. Only the results folder and the progress files are renamed, so his own results
are not overwritten.
""")
code(settings)
md("The next cell is Antoine's: reading the data, building the starting graph and the stream, and the check for new entities.")
code(his(2))
md("The next cell is Antoine's: the TransE embedding of the graph known so far.")
code(his(3))
md("The next cell is Antoine's: feature vectors (Hadamard, concatenation), the one-class SVM, the sphere around the graph, and his plotting helpers.")
code(his(4))
md("The next cell is Antoine's: one stream triple at a time, the re-embedding, the alarm and refill after a drift, and the whole stream loop.")
code(his(5))
md("The next cell is Antoine's: load CASE1 and split it into the starting graph and the stream.")
code(his(6))

# =====================================================================================================
md(r"""
# Part 2 — Antoine's runs, unchanged

The next cell runs Antoine's Hadamard flow exactly as in his notebook.
""")
code(his(8))
md("The next cell runs Antoine's concatenation flow exactly as in his notebook.")
code(his(10))
md("The next cell is Antoine's plot of the two runs: outlier rate of the window and of the reference, and the alarms.")
code(his(12))
code(r"""
ORIGINAL = {'hadamard': hadamard_result, 'concatenation': concat_result}   # kept for the comparison in Part 6
""")

# =====================================================================================================
md(r"""
# Part 3 — The problem: alarms when nothing changes

The next cell builds a stream in which **there is no drift by construction**: the monitored triples from before the
cutoff, with one TransE embedding of the starting graph (Antoine's settings) and no re-embedding. They are shuffled and
split into a reference and a window as in Antoine's code, and his Z-test is run. This is repeated 100 times with
different shuffles. Because nothing changes, **every alarm is a false alarm**; with α = 0.025 about 2.5% would be
expected.

Each repeat is done twice:
- **Antoine's baseline:** the one-class SVM is fitted on the reference and the baseline rate is measured on the same triples;
- **held-out baseline:** the one-class SVM is fitted on one half of the reference and the baseline rate is measured on the other half.
""")
code(r"""
N_REPEATS = 100
no_drift_embedding = generate_transe_embeddings_from_kg(initial_kg, embedding_size=EMBEDDING_DIM, random_state=EMBEDDING_RANDOM_STATE)
rows = []
for composition_name, compose_fn, cols in [('hadamard', create_hadamard_features, feature_columns(EMBEDDING_DIM)),
                                           ('concatenation', create_concatenation_features, feature_columns(EMBEDDING_DIM * 3))]:
    features_all = rows_to_feature_frame(initial_stream, no_drift_embedding, compose_fn, cols)
    n_window = min(WINDOW_SIZE, len(features_all) - 1)
    n_reference = len(features_all) - n_window
    for rep in range(N_REPEATS):
        order = np.random.default_rng(rep).permutation(len(features_all))
        reference = features_all.iloc[order[:n_reference]].reset_index(drop=True)
        window = features_all.iloc[order[n_reference:]].reset_index(drop=True)

        # Antoine's baseline: fitted and measured on the same reference triples (his train_classifier)
        _, ocsvm, scaler, reference_flags = train_classifier(reference, cols, nu=NU, gamma=GAMMA, standardize=STANDARDIZE)
        window_flags = outlier_flags_from_ocsvm(ocsvm, build_feature_matrix(window, cols, scaler=scaler)[0])
        detector = ZTestDriftDetector(alpha=ALPHA); detector.reset(reference_flags)
        alarm_original = bool(detector.detect(window_flags))

        # Held-out baseline: fitted on one half of the reference, measured on the other half
        half = n_reference // 2
        _, ocsvm_h, scaler_h, _ = train_classifier(reference.iloc[:half], cols, nu=NU, gamma=GAMMA, standardize=STANDARDIZE)
        heldout_flags = outlier_flags_from_ocsvm(ocsvm_h, build_feature_matrix(reference.iloc[half:], cols, scaler=scaler_h)[0])
        window_flags_h = outlier_flags_from_ocsvm(ocsvm_h, build_feature_matrix(window, cols, scaler=scaler_h)[0])
        detector_h = ZTestDriftDetector(alpha=ALPHA); detector_h.reset(heldout_flags)
        alarm_heldout = bool(detector_h.detect(window_flags_h))

        rows.append({'composition': composition_name, 'baseline rate (Antoine)': reference_flags.mean(),
                     'window rate (Antoine)': window_flags.mean(), 'false alarm (Antoine)': alarm_original,
                     'baseline rate (held-out)': heldout_flags.mean(), 'window rate (held-out)': window_flags_h.mean(),
                     'false alarm (held-out)': alarm_heldout})
no_drift = pd.DataFrame(rows)
summary_no_drift = no_drift.groupby('composition').agg(
    repeats=('false alarm (Antoine)', 'size'),
    baseline_rate_antoine=('baseline rate (Antoine)', 'mean'),
    window_rate_antoine=('window rate (Antoine)', 'mean'),
    false_alarms_antoine_pct=('false alarm (Antoine)', lambda x: 100 * x.mean()),
    baseline_rate_heldout=('baseline rate (held-out)', 'mean'),
    window_rate_heldout=('window rate (held-out)', 'mean'),
    false_alarms_heldout_pct=('false alarm (held-out)', lambda x: 100 * x.mean())).round(3)
summary_no_drift
""")
md(r"""
The next cell shows the same thing as a picture: for Antoine's baseline, the outlier rate of the triples the SVM was
fitted on (the baseline) against the outlier rate of the window, over the 100 repeats.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
for ax, composition_name in zip(axes, ['hadamard', 'concatenation']):
    d = no_drift[no_drift['composition'].eq(composition_name)]
    bins = np.linspace(0, 1, 41)
    ax.hist(d['baseline rate (Antoine)'], bins=bins, alpha=0.8, label='baseline: triples the SVM was fitted on')
    ax.hist(d['window rate (Antoine)'], bins=bins, alpha=0.8, label='window: triples the SVM has not seen')
    ax.set_title(f'{composition_name}: no drift, {len(d)} repeats'); ax.set_xlabel('outlier rate'); ax.grid(alpha=0.2)
axes[0].set_ylabel('repeats'); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

# =====================================================================================================
md(r"""
# Part 4 — The fix

Two places change, both for the same reason (*never measure on triples the one-class SVM was fitted on*):

1. **`train_classifier`**: the reference is split at random into two halves; the scaler and the one-class SVM are fitted
   on the first half, and the outlier flags that become the baseline rate are measured on the second half.
   It is used by Antoine's `retrain_reference_model` unchanged, so every refit (sphere rule and after an alarm) uses it.
2. **The stream loop**, one block: right after an alarm, Antoine's code starts the new window as a copy of the new
   reference. Half of those triples are now the ones the SVM was fitted on; until they slide out of the window they are
   left out of the window's outlier rate (otherwise they would make the window look *less* unusual than the baseline and
   cause an immediate false alarm the other way).

Everything else (embedding, sphere rule, window, test, refill after an alarm) is Antoine's code.

The next cell defines the new `train_classifier`. Antoine's original lines are kept as comments.
""")
code(r"""
FIT_SPLIT_SEED = [EMBEDDING_RANDOM_STATE]   # each new reference gets its own random split (reproducible)
FITTED_ROWS = set()                         # row_number of the reference triples the current SVM was fitted on


def train_classifier(reference_features_df, feature_cols, nu=NU, gamma=GAMMA, standardize=STANDARDIZE):
    # Antoine's original:
    #     scaler = StandardScaler() if standardize else None
    #     X_ref, scaler = build_feature_matrix(reference_features_df, feature_cols, scaler=scaler, fit=True)
    #     ocsvm = OneClassSVM(kernel='rbf', nu=nu, gamma=gamma)
    #     ocsvm.fit(X_ref)
    #     flags = outlier_flags_from_ocsvm(ocsvm, X_ref)
    # CHANGED: fit on one half of the reference, measure the baseline outlier flags on the other half.
    global FITTED_ROWS
    order = np.random.default_rng(FIT_SPLIT_SEED[0]).permutation(len(reference_features_df))
    half = len(order) // 2
    fit_df = reference_features_df.iloc[order[:half]]
    measure_df = reference_features_df.iloc[order[half:]]
    scaler = StandardScaler() if standardize else None
    X_fit, scaler = build_feature_matrix(fit_df, feature_cols, scaler=scaler, fit=True)
    ocsvm = OneClassSVM(kernel='rbf', nu=nu, gamma=gamma)
    ocsvm.fit(X_fit)
    X_measure, _ = build_feature_matrix(measure_df, feature_cols, scaler=scaler, fit=False)
    flags = outlier_flags_from_ocsvm(ocsvm, X_measure)
    FITTED_ROWS = set(fit_df['row_number'].astype(int))
    # (Antoine's code from here on, applied to the measured half)
    labeled = measure_df.copy()
    labeled['ocsvm_prediction'] = np.where(flags, -1, 1)
    labeled['ocsvm_label'] = np.where(flags, 'outlier', 'normal')
    labeled['outlier_flag'] = flags.astype(int)
    return labeled, ocsvm, scaler, flags
""")

# The stream loop: Antoine's function with two marked edits (the window flags, and a new split after an alarm).
loop = his(5)
start = loop.index('def run_dynamic_ocsvm_ztest_stream_keep10(')
loop = loop[start:]
old1 = """        current_flags = outlier_flags_from_ocsvm(ocsvm, X_curr)
        is_drift = detect_drift(detector, current_flags)
"""
new1 = """        current_flags = outlier_flags_from_ocsvm(ocsvm, X_curr)
        # CHANGED: triples the SVM was fitted on (only possible right after an alarm) are left out of the window's rate.
        tested = ~current_features_df['row_number'].astype(int).isin(FITTED_ROWS).to_numpy()
        all_flags, current_flags = current_flags, current_flags[tested]
        is_drift = detect_drift(detector, current_flags) if len(current_flags) else False
"""
old2 = """        drift_windows.append(build_labeled_window_snapshot(current_features_df, current_flags, drift_event_id, stream_position))"""
new2 = """        drift_windows.append(build_labeled_window_snapshot(current_features_df, all_flags, drift_event_id, stream_position))   # CHANGED: all flags"""
old3 = """        reference_raw_df = pd.DataFrame(rebuilt_raw_rows).reset_index(drop=True)
"""
new3 = """        reference_raw_df = pd.DataFrame(rebuilt_raw_rows).reset_index(drop=True)
        FIT_SPLIT_SEED[0] += 1   # CHANGED: a new reference gets a new random split
"""
for old, new in [(old1, new1), (old2, new2), (old3, new3)]:
    assert loop.count(old) == 1, old[:60]
    loop = loop.replace(old, new)
loop = loop.replace('def run_dynamic_ocsvm_ztest_stream_keep10(', 'def run_dynamic_ocsvm_ztest_stream_keep10_heldout(', 1)

md(r"""
The next cell is Antoine's stream loop with the window edit. It is his function copied unchanged except for the lines
marked `# CHANGED` (search for them): the window's outlier rate leaves out triples the SVM was fitted on, and a new
reference after an alarm gets a new random split.
""")
code(loop)

# =====================================================================================================
md(r"""
# Part 5 — The same two runs with the fix

The next two cells run Antoine's Hadamard and concatenation flows again, with the same arguments, using the fixed
functions.
""")
code(r"""
FIT_SPLIT_SEED[0] = EMBEDDING_RANDOM_STATE
hadamard_fixed = run_dynamic_ocsvm_ztest_stream_keep10_heldout(
    initial_kg=initial_kg, initial_stream=initial_stream, future_stream=future_stream, lookup=initial_lookup,
    compose_fn=create_hadamard_features, feature_cols=feature_columns(EMBEDDING_DIM), composition_name='hadamard',
    window_size=WINDOW_SIZE, nu=NU, gamma=GAMMA, alpha=ALPHA, standardize=STANDARDIZE)
hadamard_fixed['summary']
""")
code(r"""
FIT_SPLIT_SEED[0] = EMBEDDING_RANDOM_STATE
concat_fixed = run_dynamic_ocsvm_ztest_stream_keep10_heldout(
    initial_kg=initial_kg, initial_stream=initial_stream, future_stream=future_stream, lookup=initial_lookup,
    compose_fn=create_concatenation_features, feature_cols=feature_columns(EMBEDDING_DIM * 3), composition_name='concatenation',
    window_size=WINDOW_SIZE, nu=NU, gamma=GAMMA, alpha=ALPHA, standardize=STANDARDIZE)
concat_fixed['summary']
FIXED = {'hadamard': hadamard_fixed, 'concatenation': concat_fixed}
""")

# =====================================================================================================
md(r"""
# Part 6 — Comparison

The next cell lists, for both versions and both compositions: the number of alarms, whether there is an alarm at the
first stream triple, alarms before and after the topic change of CASE1 (2005), the delay of the first alarm after it
(in stream triples), and the share of the stream that was tested.
""")
code(r"""
stream_index = {int(p): k + 1 for k, p in enumerate(future_stream['stream_position'])}   # stream position -> 1, 2, 3, ...
SWITCH = int(np.argmax(future_stream['event_year'].to_numpy() >= 2005)) + 1
rows = []
for version, results in [('Antoine (baseline on the fitted triples)', ORIGINAL), ('fixed (held-out baseline)', FIXED)]:
    for composition_name, result in results.items():
        alarms = [stream_index[int(p)] for p in result['drifts']['stream_position']]
        rows.append({'version': version, 'composition': composition_name, 'alarms': len(alarms),
                     'alarm at stream triple 1': 1 in alarms,
                     'alarms before 2005': sum(a < SWITCH for a in alarms), 'alarms from 2005': sum(a >= SWITCH for a in alarms),
                     'delay after the change': next((a - SWITCH for a in alarms if a >= SWITCH), None),
                     'tested share': round(len(result['window_history']) / len(future_stream), 3),
                     'alarm stream triples': alarms})
print(f'CASE1: {len(future_stream)} stream triples; the change (first 2005 triple) is stream triple {SWITCH}')
comparison = pd.DataFrame(rows)
comparison
""")
md(r"""
The next cell draws both versions side by side for each composition: the window outlier rate, the baseline outlier rate,
the alarms (red) and the change (dashed line).
""")
code(r"""
switch_position = int(future_stream['stream_position'].iloc[SWITCH - 1])
fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharey=True)
for col, (version, results) in enumerate([('Antoine', ORIGINAL), ('fixed (held-out baseline)', FIXED)]):
    for row_i, composition_name in enumerate(['hadamard', 'concatenation']):
        ax = axes[row_i, col]; history = results[composition_name]['window_history']; drifts = results[composition_name]['drifts']
        ax.plot(history['stream_position'], history['current_outlier_fraction'], label='window outlier rate')
        ax.plot(history['stream_position'], history['reference_outlier_fraction'], label='baseline outlier rate', alpha=0.8)
        if not drifts.empty:
            ax.scatter(drifts['stream_position'], drifts['current_outlier_fraction'], color='red', s=20, label='alarms')
        ax.axvline(switch_position, color='k', ls='--', lw=1)
        ax.set_title(f'{composition_name} - {version}'); ax.grid(alpha=0.2)
axes[0, 0].set_ylabel('outlier rate'); axes[1, 0].set_ylabel('outlier rate'); axes[0, 0].legend(fontsize=8)
for ax in axes[1]:
    ax.set_xlabel('stream position')
plt.tight_layout(); plt.show()
""")
md(r"""
The next cell prints the alarm dates of both versions, as in Antoine's notebook.
""")
code(r"""
for version, results in [('Antoine', ORIGINAL), ('fixed', FIXED)]:
    for composition_name, result in results.items():
        print_drift_timestamps(f'{version} - {composition_name}', result['drifts']); print()
""")


def main():
    nb = {'cells': CELLS,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 5}
    out = HERE / 'antoine_baseline_check.ipynb'
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote', out, f'({len(CELLS)} cells)')


if __name__ == '__main__':
    main()
