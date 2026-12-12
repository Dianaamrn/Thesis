"""Summary of the 11 Dec fix runs (e13): false alarms and matched detection, with the stream order as the replicate.

For every setting (fix = all four fixes; fix_randomvec = the same with random vectors; pooled250 = fixes 1, 3, 4 with the
current pooled Z-test and 250-triple windows) and scenario (none / sudden 0 / gradual 1000):
  before the change (stream triples up to 3,000): tests, alarms per test, alarms per stream, share of streams with an alarm
  after the change (3,001 to the end of the change stream): share of runs with an alarm, next to the same stretch of the
  matched no-change stream (same order seed, same model and composition) = the chance level; mean delay to the first alarm.
Each order (rep) is one replicate: rates are first averaged over the runs of an order, then over the orders.
Usage: python checks/fixes_summary.py results/2026-12-11_e13/final_pipeline/output_e13
"""
import glob, json, os, sys
import numpy as np, pandas as pd

OUT = sys.argv[1]; START = 3000
rows = []
for cfg in sorted(glob.glob(os.path.join(OUT, '*_r*'))):
    name = os.path.basename(cfg); parts = name.split('_')
    setting = parts[0] + ('_randomvec' if name.endswith('randomvec') else ''); ramp, rep = parts[1], int(parts[2][1:])
    for d in glob.glob(os.path.join(cfg, 'runs', '*', 'summary.json')):
        s = json.load(open(d)); h = pd.read_csv(os.path.join(os.path.dirname(d), 'history.tsv.gz'), sep='\t')
        W = s.get('window') or 250
        rf = pd.read_csv(os.path.join(os.path.dirname(d), 'refill.tsv.gz'), sep='\t')['stream_index'].to_numpy() if os.path.getsize(os.path.join(os.path.dirname(d), 'refill.tsv.gz')) > 30 else np.array([])
        rf = np.sort(rf)
        # a test is 'fresh' when its window holds no reference triple: no reference (refill) triple among the last W
        last_ref = rf[np.searchsorted(rf, h['stream_index'].to_numpy(), side='right') - 1] if len(rf) else np.full(len(h), -10**9)
        last_ref = np.where(np.searchsorted(rf, h['stream_index'].to_numpy(), side='right') > 0, last_ref, -10**9)
        h['fresh'] = h['stream_index'].to_numpy() - last_ref >= W
        a = h[h['alarm']]['stream_index'].to_numpy(); n = s['stream_triples']
        fb = h[h['fresh'] & (h['stream_index'] <= START)]; fa = h[h['fresh'] & (h['stream_index'] > START)]
        rows.append({'setting': setting, 'scenario': ramp, 'rep': rep, 'run': os.path.basename(os.path.dirname(d)), 'stream': n,
                     'tests_before': int((h['stream_index'] <= START).sum()), 'alarms_before': int((a <= START).sum()),
                     'alarm_after': a[a > START], 'fresh_tests_before': len(fb), 'fresh_alarms_before': int(fb['alarm'].sum()),
                     'fresh_after': fa[['stream_index', 'alarm']], 'baseline_dates': s.get('mean_baseline_dates'),
                     'baseline_rate': h['baseline_outlier_rate'].mean()})
t = pd.DataFrame(rows)
if t.empty:
    sys.exit('no runs yet')
# the matched stretch: after the change up to the end of the change stream of the same order
end = t[t['scenario'] != 'none'].groupby(['scenario'])['stream'].max().to_dict()
out = []
for (setting, scen), g in t.groupby(['setting', 'scenario']):
    per_rep = g.groupby('rep').agg(tests=('tests_before', 'mean'), alarms=('alarms_before', 'mean'),
                                   any_alarm=('alarms_before', lambda x: (x > 0).mean()))
    r = {'setting': setting, 'scenario': scen, 'orders': g['rep'].nunique(), 'runs': len(g),
         'mean baseline dates': round(g['baseline_dates'].mean(), 1) if g['baseline_dates'].notna().any() else None,
         'mean baseline rate': round(g['baseline_rate'].mean(), 3),
         'before: alarms per test': round(per_rep['alarms'].sum() / per_rep['tests'].sum(), 4),
         'before: alarms per stream': round(per_rep['alarms'].mean(), 2),
         'before: streams with an alarm': round(per_rep['any_alarm'].mean(), 2),
         'before, fresh windows: tests per stream': round(g['fresh_tests_before'].mean(), 1),
         'before, fresh windows: alarms per test': round(g['fresh_alarms_before'].sum() / max(1, g['fresh_tests_before'].sum()), 4)}
    for ch in ('0', '1000'):
        if ch not in end:
            continue
        hit = g['alarm_after'].map(lambda a: bool(((a > START) & (a <= end[ch])).any()))
        r[f'alarm in {START + 1}-{end[ch]} ({"sudden" if ch == "0" else "gradual"} stretch)'] = round(hit.groupby(g['rep']).mean().mean(), 2)
        fx = pd.concat([f[f['stream_index'] <= end[ch]] for f in g['fresh_after']]) if len(g) else pd.DataFrame()
        r[f'fresh tests in that stretch: alarms per test ({"sudden" if ch == "0" else "gradual"})'] = round(fx['alarm'].mean(), 4) if len(fx) else None
        if scen == ch:
            first = g['alarm_after'].map(lambda a: a[(a > START) & (a <= end[ch])].min() - START if ((a > START) & (a <= end[ch])).any() else np.nan)
            r['mean delay of the first alarm (triples)'] = round(first.mean(), 0) if first.notna().any() else None
    out.append(r)
res = pd.DataFrame(out)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(res.T.to_string())
res.to_csv(os.path.join('checks', 'fixes_summary.csv'), index=False); print('saved checks/fixes_summary.csv')
