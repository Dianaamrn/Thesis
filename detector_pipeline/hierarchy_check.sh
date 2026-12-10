#!/usr/bin/env bash
# which part of the gain is the hierarchy and which the detector?
#   (a) new detector WITHOUT the disease hierarchy on CASE1/CASE2
#   (b) existing pipeline (64 dims, batch 20, 80/20 baseline, refit always) WITH the hierarchy added to the data file
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp
mkdir -p data_hierarchy
python - <<'PY'
import pandas as pd, os
f = pd.read_csv('data/drifting_edges_timestamp.tsv', sep='\t', dtype=str)
h = f[f['type'].eq('Disease - subclassof - Disease')]; assert h['timestamp'].isna().all() and h['year'].isna().all()
for c in ('CASE1', 'CASE2'):
    n = f'filtered_drifting_edges{c}.tsv'; d = pd.read_csv(f'data/{n}', sep='\t', dtype=str)
    x = h if 'edge_type' in d.columns else h.rename(columns={'edge_type': 'predicate'})
    o = pd.concat([d, x], ignore_index=True)[d.columns]; o.to_csv(f'data_hierarchy/{n}', sep='\t', index=False); print(c, len(d), len(h), len(o))
for n in ('mondo.obo', 'drifting_edges_timestamp.tsv'):
    if not os.path.exists(f'data_hierarchy/{n}'): os.symlink(os.path.realpath(f'data/{n}'), f'data_hierarchy/{n}')
PY
new() { c=$1; o=$PWD/detector_pipeline/output/${c}_nohier; mkdir -p $o; echo "$(date -u +%T) start new $c without hierarchy"; OMP_NUM_THREADS=1 NB_JOBS=4 NB_DATASET=$c NB_OUT=$o NB_HIERARCHY=0 NB_UPDATES=fixed,batch jupyter nbconvert --to notebook --execute detector_pipeline/detector_pipeline.ipynb --output detector_${c}_nohier --output-dir detector_pipeline/executed --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1; echo "$(date -u +%T) end rc=$? runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
old() { c=$1; name=$2; shift 2; o=$PWD/final_pipeline/output_hierarchy/$name; mkdir -p $o; echo "$(date -u +%T) start old $name"; env OMP_NUM_THREADS=2 NB_DATASET=$c NB_DATA_DIR=$PWD/data_hierarchy NB_OUT=$o NB_BATCH=20 NB_BASELINE=i80p NB_RULES=R2_always NB_HELDOUT=0 "$@" jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline.ipynb --output $name --output-dir final_pipeline/output_hierarchy/_nb --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1; echo "$(date -u +%T) end rc=$? runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
oldall() { c=$1; b=${c}_d64h; old $c ${b}_real A=1; for s in 1 2 3; do mkdir -p final_pipeline/output_hierarchy/${b}_s$s; cp -r final_pipeline/output_hierarchy/${b}_real/{first_embedding,update_epochs} final_pipeline/output_hierarchy/${b}_s$s/; old $c ${b}_s$s NB_SHUFFLE_STREAM=$s; done; }
new case2; new case1
oldall case2; oldall case1
echo HIER_DONE
