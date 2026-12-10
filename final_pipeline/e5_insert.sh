#!/usr/bin/env bash
# 7 Dec: inserted drift on the full data (NB_INSERT), 1 Dec design (16 dims, batch 20, 80/20 baseline, refit always):
# sudden (ramp 0) and gradual (ramps 250, 500, 1000) change to cancer at stream triple 2,001, and no change ('none');
# 3 date orders each; the SVM pipeline (5 models x 2 compositions) and the counting baseline.
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp OMP_NUM_THREADS=1
E=$PWD/final_pipeline/output_e5; SRC=~/Thesis/final_pipeline/output/e3/full_d16_real
one() { name=$1; shift; o=$E/$name; mkdir -p $o/first_embedding; cp -rn $SRC/update_epochs $o/
  case "$*" in *NB_SCORER*) ;; *) cp -n $SRC/first_embedding/* $o/first_embedding/ ;; esac
  echo "$(date -u +%F' '%T) start $name"; env NB_OUT=$o NB_DATASET=full NB_BATCH=20 NB_BASELINE=i80p NB_RULES=R2_always NB_HELDOUT=0 NB_DIM=16 "$@" \
  jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline.ipynb --output $name --output-dir $E/_nb --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1
  rc=$?; echo "$(date -u +%F' '%T) end $name rc=$rc runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
export -f one; export E SRC
jobs=()
for r in 0 1 2; do for ramp in 0 250 500 1000 none; do
  jobs+=("ins_${ramp}_r$r|NB_INSERT=$ramp:$r")
  jobs+=("ins_${ramp}_r${r}_novelty|NB_INSERT=$ramp:$r NB_SCORER=novelty")
done; done
printf '%s\n' "${jobs[@]}" | xargs -P 5 -I{} bash -c 'IFS="|" read -r n v <<< "{}"; one "$n" $v'
echo INSERT_DONE
