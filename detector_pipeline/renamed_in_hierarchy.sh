#!/usr/bin/env bash
# 4 Dec: does the detector WITH the hierarchy stay silent when the diseases are only renamed (same parents, same topic)?
# learning rates and epochs are those chosen on the graph with the hierarchy
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp
new() { c=$1; o=$PWD/detector_pipeline/output/${c}_clones; mkdir -p $o/first_embedding; cp detector_pipeline/output/$c/first_embedding/*.json $o/first_embedding/; echo "$(date -u +%T) start $c clones"; OMP_NUM_THREADS=1 NB_JOBS=4 NB_DATASET=$c NB_OUT=$o NB_HIERARCHY=1 NB_CLONES=1 NB_UPDATES=fixed,batch NB_UPDATE_SCEN=real,kept,renamed jupyter nbconvert --to notebook --execute detector_pipeline/detector_pipeline.ipynb --output detector_${c}_clones --output-dir detector_pipeline/executed --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1; rc=$?; echo "$(date -u +%T) end $c clones rc=$rc runs=$(ls $o/runs/*/summary.json | wc -l)"; }
new case2 & new case1 & wait; echo CLONES_DONE
