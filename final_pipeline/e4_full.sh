#!/usr/bin/env bash
# E4 (1 Dec 2026): the full data with the configuration chosen on CASE2 (E3). Start inside tmux on the server:
#     tmux new -s e4 ; DIM=16 BASELINE=i80p bash ~/Thesis/final_pipeline/e4_full.sh
# Real order first (it chooses the first embedding and the warm-update epochs), then 3 random orders and the
# random-vector control, 3 executions at a time.
set -u
J=~/Thesis/final_pipeline/e3_job.sh
DIM=${DIM:?set DIM}; BL=${BASELINE:?set BASELINE}
BASE="NB_DATASET=full NB_BATCH=20 NB_BASELINE=$BL NB_RULES=R2_always NB_DIM=$DIM"
until [ -f ~/Thesis/phase1/settings_check_d$DIM/full__chosen.csv ] || [ "$DIM" = 64 ]; do sleep 120; done
bash $J full_d${DIM}_real - $BASE
{
  for s in 1 2 3; do echo "full_d${DIM}_s$s full_d${DIM}_real $BASE NB_SHUFFLE_STREAM=$s"; done
  echo "full_d${DIM}_random_real full_d${DIM}_real $BASE NB_EMBEDDER=random"
  echo "full_d${DIM}_random_s1 full_d${DIM}_real $BASE NB_EMBEDDER=random NB_SHUFFLE_STREAM=1"
} | xargs -P 3 -L 1 bash $J
echo E4_DONE
