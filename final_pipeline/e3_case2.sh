#!/usr/bin/env bash
# E3 (1 Dec 2026): CASE2 stream runs of the new design. Start inside tmux on the server:
#     tmux new -s e3 ; bash ~/Thesis/final_pipeline/e3_case2.sh
# Main design: batches of 20, warm start, OCSVM refit after every update (R2), 80/20 interleaved baseline with the
# pooled two-sample test (i80p, chosen by the E0 bench), StandardScaler + gamma 'scale'; dimensions 16, 32, 64.
# Controls: the same stream in 3 random orders; random vectors. Ablations at 16 dims: one change undone at a time.
set -u
J=~/Thesis/final_pipeline/e3_job.sh
BASE="NB_DATASET=case2 NB_BATCH=20 NB_BASELINE=i80p NB_RULES=R2_always"
for d in 16 32; do   # wait for E1 (settings check at this dimension)
  until [ -f ~/Thesis/phase1/settings_check_d$d/case2__chosen.csv ]; do sleep 120; done
done

# Stage 1: the real order at each dimension (Parts 3-4 choose the first embedding and the warm-update epochs)
for d in 16 32 64; do bash $J case2_d${d}_real - $BASE NB_DIM=$d & done
wait

# Stage 2: random orders, ablations, random-vector control (3 at a time)
{
  for d in 16 32 64; do for s in 1 2 3; do echo "case2_d${d}_s$s case2_d${d}_real $BASE NB_DIM=$d NB_SHUFFLE_STREAM=$s"; done; done
  for o in real s1; do
    sh="NB_SHUFFLE_STREAM=1"; [ $o = real ] && sh="NB_DIM=16"   # never leave a trailing blank: xargs -L 1 would join lines
    echo "case2_d16_batch1_$o case2_d16_real $BASE NB_DIM=16 NB_BATCH=1 $sh"
    echo "case2_d16_insample_$o case2_d16_real $BASE NB_DIM=16 NB_BASELINE=in_sample $sh"
    echo "case2_d16_never_$o case2_d16_real $BASE NB_DIM=16 NB_RULES=R0_never $sh"
    echo "case2_d16_cv5_$o case2_d16_real $BASE NB_DIM=16 NB_BASELINE=cv5 $sh"
    echo "case2_d16_half_$o case2_d16_real $BASE NB_DIM=16 NB_BASELINE=held_out $sh"
  done
  for o in real s1 s2 s3; do
    sh="NB_SHUFFLE_STREAM=${o#s}"; [ $o = real ] && sh="NB_DIM=16"
    echo "case2_d16_random_$o case2_d16_real $BASE NB_DIM=16 NB_EMBEDDER=random $sh"
  done
} | xargs -P 3 -L 1 bash $J
echo E3_DONE
