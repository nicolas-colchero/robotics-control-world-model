#!/bin/bash
# Train DINO-WM on the "pusht" env. Extra hydra overrides can be passed through, e.g.:
#   scripts/train_pusht.sh training.epochs=20
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# pusht_noise has 18685 train rollouts; with the sliding-window slicing this
# produces ~495k batches/epoch (~63h/epoch at this GPU's ~2.2 it/s), and
# checkpoints only save at epoch boundaries - so the full dataset means no
# checkpoint for days. Capped to a subset by default so an epoch (and a
# checkpoint) completes in a comparable timeframe to the wall env (~1-2h).
# Override with PUSHT_N_ROLLOUT=<n or "null"> to change.
export PUSHT_N_ROLLOUT="${PUSHT_N_ROLLOUT:-500}"

exec "$PYTHON" train.py --config-name train.yaml \
  env=pusht \
  frameskip=5 \
  num_hist=3 \
  training.batch_size="$TRAIN_BATCH_SIZE" \
  env.dataset.n_rollout="$PUSHT_N_ROLLOUT" \
  ckpt_base_path="$PROJECT_ROOT" \
  "$@"
