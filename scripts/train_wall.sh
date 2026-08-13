#!/bin/bash
# Train DINO-WM on the "wall" env. Extra hydra overrides can be passed through, e.g.:
#   scripts/train_wall.sh training.epochs=20
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

exec "$PYTHON" train.py --config-name train.yaml \
  env=wall \
  frameskip=5 \
  num_hist=3 \
  training.batch_size="$TRAIN_BATCH_SIZE" \
  ckpt_base_path="$PROJECT_ROOT" \
  "$@"
