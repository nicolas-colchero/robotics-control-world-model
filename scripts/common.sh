#!/bin/bash
# Shared environment for local (single 8GB GPU) runs. Sourced by scripts/train_*.sh.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export DATASET_DIR="$PROJECT_ROOT/data"
export PYTHON="$PROJECT_ROOT/.venv/bin/python"

# No wandb account needed - logs go to ./wandb locally. Unset/override to
# "online" if you do want to sync to a wandb account.
export WANDB_MODE="${WANDB_MODE:-offline}"

# batch_size=4 was picked via .build-tools/smoke_test_memory.py on this
# machine's 8GB RTX 4060 laptop GPU: bs=4 -> ~3.8GB peak, bs=8 -> ~7.3GB
# peak (tight/risky with real dataloader + wandb overhead on top), bs=12 OOMs.
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
