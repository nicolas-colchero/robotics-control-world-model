# Local setup notes (this machine)

Base repo: [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm), cloned in place with git history intact.
Paper: [DINO-WM (arXiv 2411.04983)](https://arxiv.org/abs/2411.04983).

Hardware: single **NVIDIA RTX 4060 Laptop GPU, 8GB VRAM**. This shapes several choices below.

## Environment

- Python 3.10 venv at `.venv/` (created with `uv venv --python 3.10`). System Python is 3.14, too new for this stack.
- `requirements.txt` is a trimmed version of the upstream `environment.yaml`: it keeps the core training/planning loop plus the `wall` and `pusht` envs, and drops everything only needed for baselines/envs we're not using — TensorFlow, JAX/Flax/Optax, robosuite, robomimic, pybullet, bddl (iGibson/BEHAVIOR), and the PyFlex/deformable stack (which additionally needs Docker).
- Install: `uv pip install -p .venv/bin/python -r requirements.txt`

## Envs supported here

| env | status | notes |
|---|---|---|
| `wall` | working | pure numpy/pygame, no physics engine dependency |
| `pusht` | working | needs `pymunk` + `pygame`, both in requirements.txt |
| `point_maze` | **not working** | needs old `mujoco-py==2.1.2.14` + `d4rl`. Its Cython extension fails to build against this machine's GCC 16 (a known mujoco-py-vs-modern-toolchain problem, not specific to DINO-WM). See "point_maze blocker" below if you want to revisit it. |
| `deformable`/`granular`/`rope` | not attempted | needs PyFlex compiled via Docker; out of scope for now |

## Datasets

Datasets live under `data/`, fetched directly from the paper's OSF project (`osf.io/bmw48`) via its API — the view-only link supports direct downloads without a browser:
```
data/wall_single/    (from wall_single.zip, md5 e8f5b4d427c5464ed7c78e3173a935a2)
data/pusht_noise/    (from pusht_noise.zip, md5 0e8c60fe4b22efc67774334b29e894e8)
```
`wall_single` stores raw uncompressed frame tensors (`obses/episode_*.pth`) and unpacks to ~55GB. `pusht_noise` stores frames as `.mp4` and is much smaller (~7GB). `point_maze` and `deformable` zips are on OSF too if `point_maze` ever gets unblocked — same API pattern, see `data/` download commands in git history / ask for the OSF file IDs again if needed.

`DATASET_DIR` must point at the folder containing these (i.e. `data/`) — `scripts/common.sh` sets this automatically.

## Running training

```bash
scripts/train_wall.sh    # extra hydra overrides can follow, e.g. training.epochs=20
scripts/train_pusht.sh
```

These wrap `python train.py --config-name train.yaml env=<wall|pusht> frameskip=5 num_hist=3 training.batch_size=4 ckpt_base_path=<project root>`, and set:
- `DATASET_DIR` to `data/`
- `WANDB_MODE=offline` — no wandb account needed; logs land under `outputs/.../wandb/`. Run `wandb sync <run dir>` later if you want them on wandb.ai, or set `WANDB_MODE=online` before running.

Checkpoints and hydra logs land in `outputs/<date>/<time>/`. Checkpoints only save at **epoch boundaries** (`training.save_every_x_epoch=1`), so epoch length matters for how long you wait before getting a usable checkpoint.

`wall` and `pusht` can't run at the same time on this GPU — each uses ~5.3GB of the 8.2GB card at batch_size=4, and running two eats compute contention on top of that anyway. Pick one, or stop one (`pkill -f "train.py --config-name train.yaml"`) before starting the other.

### pusht epoch size

`pusht_noise` has 18,685 train rollouts. With DINO-WM's sliding-window slicing that expands to **~495k batches/epoch** — at this GPU's ~2.2 it/s that's ~63 hours before the first checkpoint. `scripts/train_pusht.sh` caps it to `env.dataset.n_rollout=500` by default (→ ~10.8k batches/epoch, ~1.4h, comparable to `wall`'s ~13.4k batches/epoch, ~1.7h). Override with `PUSHT_N_ROLLOUT=<n>` (or `PUSHT_N_ROLLOUT=null` for the full dataset) if you want a different tradeoff.

### Batch size / VRAM

`training.batch_size` defaults to 32 upstream (tuned for H100 nodes). On this 8GB card, measured via `.build-tools/smoke_test_memory.py` (builds the real encoder+predictor+decoder and runs synthetic forward/backward passes at increasing batch size):

| batch_size | peak VRAM |
|---|---|
| 4  | 3.77 GB (comfortable) |
| 8  | 7.28 GB (tight — real training has extra overhead: dataloader workers, wandb, LPIPS eval; risk of OOM) |
| 12 | OOM |

Default is set to **4**. Override with `TRAIN_BATCH_SIZE=8 scripts/train_wall.sh` to try 8, but expect possible OOM depending on what else is using the GPU.

### First-run downloads

First run of any env downloads and caches (one-time, then reused from `~/.cache/torch/hub/`):
- DINOv2 ViT-S/14 encoder weights (~84MB) — this is the frozen backbone, `dinov2_vits14`, chosen by the upstream default config (`conf/encoder/dino.yaml`).
- VGG16 weights (~528MB) — used only for the LPIPS perceptual-similarity metric logged during eval/reconstruction visualization (`metrics/lpipsPyTorch`), not for training itself.

## point_maze blocker (deferred)

`mujoco-py==2.1.2.14`'s Cython extension JIT-compiles on first `import mujoco_py`, against the `mujoco210` binary (downloaded to `~/.mujoco/mujoco210/`, per upstream README). On this machine (GCC 16) it fails in two stages:
1. Incompatible-pointer-type errors in the generated `cymj.c` — GCC 14+ made these hard errors by default. Worked around with `CFLAGS="-fpermissive -Wno-error=incompatible-pointer-types -Wno-error=implicit-function-declaration"`.
2. Link stage then fails: distutils emits a bare `-R<path>` rpath flag that this GCC no longer accepts (`cc: error: unrecognized command-line option '-R'`). A `CC` wrapper script to rewrite `-R` → `-Wl,-rpath,` (`.build-tools/cc-rpath-shim`) didn't get picked up by mujoco_py's builder — it still invoked `/usr/bin/cc` directly, so this needs either patching `mujoco_py/builder.py`'s compiler invocation directly, or using an older GCC (e.g. via a container) alongside this one.

Not worth more time unless `point_maze` is specifically needed — `wall` and `pusht` cover the same core DINO-WM training/planning loop without this dependency.

## Trimmed-out dependency note

`decord` (video decoding, used by `pusht`'s `.mp4`-backed dataset loader) was initially missed when trimming `environment.yaml` down to `requirements.txt` and had to be added back after a failed first run — it's now in `requirements.txt`. If you hit a similar `ModuleNotFoundError` for something env-specific, check `environment.yaml`'s pip list before assuming it's unnecessary.
