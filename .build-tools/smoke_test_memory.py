"""
Standalone VRAM smoke test: builds the real DINO-WM model (frozen DINOv2
ViT-S/14 encoder + ViT predictor + VQVAE decoder, matching conf/train.yaml
defaults) and runs forward+backward on synthetic batches to find the
largest batch_size that fits under this GPU's VRAM budget. Does not need
the dataset downloaded - only used to size training.batch_size before the
first real run.
"""
import sys
import torch

sys.path.insert(0, ".")

from models.dino import DinoV2Encoder
from models.vit import ViTPredictor
from models.vqvae import VQVAE
from models.proprio import ProprioceptiveEmbedding
from models.visual_world_model import VWorldModel

IMG_SIZE = 224
NUM_HIST = 3
NUM_PRED = 1
T = NUM_HIST + NUM_PRED  # window length used in the real training loop
ACTION_DIM = 2
PROPRIO_DIM = 4
DEVICE = "cuda"


def build_model():
    encoder = DinoV2Encoder(name="dinov2_vits14", feature_key="x_norm_patchtokens")
    proprio_encoder = ProprioceptiveEmbedding(in_chans=PROPRIO_DIM, emb_dim=10, num_frames=1, tubelet_size=1)
    action_encoder = ProprioceptiveEmbedding(in_chans=ACTION_DIM, emb_dim=10, num_frames=1, tubelet_size=1)
    decoder = VQVAE(channel=384, n_embed=2048, n_res_block=4, n_res_channel=128, quantize=False, emb_dim=encoder.emb_dim)

    decoder_scale = 16
    num_side_patches = IMG_SIZE // decoder_scale
    num_patches = num_side_patches**2  # concat_dim=1: proprio/action folded into feature dim, no extra tokens
    predictor = ViTPredictor(
        num_patches=num_patches,
        num_frames=NUM_HIST,
        dim=encoder.emb_dim + 10 + 10,  # + proprio_emb_dim + action_emb_dim (concat_dim=1)
        depth=6, heads=16, mlp_dim=2048, dropout=0.1, emb_dropout=0, pool="mean",
    )

    for p in encoder.parameters():
        p.requires_grad = False

    model = VWorldModel(
        image_size=IMG_SIZE, num_hist=NUM_HIST, num_pred=NUM_PRED,
        encoder=encoder, proprio_encoder=proprio_encoder, action_encoder=action_encoder,
        decoder=decoder, predictor=predictor,
        proprio_dim=10, action_dim=10,  # embedded dims (proprio/action_emb_dim), not raw dataset dims - matches train.py
        concat_dim=1,
        num_action_repeat=1, num_proprio_repeat=1,
        train_encoder=False, train_predictor=True, train_decoder=True,
    ).to(DEVICE)
    return model


def try_batch(model, bs):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    obs = {
        "visual": torch.randn(bs, T, 3, IMG_SIZE, IMG_SIZE, device=DEVICE),
        "proprio": torch.randn(bs, T, PROPRIO_DIM, device=DEVICE),
    }
    act = torch.randn(bs, T, ACTION_DIM, device=DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-4)

    opt.zero_grad()
    _, _, _, loss, _ = model(obs, act)
    loss.backward()
    opt.step()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    return peak_gb


if __name__ == "__main__":
    model = build_model()
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"total params: {n_params/1e6:.1f}M, trainable: {n_trainable/1e6:.1f}M")

    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU total VRAM: {total_gb:.2f} GB")

    for bs in [4, 8, 12, 16, 24, 32]:
        try:
            peak_gb = try_batch(model, bs)
            print(f"batch_size={bs:3d}  peak_alloc={peak_gb:.2f} GB  {'OK' if peak_gb < total_gb * 0.85 else 'TIGHT'}")
        except torch.cuda.OutOfMemoryError:
            print(f"batch_size={bs:3d}  OOM")
            break
