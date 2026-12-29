"""Bidirectional masked patch imputation with pure PyTorch LoRA for Timestral."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from timestral.forecaster import pad_to_patch
from timestral.layers import TwoStreamMask
from timestral.loading import load_model
from timestral.masks import build_two_stream_positions, build_two_stream_variate_mask, group_first_observed_patch
from timestral.model import TimestralModel
from timestral.scaler import apply_affine_asinh_masked, denormalize_quantiles, instance_norm_stats


@dataclass(frozen=True)
class LoRAConfig:
    """Configuration for low rank adaptation on Timestral Transformer projections."""

    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("wQKV", "wO", "w12", "w3")


class LoRALinear(nn.Module):
    """Wrap a frozen `nn.Linear` with zero initialized low rank adapter matrices."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.lora_a = nn.Parameter(torch.empty((rank, base.in_features), dtype=base.weight.dtype, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank), dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        delta = self.dropout(x) @ self.lora_a.t() @ self.lora_b.t()
        return base_out + delta * self.scaling


def inject_lora_adapters(model: TimestralModel, config: LoRAConfig) -> list[str]:
    """Freeze all base Timestral weights and attach LoRA adapters to target layers."""
    for param in model.parameters():
        param.requires_grad_(False)

    targets = set(config.target_modules)
    replaced: list[str] = []

    for layer_idx, block in enumerate(model.transformer.layers):
        for attn_idx, attn in enumerate(block.attns):
            for attr in ("wQKV", "wO"):
                if attr in targets:
                    mod = getattr(attn, attr)
                    if isinstance(mod, nn.Linear):
                        setattr(attn, attr, LoRALinear(mod, rank=config.rank, alpha=config.alpha, dropout=config.dropout))
                        replaced.append(f"transformer.layers.{layer_idx}.attns.{attn_idx}.{attr}")
        for attr in ("w12", "w3"):
            if attr in targets:
                mod = getattr(block.mlp, attr)
                if isinstance(mod, nn.Linear):
                    setattr(block.mlp, attr, LoRALinear(mod, rank=config.rank, alpha=config.alpha, dropout=config.dropout))
                    replaced.append(f"transformer.layers.{layer_idx}.mlp.{attr}")
    return replaced


def count_parameters(module: nn.Module) -> dict[str, int | float]:
    """Return total, trainable, and percentage trainable parameter counts."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {"total": total, "trainable": trainable, "trainable_pct": pct}


def pinball_quantile_loss(
    pred_quantiles: Tensor,
    target: Tensor,
    mask: Tensor,
    quantile_levels: Sequence[float],
) -> Tensor:
    """Compute mean pinball loss across all quantiles on masked positions."""
    levels = torch.tensor(quantile_levels, dtype=pred_quantiles.dtype, device=pred_quantiles.device)
    err = target.unsqueeze(-1) - pred_quantiles
    loss = torch.maximum(levels * err, (levels - 1.0) * err)
    mask_f = mask.to(loss.dtype).unsqueeze(-1)
    denom = (mask_f.sum() * len(quantile_levels)).clamp_min(1.0)
    return (loss * mask_f).sum() / denom


class BidirectionalTimestralLoRA(nn.Module):
    """Single pass bidirectional masked patch imputer powered by Timestral LoRA.

    Activates Timestral's built in bidirectional time mask across both encoder
    and decoder streams so masked interior blocks condition simultaneously on
    observed context before and after the gap.
    """

    def __init__(self, model: TimestralModel, lora_config: LoRAConfig | None = None) -> None:
        super().__init__()
        self.model = model
        self.config = model.config
        self.lora_config = lora_config or LoRAConfig()
        self.quantile_levels = tuple(self.config.quantile_knots)
        self.adapted_modules = inject_lora_adapters(self.model, self.lora_config)

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path = "mistralai/Timestral-5M",
        device: str | torch.device = "cpu",
        lora_config: LoRAConfig | None = None,
        local_files_only: bool = False,
        **kwargs,
    ) -> "BidirectionalTimestralLoRA":
        """Load a pretrained Timestral checkpoint and inject LoRA adapters."""
        model = load_model(
            path_or_repo_id=path_or_repo_id,
            device=device,
            local_files_only=local_files_only,
            **kwargs,
        )
        return cls(model=model, lora_config=lora_config).to(device)

    @property
    def patch_size(self) -> int:
        return self.config.patch_size

    def forward(
        self,
        inputs: Tensor,
        observed: Tensor,
        impute_mask: Tensor,
        group_ids: Tensor | None = None,
    ) -> Tensor:
        """Predict raw space quantiles `(..., T, Q)` for masked positions.

        Args:
            inputs: `(R, T)` or `(B, V, T)` numeric values.
            observed: Boolean mask of genuinely observed entries matching `inputs`.
            impute_mask: Boolean mask of entries hidden from the encoder for reconstruction.
            group_ids: Optional `(R,)` series ids when passing packed `(R, T)` tensors.
        """
        orig_ndim = inputs.dim()
        if orig_ndim == 3:
            b, v, t_orig = inputs.shape
            r = b * v
            x = inputs.reshape(r, t_orig)
            obs = observed.reshape(r, t_orig).bool()
            imp = impute_mask.reshape(r, t_orig).bool()
            g_ids = torch.arange(b, device=inputs.device).repeat_interleave(v)
        elif orig_ndim == 2:
            r, t_orig = inputs.shape
            b, v = r, 1
            x = inputs
            obs = observed.bool()
            imp = impute_mask.bool()
            g_ids = torch.arange(r, device=inputs.device) if group_ids is None else group_ids
        else:
            raise ValueError(f"Expected inputs shaped (R, T) or (B, V, T), got {tuple(inputs.shape)}")

        visible_obs = obs & ~imp & torch.isfinite(x)
        x_clean = torch.where(visible_obs, x, torch.zeros_like(x))

        pad_len = 0
        if t_orig % self.patch_size != 0:
            pad_len = self.patch_size - (t_orig % self.patch_size)
        x_pad, vis_pad = pad_to_patch(x_clean, visible_obs, self.patch_size)
        t_pad = x_pad.shape[-1]
        n_patches = t_pad // self.patch_size

        # Whole row normalization strictly from visible (unmasked) observations
        loc_1, scale_1, is_binary = instance_norm_stats(
            x_pad, vis_pad, minimum_scale=self.config.minimum_scale
        )
        loc = loc_1.expand(r, t_pad)
        scale = scale_1.expand(r, t_pad)
        scaled = apply_affine_asinh_masked(x_pad, loc, scale, vis_pad, use_asinh=False)
        if self.config.use_asinh:
            squashed = scaled.float().asinh().to(scaled.dtype)
            scaled = torch.where(vis_pad & ~is_binary, squashed, scaled)

        x_enc = self.model.representation(scaled, vis_pad)
        x_dec = self.model.representation.forecast_tokens(r, n_patches)

        obs_per_patch = vis_pad.unflatten(-1, (n_patches, self.patch_size)).any(dim=-1)
        eye = torch.eye(n_patches, dtype=torch.bool, device=x_pad.device)

        # Full bidirectional context attention across both left and right observations
        enc_enc = obs_per_patch[:, None, :].expand(r, n_patches, n_patches) | eye[None]
        enc_dec = torch.zeros((r, n_patches, n_patches), dtype=torch.bool, device=x_pad.device)
        dec_enc = obs_per_patch[:, None, :].expand(r, n_patches, n_patches)
        dec_dec = torch.ones((r, n_patches, n_patches), dtype=torch.bool, device=x_pad.device)

        top = torch.cat([enc_enc, enc_dec], dim=2)
        bottom = torch.cat([dec_enc, dec_dec], dim=2)
        time_mask = torch.cat([top, bottom], dim=1).unsqueeze(1)
        if self.config.split_context_horizon_attn:
            time_mask_obj: Tensor | TwoStreamMask = TwoStreamMask(mask=time_mask, enc_len=n_patches)
        else:
            time_mask_obj = time_mask

        variate_mask = build_two_stream_variate_mask(g_ids, obs_per_patch, n_dec=n_patches)
        unique_ids, inverse = torch.unique(g_ids, return_inverse=True)
        first_obs = group_first_observed_patch(obs_per_patch, inverse, unique_ids.numel())[inverse]
        positions = build_two_stream_positions(n_patches, first_obs)

        tokens = torch.cat([x_enc, x_dec], dim=1)
        h = self.model.transformer(tokens, time_mask_obj, variate_mask, positions)
        norm_quantiles = self.model.head(h[:, n_patches:, :])
        raw_quantiles = denormalize_quantiles(
            norm_quantiles,
            loc_1.unsqueeze(-1),
            scale_1.unsqueeze(-1),
            use_asinh=self.config.use_asinh,
        )

        # Strip left padding added for patch alignment
        if pad_len > 0:
            raw_quantiles = raw_quantiles[:, pad_len:, :]

        if orig_ndim == 3:
            return raw_quantiles.reshape(b, v, t_orig, len(self.quantile_levels))
        return raw_quantiles

    def lora_state_dict(self) -> dict[str, Tensor]:
        """Extract only LoRA adapter tensors for compact checkpoint saving."""
        return {name: param.detach().cpu() for name, param in self.named_parameters() if param.requires_grad}

    def save_lora_weights(self, path: str | Path) -> Path:
        """Save LoRA config and trainable adapter tensors to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "lora_config": asdict(self.lora_config),
            "state_dict": self.lora_state_dict(),
        }
        torch.save(payload, out_path)
        return out_path

    def load_lora_weights(self, path: str | Path) -> None:
        """Load LoRA adapter tensors from disk into the current wrapper."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        state = payload["state_dict"]
        params = dict(self.named_parameters())
        missing = [k for k in state if k not in params]
        if missing:
            raise ValueError(f"Checkpoint contains unexpected LoRA keys: {missing[:5]}")
        with torch.no_grad():
            for name, tensor in state.items():
                params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))


def generate_synthetic_series(
    n_series: int = 256,
    length: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Generate diverse multi seasonal synthetic signals for LoRA training or tests."""
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32)
    out = np.empty((n_series, length), dtype=np.float32)
    for i in range(n_series):
        p1 = rng.uniform(16.0, 48.0)
        p2 = rng.uniform(48.0, 128.0)
        a1 = rng.uniform(0.6, 2.5)
        a2 = rng.uniform(0.2, 1.2)
        ph1 = rng.uniform(0.0, 2.0 * np.pi)
        ph2 = rng.uniform(0.0, 2.0 * np.pi)
        slope = rng.uniform(-0.008, 0.008)
        offset = rng.uniform(-10.0, 20.0)
        noise = rng.normal(0.0, rng.uniform(0.03, 0.15), size=length).astype(np.float32)
        out[i] = offset + slope * t + a1 * np.sin(2 * np.pi * t / p1 + ph1) + a2 * np.cos(2 * np.pi * t / p2 + ph2) + noise
    return out


def _sample_block_mask(
    observed: Tensor,
    min_block: int,
    max_block: int,
    n_blocks: int = 1,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample interior contiguous block masks avoiding extreme ends of each series."""
    r, t = observed.shape
    mask = torch.zeros_like(observed, dtype=torch.bool)
    hi_bound = max(1, t - min_block)
    for i in range(r):
        for _ in range(n_blocks):
            b_len = int(torch.randint(min_block, max_block + 1, (1,), generator=generator).item())
            b_len = min(b_len, max(1, t - 16))
            margin = min(16, max(0, (t - b_len) // 4))
            max_start = max(margin, t - margin - b_len)
            start = int(torch.randint(margin, max_start + 1, (1,), generator=generator).item()) if max_start > margin else margin
            end = min(t, start + b_len)
            if hi_bound > 0 and end > start:
                mask[i, start:end] = True
    return mask & observed


def train_bidirectional_imputer(
    model: BidirectionalTimestralLoRA,
    series: np.ndarray | Tensor,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-4,
    weight_decay: float = 1e-2,
    min_block: int = 16,
    max_block: int = 48,
    n_blocks: int = 1,
    grad_clip: float = 1.0,
    seed: int = 42,
    use_amp: bool = True,
) -> list[float]:
    """Train LoRA adapters on random interior block masking with pinball loss."""
    device = next(model.parameters()).device
    data = torch.as_tensor(series, dtype=torch.float32)
    if data.dim() == 1:
        data = data[None, :]
    if data.dim() == 3:
        data = data.reshape(-1, data.shape[-1])

    observed_all = torch.isfinite(data)
    data = torch.where(observed_all, data, torch.zeros_like(data))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    n_samples = data.shape[0]
    steps_per_epoch = max(1, math.ceil(n_samples / max(1, batch_size)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * steps_per_epoch))

    gen = torch.Generator()
    gen.manual_seed(seed)
    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    model.train()
    epoch_losses: list[float] = []

    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=gen)
        running = 0.0
        n_batches = 0

        for start in range(0, n_samples, max(1, batch_size)):
            idx = perm[start : start + max(1, batch_size)]
            bx = data[idx].to(device)
            bobs = observed_all[idx].to(device)
            bimp = _sample_block_mask(bobs.cpu(), min_block=min_block, max_block=max_block, n_blocks=n_blocks, generator=gen).to(device)
            if not bool(bimp.any()):
                continue

            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    preds = model(bx, bobs, bimp)
                    loss = pinball_quantile_loss(preds, bx, bimp, model.quantile_levels)
            else:
                preds = model(bx, bobs, bimp)
                loss = pinball_quantile_loss(preds, bx, bimp, model.quantile_levels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=grad_clip)
            optimizer.step()
            scheduler.step()

            running += float(loss.detach().cpu().item())
            n_batches += 1

        epoch_losses.append(running / max(1, n_batches))

    model.eval()
    return epoch_losses
