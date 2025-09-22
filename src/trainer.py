# finetune_trainer.py
import torch
from torch.utils.data import DataLoader
from dataset import HyperDataset
import timesfm
import numpy as np
from sklearn.metrics import mean_absolute_error
from timesfm.torch import util as tfm_util


def forecast_prefill_torch(mod: torch.nn.Module, series_t: torch.Tensor, horizon: int) -> torch.Tensor:
    """Differentiable prefill-only forecast using the internal torch module.

    Assumes horizon <= mod.o (i.e., 128 for 2.5 200M). Returns the point forecast
    (quantile index `mod.aridx`) as a 1D tensor of length `horizon` on the model device.
    """
    device = mod.device
    p = mod.p
    o = mod.o
    q = mod.q

    x = series_t.to(device=device, dtype=torch.float32)
    # Build mask and pad to patch multiple on the front if needed
    mask = torch.zeros_like(x, dtype=torch.bool, device=device)
    len_front_mask = p - (x.shape[0] % p)
    if len_front_mask < p:
        x = torch.cat([torch.zeros(len_front_mask, dtype=torch.float32, device=device), x], dim=0)
        mask = torch.cat([torch.ones(len_front_mask, dtype=torch.bool, device=device), mask], dim=0)

    # Patchify
    x = x[None, ...]  # (1, L)
    mask = mask[None, ...]
    patched_inputs = torch.reshape(x, (1, -1, p))
    patched_masks = torch.reshape(mask, (1, -1, p))

    # Running stats over input patches
    batch_size, num_input_patches, _ = patched_inputs.shape
    n = torch.zeros(batch_size, device=device)
    mu = torch.zeros(batch_size, device=device)
    sigma = torch.zeros(batch_size, device=device)
    patch_mu = []
    patch_sigma = []
    for i in range(num_input_patches):
        (n, mu, sigma), _ = tfm_util.update_running_stats(
            n, mu, sigma, patched_inputs[:, i], patched_masks[:, i]
        )
        patch_mu.append(mu)
        patch_sigma.append(sigma)
    context_mu = torch.stack(patch_mu, dim=1)
    context_sigma = torch.stack(patch_sigma, dim=1)

    # Normalize, forward, and renormalize
    normed_inputs = tfm_util.revin(patched_inputs, context_mu, context_sigma, reverse=False)
    normed_inputs = torch.where(patched_masks, 0.0, normed_inputs)
    (_, _, normed_outputs, _), _ = mod(normed_inputs, patched_masks, None)
    renormed_outputs = torch.reshape(
        tfm_util.revin(normed_outputs, context_mu, context_sigma, reverse=True),
        (batch_size, -1, o, q),
    )

    # Use last patch's outputs and take the requested horizon
    full_forecast = renormed_outputs[:, -1, :, :]
    full_forecast = full_forecast[:, :horizon, :]
    point_forecast = full_forecast[..., mod.aridx].squeeze(0)
    return point_forecast

def main():
    # Dataset
    dataset = HyperDataset(root="processed", context_len=512, step_len=64)
    loader = DataLoader(dataset, batch_size=4, num_workers=2)

    # Model (PyTorch backbone)
    model = timesfm.TimesFM_2p5_200M_torch()
    model.load_checkpoint()
    model.compile(
        timesfm.ForecastConfig(
            max_context=10000,
            max_horizon=256,
            normalize_inputs=True,
        )
    )

    # Optimizer for fine-tuning
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=1e-5)
    loss_fn = torch.nn.MSELoss()

    # Small training loop
    for epoch in range(2):  # only a couple of passes for “slight” training
        for i, (ctx, tgt) in enumerate(loader):
            B, L, F = ctx.shape
            losses = []

            # Fine-tune per feature
            for b in range(B):
                for f in range(F):
                    series_t = ctx[b, :, f]
                    target = tgt[b, :, f].numpy()

                    # Forward through model (torch-differentiable)
                    pred = forecast_prefill_torch(model.model, series_t, horizon=len(target))

                    # Compute loss
                    t = torch.tensor(target, dtype=pred.dtype, device=pred.device)
                    loss = loss_fn(pred, t)
                    losses.append(loss)

            if not losses:
                continue

            # Backprop
            loss = torch.stack(losses).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(f"Epoch {epoch} Iter {i} | Train Loss {loss.item():.4f}")
            if i >= 50:  # stop early for demo
                break

    # Quick evaluation
    with torch.no_grad():
        for i, (ctx, tgt) in enumerate(loader):
            ctx_np = ctx.numpy()
            B, L, F = ctx_np.shape
            maes = []
            for b in range(B):
                for f in range(F):
                    series = ctx_np[b, :, f]
                    target = tgt[b, :, f].numpy()
                    point_forecast, _ = model.forecast(
                        horizon=len(target),
                        inputs=[series],
                    )
                    pred = point_forecast[0]
                    maes.append(mean_absolute_error(target, pred))
            print(f"Eval Batch {i}: MAE={np.mean(maes):.4f}")
            if i >= 5:
                break


if __name__ == "__main__":
    main()
