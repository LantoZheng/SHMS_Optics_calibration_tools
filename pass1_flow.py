"""Reconstruction-guided FP5D representation for pass-1 clustering."""

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, SplineTransformer, StandardScaler
from torch import nn


class Coupling(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", torch.tensor(mask, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 10)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, inverse=False):
        kept = x * self.mask
        log_s, t = self.net(kept).chunk(2, dim=1)
        log_s = 0.65 * torch.tanh(log_s) * (1 - self.mask)
        t = t * (1 - self.mask)
        return kept + (1 - self.mask) * (
            (x - t) * torch.exp(-log_s) if inverse else x * torch.exp(log_s) + t
        )


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        masks = (
            [1, 0, 1, 0, 1],
            [0, 1, 0, 1, 0],
            [1, 1, 0, 0, 1],
            [0, 0, 1, 1, 0],
            [1, 0, 0, 1, 1],
            [0, 1, 1, 0, 0],
        )
        self.layers = nn.ModuleList([Coupling(m) for m in masks])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def fit_pass1_flow(
    fp4, raster_y_adc, reco_targets, *, epochs=80, seed=25521, device="cpu"
):
    """Return flow coordinates, fitted model and preprocessing for the input events.

    reco_targets columns are reconstructed sieve x, sieve y and target y in cm.
    """
    fp4 = np.asarray(fp4, dtype=float)
    raster = np.asarray(raster_y_adc, dtype=float).reshape(-1, 1)
    reco_targets = np.asarray(reco_targets, dtype=float)
    n = len(raster)
    if n < 2 or fp4.shape != (n, 4) or reco_targets.shape != (n, 3):
        raise ValueError(
            "Expected fp4 (n, 4), raster_y_adc (n,) and reco_targets (n, 3)."
        )
    if epochs < 1 or not all(np.isfinite(a).all() for a in (fp4, raster, reco_targets)):
        raise ValueError("Expected finite features and a positive epoch count.")

    condition = make_pipeline(
        SplineTransformer(n_knots=8, degree=3, extrapolation="linear"), Ridge(alpha=2.0)
    )
    corrected = np.column_stack(
        [fp4 - condition.fit(raster, fp4).predict(raster), raster[:, 0]]
    )
    scaler = RobustScaler(quantile_range=(5, 95))
    x = scaler.fit_transform(corrected).astype("f4")
    target_scaler = StandardScaler()
    y = target_scaler.fit_transform(reco_targets).astype("f4")

    with torch.random.fork_rng(
        devices=[torch.device(device)] if str(device).startswith("cuda") else []
    ):
        torch.manual_seed(seed)
        model = Flow().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
            batch_size=2048,
            shuffle=True,
        )
        for _ in range(epochs):
            for batch, targets in loader:
                batch, targets = batch.to(device), targets.to(device)
                latent = model(batch)
                loss = ((latent[:, :3] - targets) ** 2).mean()
                loss += 0.02 * ((latent[:, 3:] - batch[:, 3:]) ** 2).mean()
                if not torch.isfinite(loss):
                    raise ValueError("The FP5D flow fit produced a non-finite loss.")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
    model.eval()
    with torch.no_grad():
        z = np.concatenate(
            [
                model(torch.from_numpy(batch).to(device)).cpu().numpy()
                for batch in np.array_split(x, np.arange(8192, n, 8192))
            ]
        )
    z[:, 3:] *= np.sqrt(0.10)
    return (
        z,
        model,
        {"condition": condition, "scaler": scaler, "target_scaler": target_scaler},
    )
