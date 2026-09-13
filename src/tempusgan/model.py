"""TempusGAN: CNN + linear-attention transformer VAE-GAN for mixed tabular/temporal data.

The architecture matches the model used in the LAI and polysaccharide-coating
experiments: a variational encoder, a conditional decoder/generator, and a
WGAN-GP discriminator with decaying instance noise. Sampling uses an
oversample-and-rank strategy scored by the discriminator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import autograd
from torch.utils.data import DataLoader, TensorDataset


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    except TypeError:
        return OneHotEncoder(sparse=False, handle_unknown="ignore")


class LinearAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.d_head = d_model // nhead
        self.nhead = nhead
        self.qkv_proj = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _phi(x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, length, hidden = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q, k, v = (
            t.view(bsz, length, self.nhead, self.d_head).transpose(1, 2) for t in (q, k, v)
        )
        q, k = self._phi(q), self._phi(k)
        kv = torch.einsum("bhld,bhle->bhde", k, v)
        k_sum = k.sum(dim=2)
        z = 1.0 / (torch.einsum("bhld,bhd->bhl", q, k_sum).unsqueeze(-1) + 1e-6)
        out_heads = torch.einsum("bhld,bhde->bhle", q, kv) * z
        out = out_heads.transpose(1, 2).contiguous().view(bsz, length, hidden)
        return self.out_proj(self.dropout(out))


class LATEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.attn = LinearAttention(d_model, nhead, dropout=dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_ratio * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))


class LATransformer(nn.Module):
    def __init__(self, d_model: int, nhead: int, num_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            [LATEncoderLayer(d_model, nhead, dropout=dropout) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class CNNBlock(nn.Module):
    def __init__(self, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        h = F.gelu(self.bn1(self.conv1(x_t)))
        h = F.gelu(self.bn2(self.conv2(h)))
        return (h + x_t).transpose(1, 2)


class Encoder(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int, nhead: int, num_layers: int):
        super().__init__()
        self.embed = nn.Linear(1, hidden_dim)
        self.cnn = CNNBlock(hidden_dim)
        self.xfmr = LATransformer(hidden_dim, nhead, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(x.transpose(1, 2))
        h = self.norm(self.xfmr(self.cnn(h)))
        h = self.pool(h.transpose(1, 2)).squeeze(-1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        output_dim: int,
        nhead: int,
        cond_dim: int,
        num_layers: int,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.tgt_len = max(8, min(128, output_dim // 4))
        self.cond_proj = nn.Linear(max(1, cond_dim), hidden_dim)
        self.tgt_fc = nn.Linear(latent_dim + cond_dim, hidden_dim * self.tgt_len)
        self.xfmr = LATransformer(hidden_dim, nhead, num_layers=num_layers)
        self.cnn = CNNBlock(hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.to_feat = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        batch = z.size(0)
        cond_in = cond if self.cond_dim > 0 else torch.zeros(batch, 1, device=z.device)
        cond_tok = self.cond_proj(cond_in).unsqueeze(1)
        zc = torch.cat([z, cond], dim=1) if self.cond_dim > 0 else z
        tgt = self.tgt_fc(zc).view(batch, self.tgt_len, self.hidden_dim)
        h = self.xfmr(torch.cat([cond_tok, tgt], dim=1))[:, 1:, :]
        h = self.norm(self.cnn(h))
        h = F.interpolate(
            h.transpose(1, 2), size=self.output_dim, mode="linear", align_corners=False
        )
        return self.to_feat(h)


class Discriminator(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim + cond_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x_cond = torch.cat([x, cond], dim=1) if cond.shape[1] > 0 else x
        return self.model(x_cond)


class TempusGAN:
    """Conditional VAE-WGAN-GP with CNN and linear-attention transformer blocks."""

    def __init__(
        self,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        num_layers: int = 2,
        nhead: int = 8,
        batch_size: int = 64,
        epochs: int = 200,
        encoder_lr: float = 1e-3,
        decoder_lr: float = 1e-3,
        discriminator_lr: float = 2e-3,
        lr_step_size: int = 20,
        lr_gamma: float = 1.0,
        noise_std_start: float = 0.1,
        noise_std_end: float = 0.01,
        critic_iters: int = 5,
        gp_lambda: float = 10.0,
        vae_kl_weight: float = 0.1,
        adv_weight: float = 0.1,
        oversample_factor: int = 3,
        seed: int | None = None,
        verbose: bool = True,
        device: str | None = None,
    ):
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.nhead = nhead
        self.batch_size = batch_size
        self.epochs = epochs
        self.encoder_lr = encoder_lr
        self.decoder_lr = decoder_lr
        self.discriminator_lr = discriminator_lr
        self.lr_step_size = lr_step_size
        self.lr_gamma = lr_gamma
        self.noise_std_start = float(noise_std_start)
        self.noise_std_end = float(noise_std_end)
        self.critic_iters = critic_iters
        self.gp_lambda = gp_lambda
        self.vae_kl_weight = vae_kl_weight
        self.adv_weight = adv_weight
        self.oversample_factor = oversample_factor
        self.seed = seed
        self.verbose = verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.trained = False
        if verbose:
            print(f"[TempusGAN] Using device: {self.device}")

    @classmethod
    def for_lai(cls, **kwargs) -> "TempusGAN":
        defaults = dict(
            hidden_dim=128,
            latent_dim=64,
            num_layers=2,
            nhead=8,
            batch_size=64,
            epochs=200,
            encoder_lr=1e-3,
            decoder_lr=1e-3,
            discriminator_lr=2e-3,
            lr_step_size=20,
            lr_gamma=1.0,
            noise_std_start=0.1,
            noise_std_end=0.01,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def for_coating(cls, **kwargs) -> "TempusGAN":
        defaults = dict(
            hidden_dim=128,
            latent_dim=64,
            num_layers=2,
            nhead=8,
            batch_size=128,
            epochs=1000,
            encoder_lr=1e-4,
            decoder_lr=1e-4,
            discriminator_lr=2e-4,
            lr_step_size=200,
            lr_gamma=0.75,
            noise_std_start=0.1,
            noise_std_end=0.01,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    def _set_seed(self) -> None:
        if self.seed is None:
            return
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _preprocess(self, df: pd.DataFrame, discrete_columns: Sequence[str], is_fit_call: bool):
        if is_fit_call:
            self.discrete_columns = list(discrete_columns)
            self.continuous_columns = [c for c in df.columns if c not in self.discrete_columns]
            self.original_columns = list(df.columns)
            self.onehot_encoders = {}
            self.discrete_column_indices = {}
            self.scaler = StandardScaler() if self.continuous_columns else None
            self.original_discrete_data = (
                df[self.discrete_columns].copy() if self.discrete_columns else pd.DataFrame()
            )

        discrete_data_list, start_idx = [], 0
        for col in self.discrete_columns:
            if is_fit_call:
                ohe = _one_hot_encoder()
                discrete_col = ohe.fit_transform(df[[col]].values)
                self.onehot_encoders[col] = ohe
                self.discrete_column_indices[col] = (start_idx, start_idx + discrete_col.shape[1])
                start_idx += discrete_col.shape[1]
            else:
                discrete_col = self.onehot_encoders[col].transform(df[[col]].values)
            discrete_data_list.append(discrete_col.astype(np.float32))

        discrete_data = (
            np.concatenate(discrete_data_list, axis=1).astype(np.float32)
            if discrete_data_list
            else np.zeros((len(df), 0), dtype=np.float32)
        )
        if is_fit_call:
            self.discrete_dim = discrete_data.shape[1]

        if self.continuous_columns:
            continuous_data = df[self.continuous_columns].values.astype(np.float32)
            continuous_data = (
                self.scaler.fit_transform(continuous_data)
                if is_fit_call
                else self.scaler.transform(continuous_data)
            )
        else:
            continuous_data = np.zeros((len(df), 0), dtype=np.float32)

        if is_fit_call:
            self.continuous_dim = continuous_data.shape[1]

        all_data = np.concatenate([discrete_data, continuous_data], axis=1).astype(np.float32)
        if is_fit_call:
            self.data_dim = all_data.shape[1]
        return all_data

    def _inverse_transform(self, X: np.ndarray) -> pd.DataFrame:
        out_df = pd.DataFrame()
        for col in self.discrete_columns:
            start_idx, end_idx = self.discrete_column_indices[col]
            one_hot_slice = np.zeros((X.shape[0], end_idx - start_idx), dtype=np.float32)
            one_hot_slice[np.arange(X.shape[0]), X[:, start_idx:end_idx].argmax(1)] = 1
            inv_data = self.onehot_encoders[col].inverse_transform(one_hot_slice)
            out_df[col] = inv_data.flatten()
        if self.continuous_columns:
            inv_cont = self.scaler.inverse_transform(X[:, self.discrete_dim :])
            for i, col in enumerate(self.continuous_columns):
                out_df[col] = inv_cont[:, i]
        return out_df[self.original_columns]

    def _sample_realistic_conditions(self, n_samples: int) -> torch.Tensor:
        if self.discrete_dim == 0:
            return torch.zeros(n_samples, 0, device=self.device)
        if len(self.original_discrete_data) == 0:
            return torch.zeros(n_samples, self.discrete_dim, device=self.device)
        idx = np.random.choice(len(self.original_discrete_data), n_samples, replace=True)
        sampled = self.original_discrete_data.iloc[idx].reset_index(drop=True)
        parts = [
            self.onehot_encoders[col].transform(sampled[[col]].values).astype(np.float32)
            for col in self.discrete_columns
        ]
        return torch.tensor(np.concatenate(parts, axis=1), device=self.device, dtype=torch.float32)

    def _instance_noise_std(self, epoch_idx: int) -> float:
        if self.epochs <= 1:
            return self.noise_std_end
        t = epoch_idx / (self.epochs - 1)
        return (1 - t) * self.noise_std_start + t * self.noise_std_end

    @staticmethod
    def _add_instance_noise(x: torch.Tensor, std: float) -> torch.Tensor:
        if std <= 0.0:
            return x
        return x + torch.randn_like(x) * std

    def fit(self, train_data: pd.DataFrame, discrete_columns: Iterable[str] | None = None) -> "TempusGAN":
        self._set_seed()
        discrete_columns = list(discrete_columns or [])
        X = self._preprocess(train_data, discrete_columns, is_fit_call=True)
        tensor = torch.tensor(X, dtype=torch.float32)
        drop_last = len(tensor) >= self.batch_size
        loader = DataLoader(
            TensorDataset(tensor),
            batch_size=min(self.batch_size, max(1, len(tensor))),
            shuffle=True,
            drop_last=drop_last,
        )

        self.encoder = Encoder(self.hidden_dim, self.latent_dim, self.nhead, self.num_layers).to(self.device)
        self.decoder = Decoder(
            self.latent_dim, self.hidden_dim, self.data_dim, self.nhead, self.discrete_dim, self.num_layers
        ).to(self.device)
        self.discriminator = Discriminator(self.data_dim, self.hidden_dim, self.discrete_dim).to(self.device)

        opt_e = optim.Adam(self.encoder.parameters(), lr=self.encoder_lr)
        opt_d = optim.Adam(self.decoder.parameters(), lr=self.decoder_lr)
        opt_disc = optim.Adam(self.discriminator.parameters(), lr=self.discriminator_lr)
        sch_e = optim.lr_scheduler.StepLR(opt_e, step_size=self.lr_step_size, gamma=self.lr_gamma)
        sch_d = optim.lr_scheduler.StepLR(opt_d, step_size=self.lr_step_size, gamma=self.lr_gamma)
        sch_disc = optim.lr_scheduler.StepLR(opt_disc, step_size=self.lr_step_size, gamma=self.lr_gamma)

        d_loss = g_adv_loss = vae_loss = torch.tensor(0.0)
        for epoch in range(self.epochs):
            inst_noise_std = self._instance_noise_std(epoch)
            for i, (x_batch,) in enumerate(loader):
                x = x_batch.to(self.device)
                batch = x.size(0)
                x_seq = x.unsqueeze(1)
                cond_real = (
                    x[:, : self.discrete_dim]
                    if self.discrete_dim > 0
                    else torch.zeros(batch, 0, device=self.device)
                )

                opt_disc.zero_grad()
                d_real = self.discriminator(self._add_instance_noise(x, inst_noise_std), cond_real)
                with torch.no_grad():
                    z_fake = torch.randn(batch, self.latent_dim, device=self.device)
                    cond_fake = self._sample_realistic_conditions(batch)
                    x_fake = self.decoder(z_fake, cond_fake).squeeze(1).detach()
                d_fake = self.discriminator(self._add_instance_noise(x_fake, inst_noise_std), cond_fake)

                alpha = torch.rand(batch, 1, device=self.device)
                x_hat = (alpha * x.data + (1 - alpha) * x_fake.data).requires_grad_(True)
                cond_hat = (
                    (alpha * cond_real.data + (1 - alpha) * cond_fake.data)
                    if self.discrete_dim > 0
                    else cond_real
                )
                d_hat = self.discriminator(x_hat, cond_hat)
                gradients = autograd.grad(
                    outputs=d_hat.sum(),
                    inputs=x_hat,
                    create_graph=True,
                    retain_graph=True,
                    only_inputs=True,
                )[0]
                gradient_penalty = self.gp_lambda * ((gradients.view(batch, -1).norm(2, dim=1) - 1) ** 2).mean()
                d_loss = torch.mean(d_fake) - torch.mean(d_real) + gradient_penalty
                d_loss.backward()
                opt_disc.step()

                if i % self.critic_iters == 0:
                    opt_e.zero_grad()
                    opt_d.zero_grad()
                    mu, logvar = self.encoder(x_seq)
                    z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
                    x_rec = self.decoder(z, cond_real).squeeze(1)

                    recon_loss = x.new_zeros(())
                    if self.discrete_dim > 0:
                        recon_loss = recon_loss + F.binary_cross_entropy_with_logits(
                            x_rec[:, : self.discrete_dim], x[:, : self.discrete_dim]
                        )
                    if self.continuous_dim > 0:
                        recon_loss = recon_loss + F.mse_loss(
                            x_rec[:, self.discrete_dim :], x[:, self.discrete_dim :]
                        )
                    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch
                    vae_loss = recon_loss + self.vae_kl_weight * kl_loss

                    z_fake_g = torch.randn(batch, self.latent_dim, device=self.device)
                    cond_fake_g = self._sample_realistic_conditions(batch)
                    x_fake_g = self.decoder(z_fake_g, cond_fake_g).squeeze(1)
                    g_adv_loss = -self.discriminator(x_fake_g, cond_fake_g).mean()
                    (vae_loss + self.adv_weight * g_adv_loss).backward()
                    opt_e.step()
                    opt_d.step()

            sch_e.step()
            sch_d.step()
            sch_disc.step()
            if self.verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
                print(
                    f"Epoch {epoch + 1}/{self.epochs} | "
                    f"D Loss: {float(d_loss):.4f} | "
                    f"G Adv Loss: {float(g_adv_loss):.4f} | "
                    f"VAE Loss: {float(vae_loss):.4f} | "
                    f"Noise std: {inst_noise_std:.4f}"
                )

        self.trained = True
        return self

    def sample(self, n: int = 100) -> pd.DataFrame:
        if not self.trained:
            raise RuntimeError("Model must be trained first.")
        self.decoder.eval()
        self.discriminator.eval()
        n = int(n)
        m = max(n, int(n * self.oversample_factor))
        if self.verbose:
            print(f"Generating {n} synthetic samples (oversample-and-rank, pool={m})...")
        with torch.no_grad():
            z = torch.randn(m, self.latent_dim, device=self.device)
            cond_samples = self._sample_realistic_conditions(m)
            x_gen = self.decoder(z, cond_samples).squeeze(1)
            scores = self.discriminator(x_gen, cond_samples).reshape(-1)
            _, top_indices = torch.topk(scores, n)
            x_best = x_gen[top_indices]
        return self._inverse_transform(x_best.cpu().numpy())

    def save(self, path: str | Path) -> None:
        if not self.trained:
            raise RuntimeError("Nothing to save: call fit() first.")
        config_keys = (
            "hidden_dim",
            "latent_dim",
            "num_layers",
            "nhead",
            "batch_size",
            "epochs",
            "encoder_lr",
            "decoder_lr",
            "discriminator_lr",
            "lr_step_size",
            "lr_gamma",
            "noise_std_start",
            "noise_std_end",
            "critic_iters",
            "gp_lambda",
            "vae_kl_weight",
            "adv_weight",
            "oversample_factor",
            "seed",
        )
        payload = {
            "state": {
                "encoder": self.encoder.state_dict(),
                "decoder": self.decoder.state_dict(),
                "discriminator": self.discriminator.state_dict(),
            },
            "config": {k: getattr(self, k) for k in config_keys},
            "preprocessors": {
                "discrete_columns": self.discrete_columns,
                "continuous_columns": self.continuous_columns,
                "original_columns": self.original_columns,
                "onehot_encoders": self.onehot_encoders,
                "discrete_column_indices": self.discrete_column_indices,
                "scaler": self.scaler,
                "original_discrete_data": self.original_discrete_data,
                "discrete_dim": self.discrete_dim,
                "continuous_dim": self.continuous_dim,
                "data_dim": self.data_dim,
            },
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "TempusGAN":
        payload = torch.load(path, map_location=device or "cpu", weights_only=False)
        model = cls(device=device, verbose=False, **payload["config"])
        for key, value in payload["preprocessors"].items():
            setattr(model, key, value)
        model.encoder = Encoder(model.hidden_dim, model.latent_dim, model.nhead, model.num_layers).to(
            model.device
        )
        model.decoder = Decoder(
            model.latent_dim,
            model.hidden_dim,
            model.data_dim,
            model.nhead,
            model.discrete_dim,
            model.num_layers,
        ).to(model.device)
        model.discriminator = Discriminator(model.data_dim, model.hidden_dim, model.discrete_dim).to(
            model.device
        )
        model.encoder.load_state_dict(payload["state"]["encoder"])
        model.decoder.load_state_dict(payload["state"]["decoder"])
        model.discriminator.load_state_dict(payload["state"]["discriminator"])
        model.trained = True
        return model


TempusGan = TempusGAN
