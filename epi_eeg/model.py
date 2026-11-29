"""EPI encoder: a channel-independent 1-D Hiera that embeds every EEG channel on its own,
adds a coordinate positional encoding, and mean-pools channels into one 768-d vector.

Two input paths, matching the paper:
  embed_regions    (N, 6, T) regional averages (Frontal, Central, Temporal-L, Temporal-R,
                   Parietal, Occipital), as in pretraining and the internal clinical benchmark.
  embed_electrodes (N, E, T) individual electrodes at their 10-05 coordinates, as in the
                   public 21-task benchmark.
Input is volts at 250 Hz (see epi_eeg.preprocessing). Each channel is z-scored internally,
so absolute scale does not matter.
"""
import json, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .hiera import Hiera, MaskedAutoencoderHiera

# 19 standard 10-20 electrodes on the unit sphere, used to place the 6 pretraining regions.
_ELEC_COORDS = torch.tensor([
    [-0.31, 0.95, -0.03], [0.31, 0.95, -0.03], [-0.47, 0.59, 0.66], [0.47, 0.59, 0.66],
    [-0.71, 0.0, 0.71], [0.71, 0.0, 0.71], [-0.47, -0.59, 0.66], [0.47, -0.59, 0.66],
    [-0.31, -0.95, -0.03], [0.31, -0.95, -0.03], [-0.81, 0.59, -0.03], [0.81, 0.59, -0.03],
    [-1.0, 0.0, -0.03], [1.0, 0.0, -0.03], [-0.81, -0.59, -0.03], [0.81, -0.59, -0.03],
    [0.0, 0.72, 0.69], [0.0, 0.0, 1.0], [0.0, -0.72, 0.69]], dtype=torch.float32)
_REGION_ELECS = [[0, 1, 2, 3, 10, 11, 16], [4, 5, 17], [12, 14], [13, 15], [6, 7, 18], [8, 9]]
REGION_COORDS = torch.stack([_ELEC_COORDS[i].mean(0) for i in _REGION_ELECS])  # (6, 3)
REGIONS = ("Frontal", "Central", "Temporal_Left", "Temporal_Right", "Parietal", "Occipital")


class CoordPE(nn.Module):
    """REVE-style positional encoding restricted to 3-D: LayerNorm(Fourier3D(c) + MLP(c))."""
    def __init__(self, edim, freqs=4, margin=0.4):
        super().__init__()
        self.edim, self.freqs, self.margin = edim, freqs, margin
        self.mlp = nn.Sequential(nn.Linear(3, edim, bias=False), nn.GELU(), nn.LayerNorm(edim))
        self.ln = nn.LayerNorm(edim)

    def _fourier(self, pos):
        n = pos.shape[0]; f = torch.arange(self.freqs, device=pos.device, dtype=pos.dtype)
        width = 1 + 2 * self.margin; p = (pos + self.margin)[:, None, None, None, :]
        loc = (p[..., 0] * (2 * math.pi * f[:, None, None] / width) + p[..., 1] * (2 * math.pi * f[:, None] / width)
               + p[..., 2] * (2 * math.pi * f / width))
        loc = loc.reshape(n, -1)[:, : self.edim // 2]
        return torch.cat([torch.cos(loc), torch.sin(loc)], dim=-1)

    def forward(self, coords):                     # coords (N, 3) in [-1, 1]
        c = (coords + 1) / 2
        return self.ln(self._fourier(c) + self.mlp(c))


class EPIEncoder(nn.Module):
    def __init__(self, size="base", patch_len=125, t_crop=7500, mu_size=8, q_pool=2, coord_freqs=4, n_regions=6, n_modalities=1):
        super().__init__()
        dim, heads, stages = {"base": (96, 1, (2, 3, 16, 3))}[size]
        unit = patch_len * mu_size
        self.padded_T = ((t_crop + unit - 1) // unit) * unit
        enc = MaskedAutoencoderHiera(in_chans=1, input_size=(self.padded_T,), patch_kernel=(patch_len,), patch_stride=(patch_len,),
                                     patch_padding=(0,), embed_dim=dim, num_heads=heads, stages=stages, q_pool=q_pool, q_stride=(2,),
                                     mask_unit_size=(mu_size,), mask_unit_attn=(True, True, False, False))
        for attr in ("decoder_embed", "mask_token", "decoder_pos_embed", "decoder_blocks", "decoder_norm", "decoder_pred",
                     "multi_scale_fusion_heads", "encoder_norm"):
            if hasattr(enc, attr): delattr(enc, attr)
        self.final_dim = enc.blocks[-1].dim_out
        enc.final_norm = nn.LayerNorm(self.final_dim, eps=1e-6)
        self.target_encoder = enc
        self.n_mu = enc.mask_spatial_shape[0]
        self.n_regions = n_regions
        self.coord_pe = CoordPE(dim, coord_freqs)
        self.modality_pe = nn.Parameter(torch.zeros(n_modalities, dim))   # auxiliary-modality slot; unused by the released models
        self.register_buffer("region_coords", REGION_COORDS.clone(), persistent=False)
        self._pe = None
        enc.patch_embed.register_forward_hook(lambda m, i, out: out if self._pe is None else out + self._pe.unsqueeze(1))

    # ---- core: (B*C, 1, T) single channels + (B*C, 3) coords -> (B*C, D)
    def _encode_channels(self, x, coords):
        x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)       # per-channel z-score
        T, P = x.shape[-1], self.padded_T
        real_frac = min(T, P) / P
        if T > P: s = (T - P) // 2; x = x[..., s:s + P]                                      # centre-crop, rate preserved
        elif T < P: x = F.pad(x, (0, P - T))                                                  # zero-pad the tail
        self._pe = self.coord_pe(coords)
        try:
            mask = torch.ones(x.shape[0], self.n_mu, device=x.device, dtype=torch.bool)
            _, interm = Hiera.forward(self.target_encoder, x, mask, return_intermediates=True)
            feat = self.target_encoder.final_norm(interm[-1].reshape(x.shape[0], -1, self.final_dim))
            feat = F.layer_norm(feat, (feat.shape[-1],))
            if real_frac < 0.999: feat = feat[:, : max(1, int(math.ceil(feat.shape[1] * real_frac)))]  # pool real tokens only
            return feat.mean(1)
        finally:
            self._pe = None

    @torch.no_grad()
    def forward(self, x, coords, pool=True):
        """x (B, C, T) volts @ 250 Hz, coords (C, 3) -> (B, D) or (B, C, D) with pool=False."""
        B, C, T = x.shape
        e = self._encode_channels(x.reshape(B * C, 1, T).float(), coords.to(x.device).float().repeat(B, 1)).reshape(B, C, -1)
        return e.mean(1) if pool else e

    def embed_regions(self, x, batch_size=64, pool=True):
        """(N, >=6, T) regional averages in REGIONS order (extra EOG/ECG channels are ignored)."""
        x = _as_tensor(x)[:, : self.n_regions]
        return _batched(lambda b: self(b, self.region_coords, pool), x, batch_size, self.device)

    def embed_electrodes(self, x, coords, batch_size=16, pool=True):
        """(N, E, T) single electrodes + (E, 3) coords from epi_eeg.electrode_coords(names)."""
        c = torch.as_tensor(np.asarray(coords), dtype=torch.float32)
        return _batched(lambda b: self(b, c, pool), _as_tensor(x), batch_size, self.device)

    @property
    def device(self):
        return next(self.parameters()).device

    @classmethod
    def from_files(cls, weights, config, device=None):
        from safetensors.torch import load_file
        cfg = json.load(open(config)) if isinstance(config, str) else config
        m = cls(**cfg["architecture"])
        sd = load_file(weights)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
        return m.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()


def _as_tensor(x):
    return x if torch.is_tensor(x) else torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


def _batched(fn, x, bs, device):
    return np.concatenate([fn(x[i:i + bs].to(device)).cpu().numpy() for i in range(0, len(x), bs)])
