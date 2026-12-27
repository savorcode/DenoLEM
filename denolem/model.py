"""DenoLEM encoder and fixed feature readouts."""

import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .montage import resolve_montage
from .preprocess import windows
from .readout import READOUT_DIMS, pool_tokens


DEFAULT_MODEL = "Savorcode/DenoLEM"

# The original encoder is also usable with a metadata-only config.
_ENCODER_SHA256 = "b64f47d0cced7e1e2d1e1ef064f238c01eabfa512032b3213f2a48b9a017a4b7"
_FORMAT = {
    "format_version": 1,
    "hidden_size": 768, "num_hidden_layers": 14, "num_attention_heads": 12,
    "num_global_heads": 4, "intermediate_size": 3072, "conv_width": 32,
    "num_regions": 20, "temporal_patches": 4, "window_samples": 320,
    "sampling_rate": 160, "input_sampling_rate": 200, "montage": "standard_1005",
}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _files(source, revision, local_files_only):
    folder = Path(source).expanduser()
    if folder.is_dir():
        if revision is not None:
            raise ValueError("A revision applies only to a Hub repository.")
        return folder / "config.json", folder / "model.safetensors"

    from huggingface_hub import hf_hub_download

    def get(filename, rev):
        return Path(hf_hub_download(repo_id=str(source), filename=filename,
                                    revision=rev, local_files_only=local_files_only))

    config = get("config.json", revision)
    # Pin the weights to the snapshot of the downloaded configuration.
    commit = config.parent.name
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise RuntimeError("Expected a versioned Hub snapshot.")
    return config, get("model.safetensors", commit)


class TemporalEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 15, stride=4, padding=7), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.GELU(),
        )
        self.proj = nn.Linear(320, 768)

    def forward(self, patches):
        return self.proj(self.net(patches.unsqueeze(1)).flatten(1))


class SpatialTokenizer(nn.Module):
    """Pool electrodes separately for each functional group and half-second patch."""

    def __init__(self):
        super().__init__()
        self.chan_embed = TemporalEmbedding()
        self.pos_mlp = nn.Sequential(nn.Linear(3, 768), nn.GELU(), nn.Linear(768, 768))
        self.region_query = nn.Parameter(torch.zeros(20, 768))
        self.key = nn.Linear(768, 768)
        self.value = nn.Linear(768, 768)
        self.norm = nn.LayerNorm(768)

    def forward(self, x, valid, positions, membership):
        b, c, _ = x.shape
        h = self.chan_embed(x.reshape(b * c * 4, 80)).reshape(b, c, 4, 768)
        xyz = torch.where(valid.any(-1, keepdim=True), positions, 0.0)
        h = h + self.pos_mlp(xyz * 10.0).unsqueeze(2)
        query = self.region_query
        scores = torch.einsum("md,bcnd->bmnc", query @ self.key.weight, h)
        scores = (scores + (query @ self.key.bias)[None, :, None, None]) * (768 ** -0.5)
        present = valid.reshape(b, c, 4, 80).any(-1).transpose(1, 2)
        allowed = (membership[None, :, None, :] > 0) & present[:, None, :, :]
        keep = allowed.any(-1)
        scores = scores.masked_fill(~allowed, -torch.inf)
        scores = torch.where(keep.unsqueeze(-1), scores, torch.zeros_like(scores))
        weights = scores.softmax(-1).masked_fill(~allowed, 0.0)
        pooled = torch.einsum("bmnc,bcnd->bmnd", weights, h)
        values = F.linear(pooled, self.value.weight) + self.value.bias * weights.sum(-1, keepdim=True)
        return self.norm(values.reshape(b, 80, 768)), keep.reshape(b, 80)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304)
        self.proj = nn.Linear(768, 768)

    def forward(self, x, bias):
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(*qkv.unbind(), attn_mask=bias)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(768)
        self.mlp = nn.Sequential(nn.Linear(768, 3072), nn.GELU(), nn.Linear(3072, 768))

    def forward(self, x, bias):
        x = x + self.attn(self.norm1(x), bias)
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(14))
        self.norm = nn.LayerNorm(768)
        idx = torch.arange(80)
        spatial = idx[:, None] % 4 == idx[None, :] % 4
        temporal = idx[:, None] // 4 == idx[None, :] // 4
        full = torch.ones_like(spatial)
        layout = [spatial] * 4 + [full] * 2 + [temporal] * 4 + [full] * 2
        self.register_buffer("layout", torch.stack(layout), persistent=False)

    def forward(self, x, keep):
        allowed = self.layout & keep[:, None, None, :] & keep[:, None, :, None]
        # Keep one finite logit per empty query and zero its output after each block.
        allowed |= torch.eye(80, device=x.device, dtype=torch.bool)[None, None]
        bias = torch.zeros_like(allowed, dtype=x.dtype).masked_fill_(~allowed, -torch.inf)
        invalid = ~keep.unsqueeze(-1)
        x = x.masked_fill(invalid, 0.0)
        for block in self.blocks:
            x = block(x, bias).masked_fill(invalid, 0.0)
        return self.norm(x).masked_fill(invalid, 0.0)


class DenoLEM(nn.Module):
    """Load with from_pretrained(), then pass batched EEG in microvolts and channel names."""

    def __init__(self):
        super().__init__()
        self.tokenizer = SpatialTokenizer()
        self.pos_region = nn.Parameter(torch.zeros(20, 768))
        self.pos_time = nn.Parameter(torch.zeros(4, 768))
        self.encoder = Encoder()

    @classmethod
    def from_pretrained(cls, source=DEFAULT_MODEL, *, revision=None, local_files_only=False):
        """Load a model directory or Hub repository. No remote Python code is executed."""
        cfg_path, weights = _files(source, revision, local_files_only)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError("Expected a JSON configuration object.")
        digest = cfg.get("weight_sha256", _ENCODER_SHA256)
        if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid weight_sha256 in config.json.")
        # A sparse config is safe only for the exact verified release.
        for key, value in _FORMAT.items():
            if digest == _ENCODER_SHA256 and key not in cfg:
                continue
            if cfg.get(key) != value:
                raise ValueError(f"Incompatible DenoLEM configuration for {key}.")
        if _sha256(weights) != digest:
            raise ValueError("The weights do not match config.json.")
        state = load_file(str(weights), device="cpu")
        if any(t.dtype != torch.float32 for t in state.values()):
            raise ValueError("Expected float32 tensors.")
        model = cls()
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    def forward(self, eeg, channel_names, *, sfreq=200, readout="region_std"):
        """Extract one vector per trial from EEG in microvolts.

        The default concatenates 15,360 regional features with their 15,360
        temporal standard deviations. Pass region or mean for the smaller vectors.
        """
        if readout not in READOUT_DIMS:
            raise ValueError(f"Unknown readout {readout!r}. Choose from {tuple(READOUT_DIMS)}.")
        device = self.pos_region.device
        xyz, membership, admitted = (t.to(device) for t in resolve_montage(channel_names))
        x, valid, lengths = windows(eeg, sfreq, admitted)
        pos = (self.pos_region[:, None] + self.pos_time[None, :]).reshape(1, 80, 768)
        states, masks = [], []
        for i in range(0, len(x), 8):
            tokens, keep = self.tokenizer(x[i:i + 8], valid[i:i + 8], xyz, membership)
            states.append(self.encoder(tokens + pos, keep))
            masks.append(keep)
        # Restore the trial axis before pooling across window boundaries.
        z = torch.cat(states).reshape(-1, len(lengths), 20, 4, 768)
        seen = torch.cat(masks).reshape(-1, len(lengths), 20, 4)
        return pool_tokens(z, seen, lengths, readout)
