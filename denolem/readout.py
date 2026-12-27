"""Pool final normalized tokens for each trial independently."""

import torch


READOUT_DIMS = {"region_std": 30720, "region": 15360, "mean": 768}


def temporal_std(tokens, valid):
    """Population SD per region and feature over valid half-second tokens."""
    mask = valid.unsqueeze(-1)
    count = valid.sum((1, 3)).unsqueeze(-1)
    scale = count.clamp_min(1)
    mean = tokens.masked_fill(~mask, 0.0).sum((1, 3)) / scale
    residual = (tokens - mean[:, None, :, None, :]).masked_fill(~mask, 0.0)
    variance = residual.square().sum((1, 3)) / scale
    # Use a finite derivative at zero for absent or constant features.
    zero = (count < 2) | (variance <= 0)
    return variance.masked_fill(zero, 1.0).sqrt().masked_fill(zero, 0.0)


def pool_tokens(tokens, valid, lengths, readout):
    """Pool [batch, windows, regions, blocks, width] with sample counts per window."""
    tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0.0)
    if readout == "mean":
        per_window = tokens.flatten(2, 3).sum(2) / valid.sum((2, 3)).clamp_min(1).unsqueeze(-1)
        return (per_window * lengths[None, :, None]).sum(1) / lengths.sum()

    regional = tokens.sum(3) / valid.sum(3).clamp_min(1).unsqueeze(-1)
    weight = (valid.any(3).float() * lengths[None, :, None]).unsqueeze(-1)
    region = ((regional * weight).sum(1) / weight.sum(1).clamp_min(1e-6)).flatten(1)
    if readout == "region":
        return region
    if readout == "region_std":
        return torch.cat((region, temporal_std(tokens, valid).flatten(1)), dim=1)
    raise ValueError(f"Unknown readout {readout!r}. Choose from {tuple(READOUT_DIMS)}.")
