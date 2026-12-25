"""Convert a batch of EEG epochs to normalized 2-second windows."""

import math
from fractions import Fraction

import torch
from torch.nn import functional as F


def _to_200(x, rate):
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Sampling frequency must be finite and positive.")
    if rate == 200:
        return x
    from scipy.signal import resample_poly

    ratio = (Fraction(200) / Fraction(str(rate))).limit_denominator(10000)
    if ratio.numerator == 0 or max(ratio.numerator, ratio.denominator) > 10000:
        raise ValueError("Resample this recording to 200 Hz before calling the encoder.")
    arr = resample_poly(x.cpu().numpy(), ratio.numerator, ratio.denominator, axis=-1)
    return torch.as_tensor(arr, dtype=torch.float32, device=x.device)


def _to_160(x):
    # A 4:5 polyphase conversion with zero boundary conditions.
    n = torch.arange(-50, 51, device=x.device, dtype=x.dtype)
    window = torch.kaiser_window(101, periodic=False, beta=5, device=x.device, dtype=x.dtype)
    kernel = torch.sinc(n * 0.2) * 0.2 * window
    kernel = kernel / kernel.sum() * 4
    up = x.new_zeros(*x.shape[:-1], x.shape[-1] * 4)
    up[..., ::4] = x
    y = F.conv1d(up.reshape(-1, 1, up.shape[-1]), kernel[None, None], stride=5, padding=50)
    return y.reshape(*x.shape[:-1], -1)


def windows(signal, rate, admitted):
    """Return normalized samples, sample masks and window lengths for a padded final window."""
    x = torch.as_tensor(signal, device=admitted.device)
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3 or x.shape[1] != admitted.numel() or x.numel() == 0:
        raise ValueError("Expected [batch, channels, samples] or [channels, samples].")
    if x.is_complex() or not x.is_floating_point():
        raise TypeError("EEG must be real floating-point data in microvolts.")
    x = x.float()
    if not torch.isfinite(x).all():
        raise ValueError("Remove invalid samples or leads before inference.")
    x = _to_160(_to_200(x, float(rate)))
    batch, channels, samples = x.shape
    count = (samples + 319) // 320
    x = F.pad(x, (0, 320 * count - samples))
    x = x.view(batch, channels, count, 320).permute(0, 2, 1, 3).reshape(-1, channels, 320)
    lengths = torch.full((count,), 320, device=x.device, dtype=torch.long)
    lengths[-1] = samples - 320 * (count - 1)
    actual = torch.arange(320, device=x.device)[None, :] < lengths[:, None]
    valid = (admitted[None, :, None] & actual[:, None, :]).repeat(batch, 1, 1)
    x = x.double()
    mean = (x * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
    centered = (x - mean) * valid
    n = valid.sum((1, 2), keepdim=True).clamp_min(1)
    scale = (centered.square().sum((1, 2), keepdim=True) / n).sqrt() + 1e-6
    return (centered / scale).float(), valid, lengths
