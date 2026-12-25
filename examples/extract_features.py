"""Extract both DenoLEM representations from a NumPy recording or a synthetic signal."""

import argparse
from pathlib import Path

import numpy as np
import torch

from denolem import DenoLEM
from denolem.model import DEFAULT_MODEL


def load_input(path):
    if path is not None:
        with np.load(path, allow_pickle=False) as data:
            return data["eeg"], data["channels"].tolist(), float(data["sfreq"].item())
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "Cz", "C4", "P3", "P4", "O1", "O2"]
    t = np.arange(900) / 200
    rhythms = 12 * np.sin(2 * np.pi * np.arange(5, 16)[:, None] * t)
    noise = np.random.default_rng(7).normal(0, 2, rhythms.shape)
    print("Synthetic input for the installation check")
    return (rhythms + noise).astype(np.float32), names, 200.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Hub model ID or local weights directory (default: %(default)s)")
    parser.add_argument("--revision", help="Optional Hub commit ID")
    parser.add_argument("--input", type=Path, help="NPZ with eeg, channels and sfreq")
    parser.add_argument("--output", type=Path, help="Destination NPZ for the two feature arrays")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    eeg, channels, rate = load_input(args.input)
    model = DenoLEM.from_pretrained(args.model, revision=args.revision).to(args.device)
    features = {}
    for mode in ("region", "mean"):
        with torch.inference_mode():
            x = model(eeg, channels, sfreq=rate, readout=mode)
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite features. Check input units and amplitudes.")
        features[mode] = x.cpu().numpy()
        print(mode, tuple(x.shape))
    if args.output is not None:
        np.savez(args.output, **features)


if __name__ == "__main__":
    main()
