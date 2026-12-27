"""Extract DenoLEM features from an NPZ recording or a synthetic example."""

import argparse
from pathlib import Path

import numpy as np
import torch

from denolem import DenoLEM, READOUT_DIMS, make_bipolar
from denolem.model import DEFAULT_MODEL


def load_input(path, bipolar):
    if path:
        with np.load(path, allow_pickle=False) as data:
            return data["eeg"], data["channels"].tolist(), float(data["sfreq"].item())

    names = ["Fpz", "Cz", "Pz", "Oz", "T7", "T8"]
    t = np.arange(900) / 200
    rhythms = 12 * np.sin(2 * np.pi * np.arange(6, 12)[:, None] * t)
    noise = np.random.default_rng(7).normal(0, 2, rhythms.shape)
    eeg = (rhythms + noise).astype(np.float32)
    if bipolar:
        eeg, names = make_bipolar(eeg, names, [("Fpz", "Cz"), ("Pz", "Oz")])
    return eeg, names, 200.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hub ID or model directory")
    parser.add_argument("--revision", help="Optional Hub commit")
    parser.add_argument("--readout", choices=READOUT_DIMS, default="region_std")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="NPZ containing eeg, channels and sfreq")
    source.add_argument("--bipolar", action="store_true", help="Use a synthetic bipolar montage")
    parser.add_argument("--output", type=Path, help="Write the selected features to an NPZ file")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    eeg, channels, rate = load_input(args.input, args.bipolar)
    model = DenoLEM.from_pretrained(args.model, revision=args.revision).to(args.device)
    with torch.inference_mode():
        y = model(eeg, channels, sfreq=rate, readout=args.readout)
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite features. Check input units and amplitudes.")
    print("DenoLEM", args.readout, tuple(y.shape))
    if args.output:
        np.savez(args.output, **{args.readout: y.cpu().numpy()})


if __name__ == "__main__":
    main()
