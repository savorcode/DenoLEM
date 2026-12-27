"""Named scalp electrodes and the 20 spatial groups in encoder output order."""

import re
import warnings
from functools import lru_cache

import mne
import numpy as np
import torch


GROUPS = (
    "anterior_prefrontal_L", "inferior_frontal_L",
    "anterior_prefrontal_R", "inferior_frontal_R",
    "dorsolateral_prefrontal_L", "lateral_premotor_L",
    "dorsolateral_prefrontal_R", "lateral_premotor_R",
    "medial_sensorimotor_L", "lateral_sensorimotor_L",
    "medial_sensorimotor_R", "lateral_sensorimotor_R",
    "medial_parietal_L", "lateral_parietal_L",
    "medial_parietal_R", "lateral_parietal_R",
    "occipital_L", "temporal_L", "occipital_R", "temporal_R",
)
_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
_REFERENCES = {"M1", "M2", "A1", "A2", "REF", "LE", "RE", "AVG",
               "AVERAGE", "CAR", "AR", "LINKEDMASTOIDS"}


def _anchor_groups(name):
    match = re.fullmatch(r"([A-Z]+)(Z|[0-9]+)", name)
    if not match or name in _ALIASES:
        return ()
    prefix, suffix = match.groups()
    index = 0 if suffix == "Z" else int(suffix)
    column = (index + 1) // 2
    left = {
        "FP": 0, "AF": 0, "F": 4 if column <= 3 else 1, "FT": 1,
        "FC": 8 if column <= 1 else 5, "C": 8 if column <= 1 else 9,
        "CP": 12 if column <= 1 else 9, "P": 12 if column <= 1 else 13,
        "T": 17, "TP": 17, "PO": 16, "O": 16, "I": 16,
    }.get(prefix)
    if left is None:
        return ()
    if suffix == "Z":
        return left, left + 2
    return (left if index % 2 else left + 2,)


@lru_cache(maxsize=1)
def _reference():
    # MNE renamed the same montage in 1.13.
    montage = "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"
    positions = mne.channels.make_standard_montage(montage).get_positions()["ch_pos"]
    xyz = {k.upper(): np.asarray(v, dtype=np.float32) for k, v in positions.items()}
    anchors = [k.upper() for k in sorted(positions) if _anchor_groups(k.upper())]
    points = torch.from_numpy(np.stack([xyz[k] for k in anchors]))
    groups = torch.zeros(len(GROUPS), len(anchors), dtype=torch.float32)
    for j, name in enumerate(anchors):
        groups[list(_anchor_groups(name)), j] = 1
    return xyz, points, groups


_DASHES = str.maketrans({symbol: "-" for symbol in "‐‑‒–—−＿_"})


def _lead(label, known):
    """Resolve a scalp electrode or an ordered scalp-to-scalp pair."""
    name = label.split(":")[-1].strip().upper().translate(_DASHES)
    text = re.sub(r"^(EEG|PSG)[\s:-]*", "", name)
    text = re.sub(r"\s+", "", text.strip("() ")).rstrip(".")
    if name.startswith("EEG") and text.endswith("CPZ") and text[:-3] in known:
        text = text[:-3]
    parts = [part.rstrip(".") for part in text.split("-")]
    if len(parts) == 2 and parts[1] in _REFERENCES:
        parts.pop()
    if len(parts) not in (1, 2):
        return ()
    keys = tuple(_ALIASES.get(part, part) for part in parts)
    if len(set(keys)) != len(keys) or any(k not in known or k in _REFERENCES for k in keys):
        return ()
    return keys


def _labels(channel_names):
    if isinstance(channel_names, str):
        raise TypeError("Pass a sequence of channel names.")
    labels = tuple(channel_names)
    if not labels or not all(isinstance(s, str) and s.strip() for s in labels):
        raise ValueError("Expected a nonempty sequence of electrode names.")
    return labels


def make_bipolar(eeg, channel_names, pairs):
    """Derive A minus B from common-reference signals. Return signals and labels.

    Use a list of (anode, cathode) name pairs. Already differenced recordings
    should go directly to the encoder with their A-B names.
    """
    labels = _labels(channel_names)
    if not isinstance(eeg, (np.ndarray, torch.Tensor)):
        raise TypeError("Expected a NumPy array or PyTorch tensor.")
    if eeg.ndim not in (2, 3) or eeg.shape[-2] != len(labels) or not eeg.shape[-1]:
        raise ValueError("Expected [channels, samples] or [batch, channels, samples].")
    if not (eeg.is_floating_point() if torch.is_tensor(eeg) else eeg.dtype.kind == "f"):
        raise TypeError("Use floating-point EEG in microvolts.")
    xyz = _reference()[0]

    def single(name):
        keys = _lead(name, xyz) if isinstance(name, str) else ()
        if len(keys) != 1:
            raise ValueError(f"Expected a supported single scalp electrode, got {name!r}.")
        return keys[0]

    indices = {}
    for i, label in enumerate(labels):
        key = single(label)
        if key in indices:
            raise ValueError(f"Ambiguous duplicate electrode {key}.")
        indices[key] = i
    left, right, names = [], [], []
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Each pair must contain two electrode names.")
        a, b = map(single, pair)
        if a == b or a not in indices or b not in indices:
            raise ValueError(f"Expected two distinct recorded electrodes for {pair!r}.")
        left.append(indices[a])
        right.append(indices[b])
        names.append(f"{a}-{b}")
    if not names:
        raise ValueError("Provide at least one bipolar pair.")
    return eeg[..., left, :] - eeg[..., right, :], names


@lru_cache(maxsize=64)
def _lookup(labels):
    xyz, anchors, groups = _reference()
    coords = np.zeros((len(labels), 3), dtype=np.float32)
    valid = np.zeros(len(labels), dtype=bool)
    for i, label in enumerate(labels):
        keys = _lead(label, xyz)
        if not keys:
            continue
        # Keep the actual midpoint for position encoding. Only the membership
        # lookup uses the nearest anchor. The input waveform is already A-B.
        coords[i] = xyz[keys[0]] if len(keys) == 1 else (xyz[keys[0]] + xyz[keys[1]]) * 0.5
        valid[i] = True
    if not valid.any():
        raise ValueError("No supported scalp electrodes. Check the channel names and reference.")
    omitted = [name for name, ok in zip(labels, valid) if not ok]
    if omitted:
        warnings.warn("Excluded channels: " + ", ".join(omitted), stacklevel=3)
    points = torch.from_numpy(coords)
    nearest = torch.cdist(points, anchors).argmin(-1)
    seen = torch.from_numpy(valid)
    return points, groups[:, nearest] * seen, seen


def resolve_montage(channel_names):
    """Return XYZ in metres, a [20, channels] membership matrix and a valid-lead mask."""
    return tuple(t.clone() for t in _lookup(_labels(channel_names)))
