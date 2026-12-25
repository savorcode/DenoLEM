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
    # MNE renames standard_1005 to colin27_1005. The coordinates are identical.
    known = mne.channels.get_builtin_montages()
    template = "colin27_1005" if "colin27_1005" in known else "standard_1005"
    positions = mne.channels.make_standard_montage(template).get_positions()["ch_pos"]
    xyz = {k.upper(): np.asarray(v, dtype=np.float32) for k, v in positions.items()}
    anchors = [k.upper() for k in sorted(positions) if _anchor_groups(k.upper())]
    points = torch.from_numpy(np.stack([xyz[k] for k in anchors]))
    groups = torch.zeros(len(GROUPS), len(anchors), dtype=torch.float32)
    for j, name in enumerate(anchors):
        groups[list(_anchor_groups(name)), j] = 1
    return xyz, points, groups


def _active(label, known):
    name = label.split(":")[-1].strip().upper()
    text = re.sub(r"^(EEG|PSG)[\s_:-]*", "", name)
    text = text.strip("() ").replace(" ", "").replace("_", "-").rstrip(".")
    if name.startswith("EEG") and text.endswith("CPZ") and text[:-3] in known:
        text = text[:-3]
    active, sep, ref = text.partition("-")
    if (sep and ref not in _REFERENCES) or active in _REFERENCES:
        return None
    active = active.rstrip(".")
    return _ALIASES.get(active, active)


@lru_cache(maxsize=64)
def _lookup(labels):
    xyz, anchors, groups = _reference()
    coords = np.zeros((len(labels), 3), dtype=np.float32)
    valid = np.zeros(len(labels), dtype=bool)
    for i, label in enumerate(labels):
        key = _active(label, xyz)
        if key in xyz:
            coords[i] = xyz[key]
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
    if isinstance(channel_names, str):
        raise TypeError("Pass a sequence of channel names.")
    labels = tuple(channel_names)
    if not labels or not all(isinstance(s, str) and s.strip() for s in labels):
        raise ValueError("Expected a nonempty sequence of electrode names.")
    return tuple(t.clone() for t in _lookup(labels))
