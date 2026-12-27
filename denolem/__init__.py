"""DenoLEM EEG feature extraction."""

from .model import DenoLEM
from .montage import GROUPS, make_bipolar, resolve_montage
from .readout import READOUT_DIMS

__version__ = "0.1.0"
__all__ = ["DenoLEM", "GROUPS", "READOUT_DIMS", "make_bipolar", "resolve_montage"]
