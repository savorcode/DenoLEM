# DenoLEM

DenoLEM (A DENOising Large EEG Model for Heterogeneous Montages) is an EEG foundation model for extracting fixed-length features from multichannel recordings. Its encoder maps named electrodes to 20 spatial groups, divides each two-second window into four time intervals and processes the resulting tokens with 14 Transformer blocks.

## Quick start

The checked environment uses CPython 3.13 on Linux. Run these commands from the repository root.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `MODEL` to the Hugging Face model ID, including its owner. For a private repository, authenticate with `hf auth login` first. The example downloads the configuration and weights from the same Hub revision. It also accepts a local directory containing `config.json` and `model.safetensors`.

```bash
export MODEL='YOUR_HF_NAMESPACE/DenoLEM'
python example.py --model "$MODEL"
```

The installation check uses a deterministic synthetic signal. Expected output shapes are `region (1, 15360)` and `mean (1, 768)`. To reproduce a published version, add `--revision` followed by its full Hub commit ID. Inference runs on CPU by default. Use `--device cuda` with a compatible PyTorch installation.

## Use a recording

Store the following three arrays in a NumPy archive. Use a single montage and one sampling frequency per batch.

| Key | Required content |
| --- | --- |
| `eeg` | Finite real floating-point samples in **µV**, shape `[channels, samples]` or `[batch, channels, samples]`. |
| `channels` | One-dimensional Unicode array of electrode names in signal row order. |
| `sfreq` | Positive scalar sampling frequency in Hz. |

For example, convert an MNE recording to the input format with the following code. MNE stores EEG in volts.

```python
import mne
import numpy as np

raw = mne.io.read_raw_edf("recording.edf", preload=False)
raw.pick("eeg", exclude="bads")
eeg = raw.get_data(start=0, stop=int(10 * raw.info["sfreq"])) * 1e6
np.savez("epoch.npz", eeg=eeg.astype("float32"),
         channels=np.asarray(raw.ch_names, dtype=str), sfreq=raw.info["sfreq"])
```

```bash
python example.py --model "$MODEL" --input epoch.npz --output features.npz
```

Use artifact-screened EEG and exclude auxiliary sensors. The encoder expects named scalp electrodes. It looks up coordinates in metres using MNE’s **standard_1005** montage. Referenced labels such as `C3-REF` use the active electrode. Historical labels T3/T4/T5/T6 map to T7/T8/P7/P8. The resolver warns and masks unsupported names and scalp-to-scalp bipolar pairs such as `Fpz-Cz`. At least one supported electrode must remain. Use the reference and filtering appropriate for your recording. The example does not automatically re-reference the signal or remove artifacts.

## Python interface

```python
import os
import numpy as np
from denolem import DenoLEM, GROUPS, resolve_montage

model = DenoLEM.from_pretrained(os.environ["MODEL"])
with np.load("epoch.npz", allow_pickle=False) as data:
    eeg = data["eeg"]
    names = data["channels"].tolist()
    rate = data["sfreq"].item()

positions, membership, valid = resolve_montage(names)
region = model(eeg, names, sfreq=rate, readout="region")
mean = model(eeg, names, sfreq=rate, readout="mean")
group_features = region.reshape(-1, len(GROUPS), 768)
```

## Signal processing and outputs

Signals at other rates are resampled to 200 Hz with a polyphase filter. A fixed 101-tap Kaiser filter converts 200 Hz to 160 Hz. Windows contain 320 samples and do not overlap. The last window is padded and its valid length is tracked. Each valid channel is centered within each window. A common population standard deviation across observed channels and samples, plus 10⁻⁶, scales that window.

Each electrode inherits the spatial group of its nearest standard anchor. Midline anchors contribute to both hemispheres. The attention heads operate across space, time and the full valid token grid.

| Readout | Shape | Aggregation |
| --- | --- | --- |
| `region` | `[batch, 15360]` | Average valid time tokens within each group, combine windows by observed length and concatenate in `GROUPS` order. Absent groups are zero. |
| `mean` | `[batch, 768]` | Average valid tokens in each window, then combine windows by observed length. |

The model returns float32 features. Task predictions require a separate downstream estimator. Research use only.
