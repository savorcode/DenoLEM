<p align="center">
  <a href="https://denolem.savorcode.com">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/cover-static.webp">
      <img src="assets/cover.webp" width="100%" alt="DenoLEM: A DENOising Large EEG Model for Heterogeneous Montages. SavorCode × National University of Defense Technology">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://denolem.savorcode.com"><img src="assets/button-project-page.svg" height="44" alt="Project page"></a>&nbsp;
  <a href="https://huggingface.co/Savorcode/DenoLEM"><img src="assets/button-weights.svg" height="44" alt="Model weights"></a>&nbsp;
  <a href="#quickstart"><img src="assets/button-quickstart.svg" height="44" alt="Quickstart"></a>&nbsp;
  <a href="README_zh.md"><img src="assets/button-chinese.svg" height="44" alt="简体中文"></a>
</p>

DenoLEM is an EEG foundation model developed by SavorCode and the National University of Defense Technology. It has about 100 million parameters and was pretrained on about 15,000 hours of public scalp EEG. One set of weights works with different electrode layouts and turns raw EEG into features for downstream tasks.

## How it works

Each electrode joins one of 20 scalp regions according to its 3-D position. Every 2-second window becomes 20 regions × 4 time steps, or 80 tokens, whatever the number of electrodes. DenoLEM was pretrained to predict cleaned EEG from raw EEG, so the input does not need artifact removal such as ICA.

| Encoder | Parameters | Input window | Weights |
| :-- | :-- | :-- | :-- |
| 14-layer Transformer, width 768 | 101.3 M | 2 s, resampled to 160 Hz | [Savorcode/DenoLEM](https://huggingface.co/Savorcode/DenoLEM), 405 MB |

## Results

<p align="center">
  <a href="https://denolem.savorcode.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.png">
      <img src="assets/results-light.png" width="100%" alt="Average rank of DenoLEM and three other models in each task group on OmniEEG-Bench, EEG-Arena standard montage and EEG-Arena bipolar montage">
    </picture>
  </a>
</p>

| Benchmark | Protocol | Models | DenoLEM average rank | Second place |
| :-- | :-- | --: | --: | :-- |
| OmniEEG-Bench | Linear probe | 18 | **4.33** | 5.41, MIND-EEG Base |
| EEG-Arena, standard montage | Full fine-tuning | 53 | **7.25** | 11.22, REVE-base |
| EEG-Arena, bipolar montage | Full fine-tuning | 47 | **5.95** | 6.56, BIOT-Six Datasets 18ch |

- **OmniEEG-Bench:** Results were measured locally by the authors under a unified protocol. The ranking does not include OmniEEG 0.1. With it included, DenoLEM ranks first on the 39 tasks that have published OmniEEG 0.1 results and can be reproduced locally (3.86 vs. 4.03), and second on all 57 tasks (4.93 vs. 4.07).
- **EEG-Arena:** Results have been submitted to the benchmark team for verification, and inclusion in the official leaderboard is under discussion. Rankings are as of December 27, 2026; MIND-EEG and Meta UBM will be added once their complete results are published.

The [project page](https://denolem.savorcode.com) has the results for every task.

## Quickstart

```bash
git clone https://github.com/savorcode/DenoLEM.git
cd DenoLEM
pip install .
```

Extract features from a recording. The weights are downloaded on first use.

```python
import mne
from denolem import DenoLEM

model = DenoLEM.from_pretrained("Savorcode/DenoLEM")  # add .to("cuda") for GPU

raw = mne.io.read_raw_edf("recording.edf", preload=True)
raw.pick("eeg", exclude="bads")
eeg = raw.get_data(tmin=0, tmax=10).astype("float32") * 1e6  # MNE uses volts, DenoLEM uses µV

features = model(eeg, raw.ch_names, sfreq=raw.info["sfreq"])
print(features.shape)  # torch.Size([1, 30720])
```

To check the installation without a recording, run `python examples/extract_features.py`, which uses a synthetic signal.

## Usage

**Input.** `eeg` is a floating-point array or tensor in µV with shape `[channels, samples]` or `[batch, channels, samples]`. Channel names follow the 10-20, 10-10 or 10-05 system; forms such as `T3`, `EEG C3-REF` and `C3-A2` are also recognized. Resampling, windowing and scaling are done inside the model.

**Output.** The `readout` argument selects the features:

| `readout` | Shape | Content |
| :-- | :-- | :-- |
| `"region_std"` (default) | `[batch, 30720]` | `"region"` followed by the standard deviation of each feature over time |
| `"region"` | `[batch, 15360]` | 768 features for each of the 20 regions, averaged over time; regions without electrodes are zero |
| `"mean"` | `[batch, 768]` | Average over all valid tokens |

`features.reshape(-1, 2, 20, 768)` separates the means from the standard deviations and then the regions, in the order of `denolem.GROUPS`. The results above use `"region_std"` on OmniEEG-Bench and `"region"` on EEG-Arena.

**Bipolar montages.** Name each channel after its two electrodes, for example `Fpz-Cz` for Fpz minus Cz. The channel is placed at the midpoint of the two electrodes. Bipolar and single-electrode channels can be mixed. To derive bipolar channels from a recording with a common reference, first keep only the scalp electrodes, then list the pairs:

```python
from denolem import make_bipolar

bipolar, names = make_bipolar(eeg, raw.ch_names, [("Fpz", "Cz"), ("Pz", "Oz")])
features = model(bipolar, names, sfreq=raw.info["sfreq"])
```

If the second electrode is only the recording reference, as in `C3-Cz` when all channels are referenced to Cz, pass `C3` instead.

**Fine-tuning.** Parameters are frozen after loading. Unfreeze them to train the encoder together with a task head:

```python
import torch

model.requires_grad_(True)
head = torch.nn.Linear(features.shape[-1], num_classes)
logits = head(model(eeg, raw.ch_names, sfreq=raw.info["sfreq"]))
```

## Acknowledgments

We thank the [EEG-Arena](https://github.com/OrangeP0P/eeg-arena) team for their open benchmark ([paper](https://arxiv.org/abs/2609.32743), [leaderboard](https://eeg.fm/leaderboards/)) and for featuring our submission. Their unified data interface, evaluation toolkit and baseline results made the EEG-Arena comparison above possible.

## Citation

```bibtex
@misc{yu2026denolem,
  title  = {{DenoLEM}: A {DENOising} Large {EEG} Model for Heterogeneous Montages},
  author = {Yu, Yang and Ding, Liang and Zhang, Yifan and Liu, Yingxin and Li, Jie and Zeng, Ling-Li and Hu, Dewen},
  year   = {2026},
  url    = {https://denolem.savorcode.com}
}
```

## License

DenoLEM is free for noncommercial use. The code is under [PolyForm Noncommercial 1.0.0](LICENSE) and the weights are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
