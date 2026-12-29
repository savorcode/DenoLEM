<p align="center">
  <a href="https://denolem.savorcode.com">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/cover-static-zh.webp">
      <img src="assets/cover-zh.webp" width="100%" alt="DenoLEM：面向异构导联的去噪脑电大模型。思维刻度 × 国防科技大学">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://denolem.savorcode.com"><img src="assets/button-project-page-zh.svg" height="44" alt="项目主页"></a>&nbsp;
  <a href="https://huggingface.co/Savorcode/DenoLEM"><img src="assets/button-weights-zh.svg" height="44" alt="模型权重"></a>&nbsp;
  <a href="#快速上手"><img src="assets/button-quickstart-zh.svg" height="44" alt="快速上手"></a>&nbsp;
  <a href="README.md"><img src="assets/button-english.svg" height="44" alt="English"></a>
</p>

DenoLEM 是思维刻度与国防科技大学共同研发的脑电基础模型，参数约 1 亿，使用约 1.5 万小时公开头皮脑电数据预训练。同一套权重适用于不同的电极布局，可将原始脑电转换为下游任务所需的特征。

## 模型原理

模型按三维位置将每个电极归入 20 个头皮分区之一。无论电极数量多少，每 2 秒脑电都表示为 20 个分区 × 4 个时间步，共 80 个 token。预训练任务是由原始脑电预测去噪后的脑电，因此输入数据无需事先用 ICA 等方法去除伪迹。

| 编码器 | 参数量 | 输入窗口 | 权重 |
| :-- | :-- | :-- | :-- |
| 14 层 Transformer，宽度 768 | 1.013 亿 | 2 秒，重采样至 160 Hz | [Savorcode/DenoLEM](https://huggingface.co/Savorcode/DenoLEM)，405 MB |

## 评测结果

<p align="center">
  <a href="https://denolem.savorcode.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark-zh.png">
      <img src="assets/results-light-zh.png" width="100%" alt="DenoLEM 与另外三个模型在 OmniEEG-Bench、EEG-Arena 常规导联和 EEG-Arena 双极导联各类任务上的平均名次">
    </picture>
  </a>
</p>

| 评测基准 | 评测方式 | 模型数 | DenoLEM 平均名次 | 第二名 |
| :-- | :-- | --: | --: | :-- |
| OmniEEG-Bench | 线性探针 | 18 | **4.28** | 5.63，MIND-EEG Base |
| EEG-Arena，常规导联 | 全量微调 | 53 | **7.25** | 11.22，REVE-base |
| EEG-Arena，双极导联 | 全量微调 | 47 | **5.95** | 6.56，BIOT-Six Datasets 18ch |

- **OmniEEG-Bench：** 由作者按统一协议在 58 项任务上本地实测，榜单不含 OmniEEG 0.1；计入后，DenoLEM 在其已公布成绩的 40 项 OmniEEG-Bench 任务上平均名次第一（3.79 对 4.18）。
- **EEG-Arena：** 成绩已提交基准团队核验，正在沟通进入官方榜单。排名截至 2026 年 12 月 27 日，MIND-EEG 与 Meta UBM 待完整成绩公布后纳入。

逐任务结果见[项目主页](https://denolem.savorcode.com)。

## 快速上手

```bash
git clone https://github.com/savorcode/DenoLEM.git
cd DenoLEM
pip install .
```

以下示例从一段脑电记录中提取特征，首次运行时会自动下载权重。

```python
import mne
from denolem import DenoLEM

model = DenoLEM.from_pretrained("Savorcode/DenoLEM")  # 使用 GPU 时加上 .to("cuda")

raw = mne.io.read_raw_edf("recording.edf", preload=True)
raw.pick("eeg", exclude="bads")
eeg = raw.get_data(tmin=0, tmax=10).astype("float32") * 1e6  # MNE 的单位是 V，DenoLEM 的单位是 µV

features = model(eeg, raw.ch_names, sfreq=raw.info["sfreq"])
print(features.shape)  # torch.Size([1, 30720])
```

没有脑电数据时，可运行 `python examples/extract_features.py`，用合成信号检查安装是否正常。

## 使用说明

**输入。** `eeg` 为浮点数组或张量，单位为 µV，形状为 `[channels, samples]` 或 `[batch, channels, samples]`。通道名称采用 10-20、10-10 或 10-05 系统，也可识别 `T3`、`EEG C3-REF`、`C3-A2` 等写法。重采样、分窗和幅值缩放均在模型内部完成。

**输出。** 通过 `readout` 参数选择特征形式：

| `readout` | 形状 | 内容 |
| :-- | :-- | :-- |
| `"region_std"`（默认） | `[batch, 30720]` | 在 `"region"` 之后拼接各特征随时间变化的标准差 |
| `"region"` | `[batch, 15360]` | 20 个分区各 768 维特征，按时间取平均，没有电极的分区为零 |
| `"mean"` | `[batch, 768]` | 全部有效 token 的平均值 |

`features.reshape(-1, 2, 20, 768)` 可依次拆分出均值与标准差，以及各分区的特征，分区顺序见 `denolem.GROUPS`。上述评测中，OmniEEG-Bench 使用 `"region_std"`，EEG-Arena 使用 `"region"`。

**双极导联。** 通道以两个电极命名，如 `Fpz-Cz` 表示 Fpz 减 Cz，位置取两个电极的中点。双极与单极通道可以混合输入。由同一参考的单极记录构造双极导联时，先只保留头皮电极，再给出电极对：

```python
from denolem import make_bipolar

bipolar, names = make_bipolar(eeg, raw.ch_names, [("Fpz", "Cz"), ("Pz", "Oz")])
features = model(bipolar, names, sfreq=raw.info["sfreq"])
```

如果后一个电极只是记录参考，例如全部通道以 Cz 为参考时的 `C3-Cz`，请直接传入 `C3`。

**微调。** 参数在加载后默认冻结。解冻后可与任务分类器一同训练：

```python
import torch

model.requires_grad_(True)
head = torch.nn.Linear(features.shape[-1], num_classes)
logits = head(model(eeg, raw.ch_names, sfreq=raw.info["sfreq"]))
```

## 致谢

感谢 [EEG-Arena](https://github.com/OrangeP0P/eeg-arena) 团队开放评测基准（[论文](https://arxiv.org/abs/2609.32743)、[榜单](https://eeg.fm/leaderboards/)），并在其主页介绍我们提交的成绩。上文的 EEG-Arena 对比得益于该团队提供的统一数据接口、评测工具和基线模型成绩。

## 引用

```bibtex
@misc{yu2026denolem,
  title  = {{DenoLEM}: A {DENOising} Large {EEG} Model for Heterogeneous Montages},
  author = {Yu, Yang and Ding, Liang and Zhang, Yifan and Liu, Yingxin and Li, Jie and Zeng, Ling-Li and Hu, Dewen},
  year   = {2026},
  url    = {https://denolem.savorcode.com}
}
```

## 许可

DenoLEM 可免费用于非商业用途。代码采用 [PolyForm Noncommercial 1.0.0](LICENSE) 许可，权重采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans) 许可。
