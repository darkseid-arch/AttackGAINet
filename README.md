# GFANet: Global Feature Attention Network

Official PyTorch implementation of **GFANet** for aerial image semantic segmentation under adversarial attacks.

> Zhen Wang, Buhong Wang, Yaohui Liu and Jianxin Guo. **Global Feature Attention Network: Addressing the Threat of Adversarial Attack for Aerial Image Semantic Segmentation**. Remote Sensing, 15(5), 1325, 2023.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Reported Results](#reported-results) | [Citation](#citation) | [License](#license)

## Overview

CNN-based aerial image semantic segmentation models are vulnerable to adversarial examples: imperceptible perturbations that cause severe misclassification. This paper systematically evaluates this threat and proposes **GFANet**, which exploits the inherent robustness of **global features** to suppress adversarial noise. GFANet maintains high clean-image accuracy while resisting multiple strong attacks (FGSM, C&W, PGD, JSMA, DeepFool, UAP).

### Interactive demo

Run a synthetic demonstration without datasets or pretrained weights:

```bash
python demo.py
```

Open `outputs/demo/index.html` for interactive controls. See [DEMO.md](DEMO.md) for installation, configuration and output details. A ready-made [offline report](demo.html) can be downloaded and opened locally.

![GFANet synthetic demo preview](demo_preview.png)

This example runs the repository model with synthetic demo settings; it does not report real-data accuracy or robustness.

## Method

GFANet consists of four key components (Section 3 of the paper):

| Component | Description |
|---|---|
| **Backbone** | VGG16 extracts primary hierarchical features (shallow: high-resolution spatial structure; deep: low-resolution semantic detail). |
| **GCE** — Global Context Encoder | Uses second-order (bilinear) feature fusion to model long-range spatial dependencies, encoding global context that is robust to adversarial noise (Eq. 10–11). |
| **GCAM** — Global Coordinate Attention | Performs directional global average pooling along height and width, producing direction-aware, position-sensitive attention maps that enhance global representation (Eq. 12–17). |
| **FCA** — Feature Consistency Alignment | Predicts a 2D offset to warp deep features and align them with shallow features, avoiding the noise amplification of bilinear interpolation (Eq. 18–22). |
| **UAT** — Universal Adversarial Training | Adds Gaussian noise and uses StepLL adversarial examples during training to improve robustness across different attacks (Algorithm 1). |

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

```bash
git clone https://github.com/darkseid-arch/AttackGAINet.git
cd AttackGAINet
pip install -r requirements.txt
```

Requirements: Python ≥ 3.8, PyTorch ≥ 1.10, and the packages in `requirements.txt`. A CUDA GPU is recommended for training, but all modules also run on CPU.

## Data Preparation

The three benchmarks used in the paper:

| Dataset | Classes | Split (train/val/test) |
|---|---|---|
| UAVid | 8 | 200 / 70 / 150 |
| Semantic Drone | 18 | 280 / 40 / 80 |
| AeroScapes | 11 | — |

Organize each dataset as follows (label masks are grayscale images whose pixel values are class indices):

```
data/UAVid/
├── imgs/         # RGB images: 0001.png, 0002.png, ...
├── masks/        # Labels:     0001.png, 0002.png, ...
├── train.txt     # base names, one per line (0001, 0002, ...)
├── val.txt
└── test.txt
```

Set `data.root` in the corresponding `configs/*.yaml` to your dataset path.

## Training

Standard training:
```bash
python train.py --config configs/uavid.yaml
```

Training with universal adversarial training (as in the paper):
```bash
python train.py --config configs/uavid.yaml --adv-train --eps 0.04
```

## Evaluation

Clean test set:
```bash
python test.py --config configs/uavid.yaml --ckpt checkpoints/best.pth --attack clean
```

A specific attack:
```bash
python test.py --config configs/uavid.yaml --ckpt checkpoints/best.pth --attack fgsm
```

Evaluate all configured attacks:
```bash
python test.py --config configs/uavid.yaml --ckpt checkpoints/best.pth --attack all --save-json results.json
```

## Inference

Use the model and attack APIs directly:

```python
import torch
from models import GFANet
from attacks import build_attack
from defense import UniversalAdversarialTraining

model = GFANet(num_classes=8).cuda().eval()

# Generate adversarial examples
attack = build_attack("fgsm", model, eps=0.04, device="cuda")
adv = attack.generate(images, labels)

# Universal adversarial training
uat = UniversalAdversarialTraining(model, eps=0.04, device="cuda")
loss = uat.training_step(images, labels, optimizer)
```

## Repository Structure

```
AttackGAINet/
├── configs/                  # Dataset-specific YAML configs
│   ├── uavid.yaml
│   ├── semantic_drone.yaml
│   └── aeroscapes.yaml
├── models/                   # Network architecture
│   ├── backbone.py           # VGG16 feature extractor
│   ├── gce.py                # Global Context Encoder
│   ├── gcam.py               # Global Coordinate Attention
│   ├── fca.py                # Feature Consistency Alignment
│   ├── gfanet.py             # Full GFANet
│   └── losses.py             # CE / Dice / Focal losses
├── attacks/                  # Adversarial attacks
│   ├── fgsm.py, pgd.py, cw.py, jsma.py, deepfool.py, uap.py
│   └── __init__.py           # build_attack() factory
├── defense/
│   └── uat.py                # Universal Adversarial Training
├── data/
│   ├── datasets.py           # UAVid / SemanticDrone / AeroScapes datasets
│   └── augmentations.py      # Flip, crop, brightness, normalize
├── utils/
│   ├── metrics.py            # PA, mPA, mF1, mIoU
│   └── utils.py              # Config, seeds, checkpoints
├── examples/demo.py          # Dataset-free demonstration
├── train.py                  # Training (standard + UAT)
├── test.py                   # Clean / adversarial evaluation
├── requirements.txt
└── LICENSE
```

## Validation

```bash
python examples/demo.py
```

The demo checks the software pipeline with synthetic inputs; it is separate from dataset benchmarks.

## Reported Results

GFANet's robustness to adversarial attacks reported in the paper (PA, %):

| Method | Clean | FGSM | C&W | PGD | JSMA | UAP |
|---|---|---|---|---|---|---|
| LANet | 87.24 | 25.42 | 19.75 | 18.21 | 26.85 | 17.23 |
| AFNet | 88.41 | 26.73 | 18.62 | 17.43 | 27.31 | 15.87 |
| TCHNet | 87.15 | 24.28 | 18.57 | 17.82 | 25.81 | 15.46 |
| **GFANet (ours)** | **89.28** | **87.65** | **85.36** | **84.95** | **88.53** | **84.37** |

On clean test sets, GFANet achieves mIoU of **71.89%** (UAVid), **74.80%** (Semantic Drone) and **75.50%** (AeroScapes), outperforming all compared methods.

> Note: the numbers above are taken from the paper. Exact reproduction depends on dataset splits, preprocessing and training details.

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{wang2023global,
  title={Global Feature Attention Network: Addressing the Threat of Adversarial Attack for Aerial Image Semantic Segmentation},
  author={Wang, Zhen and Wang, Buhong and Liu, Yaohui and Guo, Jianxin},
  journal={Remote Sensing},
  volume={15},
  number={5},
  pages={1325},
  year={2023},
  doi={10.3390/rs15051325}
}
```

## License

This project is released under the [MIT License](LICENSE).
