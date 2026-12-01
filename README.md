# Multi-Level Class Structure Alignment for Heterogeneous Knowledge Distillation (MCSA-HKD)

This pre-acceptance release provides student checkpoints on CIFAR-100 and baseline distillation implementations. **The main implementation of MCSA-HKD is not included in this release. The complete training code will be released after paper acceptance.**

## Method naming

- Full name: **Multi-Level Class Structure Alignment for Heterogeneous Knowledge Distillation**.
- Abbreviation: **MCSA-HKD**.
- Python class: `MCSA_HKD`.
- Module and distiller identifier: `distillers/mcsa_hkd.py` and `mcsa_hkd`.
- Student checkpoint prefix: `mcsa_hkd_cifar100_`.

The `MCSA_HKD` class is a naming placeholder that raises `NotImplementedError`; it does not contain the withheld algorithm. Loading the released student checkpoints does not require this class.

## Included methods

KD, DKD, DIST, OFA, BKD, FitNet, CRD, RKD, Correlation, and supervised training (`vanilla`). These are baseline implementations inherited from the project. This package does not contain the proposed method's loss, projector implementation, prototype memories, calibration, or training-state code.

## Student checkpoints

All checkpoints contain a **plain student `state_dict`**: model parameters and required buffers, including BatchNorm running statistics. Optimizer state, training arguments, epoch, metric, architecture metadata, and the unused non-EMA branch have been removed.

| Teacher | Student / timm model name | CIFAR-100 Top-1 (%) | Weights |
|---|---|---:|---|
| Swin-T | ResNet-18 / `resnet18` | 81.73 | [checkpoint](weights/mcsa_hkd_cifar100_swin_t_to_resnet18_top1_81.73.pth) |
| Swin-T | MobileNetV2 / `mobilenetv2_100` | 82.43 | [checkpoint](weights/mcsa_hkd_cifar100_swin_t_to_mobilenetv2_top1_82.43.pth) |
| Mixer-B/16 | DeiT-T / `deit_tiny_patch16_224` | 78.47 | [EMA checkpoint](weights/mcsa_hkd_cifar100_mixer_b16_to_deit_tiny_top1_78.47_ema.pth) |
| Swin-T | ResMLP-S12 / `resmlp_12_224` | 82.69 | [checkpoint](weights/mcsa_hkd_cifar100_swin_t_to_resmlp_s12_top1_82.69.pth) |
| ConvNeXt-T | ResMLP-S12 / `resmlp_12_224` | 84.18 | [checkpoint](weights/mcsa_hkd_cifar100_convnext_t_to_resmlp_s12_top1_84.18.pth) |

## Installation and checkpoint loading

The checkpoint loading checks were run with Python 3.12, PyTorch 2.6.0 (CPU), torchvision 0.21.0, and timm 1.0.12.

```bash
python -m pip install -r requirements-inference.txt
```

```python
import torch
import timm

model = timm.create_model("resnet18", pretrained=False, num_classes=100)
state = torch.load(
    "weights/mcsa_hkd_cifar100_swin_t_to_resnet18_top1_81.73.pth",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(state, strict=True)
model.eval()
```

Use the model name from the table for each checkpoint. Images must be preprocessed using the corresponding model's input size and normalization; the released models use 224 × 224 inputs. A random-input check confirms loading and forward execution, not dataset accuracy.

## Training configurations

`configs/cifar/` contains only the 12 MCSA-HKD CIFAR-100 training configurations. Their distiller identifier is `mcsa_hkd`; filenames and experiment names use **MCSA-HKD**.

| Teacher | Students |
|---|---|
| Swin-T | ResNet-18, MobileNetV2, ResMLP-S12 |
| ViT-S | ResNet-18, MobileNetV2 |
| Mixer-B/16 | ResNet-18, MobileNetV2, DeiT-T, Swin-P |
| ConvNeXt-T | DeiT-T, Swin-P, ResMLP-S12 |

## Training command examples (full release)

Install the training dependencies and prepare CIFAR-100 and the corresponding pretrained teacher checkpoints. Run the following commands from the repository root, replacing the dataset and teacher paths with your local paths. These examples are for the complete training release announced above.

```bash
python -m pip install -r requirements-train.txt
```

**CNN student: Swin-T → ResNet-18**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/cifar/cifar100_SwinT--resnet18_MCSA-HKD.yaml \
  --data-dir /path/to/cifar100 \
  --teacher-pretrained /path/to/teachers/swin_tiny_patch4_window7_224_cifar100.pth
```

**MLP student: ConvNeXt-T → ResMLP-S12**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/cifar/cifar100_ConvNextT--ResMLP_MCSA-HKD.yaml \
  --data-dir /path/to/cifar100 \
  --teacher-pretrained /path/to/teachers/convnext_tiny_cifar100.pth
```

**ViT student: Mixer-B/16 → DeiT-T**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/cifar/cifar100_Mixber--DeiT-t_MCSA-HKD.yaml \
  --data-dir /path/to/cifar100 \
  --teacher-pretrained /path/to/teachers/mixer_b16_224_cifar100.pth
```

Select another YAML file from `configs/cifar/` to train a different teacher-student combination, and supply its matching teacher checkpoint. Change `CUDA_VISIBLE_DEVICES` to select the GPU.

## Repository layout

```text
configs/cifar/           MCSA-HKD CIFAR-100 training configurations
custom_model/            Additional model definitions
custom_forward/          Intermediate feature interfaces
distillers/              Baseline implementations
weights/                 Five cleaned student checkpoints
train.py                 Baseline training entry point
```

## Acknowledgements

This code builds on [OFA-KD](https://github.com/Hao840/OFAKD), [timm](https://github.com/huggingface/pytorch-image-models), and [mdistiller](https://github.com/megvii-research/mdistiller). Original source attribution comments are retained.

```bibtex
@inproceedings{hao2023ofa,
  title={One-for-All: Bridge the Gap Between Heterogeneous Architectures in Knowledge Distillation},
  author={Hao, Zhiwei and Guo, Jianyuan and Han, Kai and Tang, Yehui and Hu, Han and Wang, Yunhe and Xu, Chang},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023}
}
```
