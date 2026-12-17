# SCRFD-tiny

[简体中文](README.zh-CN.md) · **English**

A lightweight PyTorch implementation of [SCRFD](https://arxiv.org/abs/2105.04714) for face detection and five-point facial landmark localization. This repository is a fork of [jahongir7174/SCRFD-tiny](https://github.com/jahongir7174/SCRFD-tiny), with additional 320 × 320 fine-tuning support, reproducible Docker training, WIDER Face evaluation, fixed-shape ONNX export and ESP-PPQ preparation.

## Highlights

- **320 × 320 fine-tuning:** trained from the upstream 640 checkpoint on WIDER Face using a GTX 1060 6 GB.
- **Standard WIDER Face evaluation:** includes the official Easy / Medium / Hard evaluator and a documented, same-resolution baseline comparison.
- **ESP deployment preparation:** fixed-shape ONNX export for ESP-PPQ, plus a standalone fixed-letterbox WIDER prediction export.
- **Reproducible environment:** Dockerfile and a step-by-step Chinese training manual.
- **Five-point landmarks:** the model predicts five facial landmarks; the WIDER validation results below evaluate bounding boxes only because WIDER val has no five-point labels.

## Measured 320 × 320 results

WIDER Face validation, 3,226 images / 39,697 faces, IoU = 0.5, official Easy / Medium / Hard evaluator. Both rows use the same 320 input size and validation set.

| Model | Initialization | Fine-tuning | Easy AP | Medium AP | Hard AP |
|---|---|---:|---:|---:|---:|
| SCRFD-tiny @320 baseline | Upstream 640 checkpoint | — | 85.30 | 75.17 | 36.20 |
| **SCRFD-tiny @320 fine-tuned** | Upstream 640 checkpoint | 200 epochs | **86.36** | **78.90** | **41.77** |
| Improvement | | | +1.06 | +3.73 | +5.56 |

Training was completed on a GTX 1060 6 GB in approximately 10.7 hours, with batch size 32 and max_lr=0.001.

Full training and evaluation record: [320 fine-tuning report](docs/evaluation/320微调与WIDER标准评估-20261016.md).

## Scale-aligned comparison: read the evaluation protocol

The repository also contains an exploratory comparison with Espressif ESP-DL MSR+MNP. On a WIDER Face subset filtered by face size (957 images / 1,253 faces), the fine-tuned FP32 model scored mAP50–95 **0.666** and AP50 **0.960**. On the full WIDER validation set, the same checkpoint scored mAP50–95 **0.165** and AP50 **0.330**.

The ESP-DL figure (mAP50–95 **0.367**) comes from an undisclosed custom validation set and an INT8 model. These are **not same-dataset, same-precision benchmark results**. The subset is small and the comparison is indicative only; it should not be presented as proof that this model is 1.8× better than MSR+MNP.

See [scale-aligned comparison and limitations](docs/evaluation/与ESP-DL-MSRMNP尺度对齐对比-20261016.md).

## Training with Docker

The maintained workflow uses [Dockerfile.scrfd-tiny](Dockerfile.scrfd-tiny) and the [Docker training manual](SCRFD-tiny-Docker%E8%AE%AD%E7%BB%83%E6%B5%81%E7%A8%8B.md) (Chinese). It covers:

1. Building and validating the PyTorch 2.5.1 / CUDA 12.4 image.
2. Preparing RetinaFace five-point annotations and WIDER Face images.
3. Fine-tuning at 320 × 320.
4. Running the official WIDER Face evaluator.
5. Exporting fixed-shape TorchScript / ONNX for ESP-PPQ.

The old Conda commands and upstream 640 training recipe are retained in the source history; Docker is the documented workflow for this fork.

### Quick commands

~~~bash
docker build -f Dockerfile.scrfd-tiny -t scrfd-tiny:torch2.5.1-cu124 .

python3 -u main.py --train \
  --data-dir /datasets/WIDERFace \
  --save-dir /runs/ft320-YYYYMMDD \
  --weights weights/best.pt \
  --input-size 320 --batch-size 32 --epochs 200

python3 main.py --export \
  --save-dir /runs/ft320-YYYYMMDD \
  --input-size 320
~~~

For the full dataset conversion, evaluation and ESP-PPQ steps, follow the [Docker manual](SCRFD-tiny-Docker%E8%AE%AD%E7%BB%83流程.md). Do not use the default weights output directory for new runs if you need to preserve the bundled baseline.

## Dataset

The dataset is not included. You need WIDER Face train / validation images and the retinaface_gt_v1.1 annotation pack containing face boxes and five-point landmarks.

Download sources, expected file counts, SHA-256 values and license notes are documented in [Dataset sources and verification](docs/数据集来源与校验.md).

WIDER Face is marked **CC BY-NC-ND** by its provider. The dataset and derived training use must follow its terms; this repository does not grant commercial dataset rights. No dataset images or annotation packs are stored in this repository.

## Repository guide

| Path | Description |
|---|---|
| main.py, nets/, utils/ | Training, testing and model implementation |
| Dockerfile.scrfd-tiny | Reproducible training image |
| SCRFD-tiny-Docker训练流程.md | Full Docker training and deployment-preparation manual (Chinese) |
| tools/widerface_evaluation/ | Official WIDER Face Easy / Medium / Hard evaluator |
| tools/export_wider_preds.py | WIDER prediction export |
| docs/evaluation/ | Fine-tuning and scale-aligned evaluation reports |

The external scrfd-tiny-esp adapter previously used for data conversion and raw-head ESP export is not included in this checkout. Record and verify its source version before attempting those adapter-specific steps. This face-detection project is separate from the ESPDet-Pico hand-gesture project.

## License and attribution

This fork includes an [MIT License](LICENSE) for the fork and its modifications. The upstream repository did not include a license file when this fork was prepared. Check the terms of all datasets and external dependencies separately.

- Paper: [SCRFD: Sample and Computation Redistribution for Efficient Face Detection](https://arxiv.org/abs/2105.04714)
- Upstream implementation: [jahongir7174/SCRFD-tiny](https://github.com/jahongir7174/SCRFD-tiny)
- Related reference: [InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)
