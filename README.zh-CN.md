# SCRFD-tiny

**简体中文** · [English](README.md)

基于 PyTorch 的轻量级 [SCRFD](https://arxiv.org/abs/2105.04714) 人脸检测与五点关键点定位实现。本仓库 Fork 自 [jahongir7174/SCRFD-tiny](https://github.com/jahongir7174/SCRFD-tiny)，增加了 320 × 320 微调、可复现 Docker 训练、WIDER Face 标准评估、固定形状 ONNX 导出及 ESP-PPQ 部署准备流程。

## 项目特点

- **320 × 320 微调：** 使用 GTX 1060 6GB，从上游 640 输入预训练权重继续训练。
- **WIDER Face 标准评估：** 集成官方 Easy / Medium / Hard 评估器，提供同分辨率基线对比。
- **ESP 部署准备：** 支持面向 ESP-PPQ 的固定形状 ONNX 导出，并增加独立的固定 Letterbox WIDER 预测导出工具。
- **可复现训练环境：** 提供 Dockerfile 和完整中文训练手册。
- **五点关键点：** 模型包含五点定位分支；下方 WIDER val 指标只评估检测框，因为 WIDER val 没有五点标注。

## 320 × 320 实测结果

WIDER Face 验证集共 3,226 张图片、39,697 张人脸，IoU = 0.5，使用官方 Easy / Medium / Hard 评估器。两组结果采用相同的 320 输入和验证集。

| 模型 | 初始化 | 微调 | Easy AP | Medium AP | Hard AP |
|---|---|---:|---:|---:|---:|
| SCRFD-tiny @320 基线 | 上游 640 权重 | — | 85.30 | 75.17 | 36.20 |
| **SCRFD-tiny @320 微调后** | 上游 640 权重 | 200 轮 | **86.36** | **78.90** | **41.77** |
| 提升 | | | +1.06 | +3.73 | +5.56 |

训练使用 GTX 1060 6GB，batch size 32、max_lr=0.001，耗时约 10.7 小时。

完整训练和评估记录：[320 微调与 WIDER 标准评估报告](docs/evaluation/320微调与WIDER标准评估-20261016.md)。

## 与 ESP-DL 的尺度对齐分析

仓库还保留了与乐鑫 ESP-DL MSR+MNP 的探索性对比。在按人脸尺寸筛选的 WIDER Face 子集（957 张图片 / 1,253 张人脸）上，微调后的 FP32 模型 mAP50–95 为 **0.666**、AP50 为 **0.960**。同一权重在完整 WIDER val 上的 mAP50–95 为 **0.165**、AP50 为 **0.330**。

ESP-DL 公布的 mAP50–95 **0.367** 来自未公开的自定义验证集，模型为 INT8。双方**不是同数据集、同精度的基准测试**。子集规模较小，这组数字仅用于理解尺度差异，不能据此宣称本模型比 MSR+MNP 强 1.8 倍。

详见[尺度对齐对比及限制](docs/evaluation/与ESP-DL-MSRMNP尺度对齐对比-20261016.md)。

## Docker 训练

当前维护的训练流程使用 [Dockerfile.scrfd-tiny](Dockerfile.scrfd-tiny) 和 [Docker 训练手册](SCRFD-tiny-Docker%E8%AE%AD%E7%BB%83流程.md)。手册涵盖：

1. 构建并验收 PyTorch 2.5.1 / CUDA 12.4 镜像。
2. 准备 RetinaFace 五点标注和 WIDER Face 图片。
3. 进行 320 × 320 微调。
4. 运行 WIDER Face 官方评估器。
5. 导出供 ESP-PPQ 使用的固定形状 TorchScript / ONNX。

旧 Conda 命令和上游 640 训练配方作为历史资料保留；本 Fork 的训练流程以 Docker 手册为准。

### 快速命令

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

数据转换、标准评估和 ESP-PPQ 的完整步骤请按 [Docker 训练手册](SCRFD-tiny-Docker%E8%AE%AD%E7%BB%83流程.md) 执行。新训练请指定独立 save-dir，避免覆盖仓库自带基线权重。

## 数据集

仓库不包含数据集，需要自行准备 WIDER Face train / validation 图片，以及包含人脸框和五点关键点的 retinaface_gt_v1.1 标注包。

下载来源、预期文件数量、SHA-256 和许可说明见[数据集来源与校验](docs/数据集来源与校验.md)。

WIDER Face 数据提供方标注的许可为 **CC BY-NC-ND**。数据集及其衍生训练用途必须遵循对应条款；本仓库不授予商业数据使用权。仓库不存储数据集图片或标注包。

## 仓库结构

| 路径 | 内容 |
|---|---|
| main.py、nets/、utils/ | 训练、测试和模型实现 |
| Dockerfile.scrfd-tiny | 可复现训练镜像 |
| SCRFD-tiny-Docker训练流程.md | 完整 Docker 训练和部署准备手册 |
| tools/widerface_evaluation/ | WIDER Face 官方 Easy / Medium / Hard 评估器 |
| tools/export_wider_preds.py | WIDER 预测结果导出 |
| docs/evaluation/ | 微调和尺度对齐评估报告 |

此前数据转换和 raw-head ESP 导出使用的外部 scrfd-tiny-esp 适配器不包含在当前仓库中。执行这些适配器专属步骤前，需要单独记录并核实其源码版本。本项目的人脸检测工作流与 ESPDet-Pico 手势识别项目相互独立。

## 许可证与致谢

本 Fork 为自身修改提供 [MIT License](LICENSE)。创建本 Fork 时，上游仓库没有附带许可证文件。数据集和外部依赖仍需分别遵循各自的许可条款。

- 论文：[SCRFD: Sample and Computation Redistribution for Efficient Face Detection](https://arxiv.org/abs/2105.04714)
- 上游实现：[jahongir7174/SCRFD-tiny](https://github.com/jahongir7174/SCRFD-tiny)
- 相关参考：[InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)
