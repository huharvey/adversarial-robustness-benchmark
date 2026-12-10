# 实验环境

## 阶段 1 · 本地干净基线

| 项目 | 实际设置 |
| --- | --- |
| 操作系统 | Windows |
| 计算设备 | Intel Core Ultra 7 155H，CPU 推理 |
| Python | 3.12.7 |
| PyTorch / torchvision | 2.6.0+cpu / 0.21.0+cpu |
| timm / Pillow / PyArrow | 1.0.32 / 13.0.0 / 26.0.1 |
| CUDA | 未使用 |
| 批大小和 CPU 线程数 | 16 张，8 线程 |
| 数据与权重 | 从 Hugging Face 公共仓库下载固定版本的分片及权重，校验 SHA-256 后使用本地缓存 |
| 运行联网情况 | 数据和权重先下载。干净推理使用本地文件，运行时设置 `HF_HUB_OFFLINE=1` |

环境版本与模型参数见 [阶段 1 运行记录](../logs/01_clean_baseline.json)。

## 云 GPU 环境检查 · 2026-12-10

云端项目位于 `/root/projects/adversarial-robustness-benchmark`。项目 `.venv` 基于 Conda `py312`，继承其 CUDA 版 PyTorch 和 torchvision。安装项目依赖时用 `.setup/cuda-constraints.txt` 约束这两个包的版本。

| 项目 | 实测版本或设备 |
| --- | --- |
| 系统 | Ubuntu 22.04.5 LTS，Linux `5.15.0-113-generic`，x86_64 |
| GPU 与驱动 | NVIDIA GeForce RTX 4090，24564 MiB，计算能力 8.9，驱动 595.80 |
| Python | 3.12.11 |
| CUDA 与 cuDNN | Toolkit 13.2（nvcc `V13.2.51`），PyTorch CUDA 13.2，cuDNN 9.20.0 |
| PyTorch / torchvision | `2.13.0+cu132` / `0.28.0+cu132` |
| 数据与模型包 | PyYAML 6.0.4，timm 1.0.32，huggingface_hub 2.6.0，Pillow 12.0.0，NumPy 2.3.5，Matplotlib 3.11.2，PyArrow 26.0.1，safetensors 0.8.0 |
| 评估相关包 | Foolbox 3.3.4，ART 1.20.1，AutoAttack 0.1，SciPy 1.18.1，scikit-learn 1.9.1，EagerPy 0.30.0 |
| Git | 2.56.1，装在项目 `.setup/git-tools`，通过 `.venv/bin/git` 提供 |

在项目 `.venv` 中补装了 PyArrow、Foolbox、ART 和 AutoAttack，并把 timm 更新到 1.0.32。[requirements.txt](../requirements.txt) 记录代码直接使用的三个评估库，并固定 AutoAttack 的上游提交与归档 SHA-256。首次导入 Foolbox 时，GitPython 找不到 Git。补装项目内的 Git 后复查通过。云端安装过程保存在 `logs/cloud_gpu_dependencies.log`。

| 检查 | 结果 |
| --- | --- |
| 依赖与 GPU | `pip check`、依赖导入、CUDA 矩阵乘法和 torchvision CUDA NMS 通过 |
| 数据与权重 | 545 个同步文件与本地 SHA-256 一致。两份源 Parquet 和两套模型权重匹配项目固定哈希。500 张 JPEG 可解码，原始字节、文件名和类别与源分片一致 |
| 冻结索引 | 候选集 500 张，正式集 200 张，慢速子集 50 张。依据既有干净预测得到 379 张共同正确图，使用种子 42 重现两个冻结子集 |
| 配置与单元测试 | 七个阶段入口分别使用 `default.yaml` 和 `attack.yaml` 通过 14 项 `--check`，现有 11 项单元测试全部通过 |
| 模型加载 | `HF_HUB_OFFLINE=1` 下加载两套固定权重。同一张冻结图像的输出均为 `cuda:0` 上的 `1 × 1000` 有限 logits，两个 Top-1 均为真值 478 |

完整输出保存在本地 `logs/cloud_gpu_check.log`，日志时间为 UTC。在云端复查可用以下命令，激活环境后 Foolbox 可找到项目内的 Git。

```bash
cd /root/projects/adversarial-robustness-benchmark
source .venv/bin/activate
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg
python -m pip check
python -m experiments.02_whitebox --check --config configs/attack.yaml
python -m unittest discover -s tests -v
```

本轮完成环境准备、数据完整性检查和单图干净推理验证。
