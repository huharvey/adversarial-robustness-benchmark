# Adversarial Robustness Benchmark

《信息安全导论》第六题。项目在同一批图像上比较 ResNet-50 和 ViT 的分类鲁棒性，并记录白盒评估、迁移评估及挑战实验的结果。

## 目录

| 目录 | 内容 |
| --- | --- |
| `configs/` | 默认模型、样本索引位置、扰动档位和输出目录 |
| `data/` | 图像数据和冻结的测试样本索引 |
| `src/` | 可复用的模型、数据、攻击、防御、指标和绘图模块 |
| `experiments/` | 七个按阶段组织的命令行入口 |
| `results/` | 实验表格 `tables/`、图件 `figures/` 和样例 `examples/` |
| `logs/` | 实验运行记录 |
| `tests/` | 配置和公共函数的正确性测试 |
| `docs/` | 实验协议、任务清单、实验记录、成员贡献与隔离环境 |

## 运行配置检查

在仓库根目录执行。下方的干净基线配置检查只需 PyYAML。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install PyYAML
& .\.venv\Scripts\python.exe -m experiments.01_clean_baseline --check
& .\.venv\Scripts\python.exe -m unittest discover -s tests
```

七个入口都支持 `--help` 和 `--check`。配置检查读取 YAML 并确认数据与输出目录存在。用 `--config` 可指定其他 YAML 文件，数据与输出路径以仓库根目录为基准。

`configs/default.yaml` 维护公共路径、模型和数据配置。`configs/attack.yaml` 通过 `extends: default.yaml` 继承公共配置，并保留实验专属字段。`extends` 的相对路径以声明它的 YAML 文件所在目录为基准。子配置中的映射按键合并，列表和标量整体替换。独立的完整 YAML 也可直接使用。

阶段 2 的入口会加载 PyTorch 和 NumPy。安装项目依赖后，可用 `python -m experiments.02_whitebox --check --config configs/attack.yaml` 检查配置。使用 Foolbox 时，Git 需要在 `PATH` 上。

## 阶段 1 · 干净基线与冻结索引

以下命令复现本地 Windows CPU 运行。已有兼容的 CUDA 环境时，用对应的 PyTorch 安装命令，并将最后一条的设备改为 `cuda`。

```powershell
& .\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m experiments.prepare_imagenet
& .\.venv\Scripts\python.exe -m experiments.01_clean_baseline --device cpu
```

准备脚本使用 [timm/mini-imagenet 的原版 ImageNet 验证图](https://huggingface.co/datasets/timm/mini-imagenet/tree/bd8779f9d33c061ea6e75fdd3bce4e43dd679060/data)，第一次准备数据和权重需要网络。原图和权重分别缓存于 `data/images/`、`data/weights/`。已有缓存时可离线运行。若首次下载经由 SOCKS 代理，可先在虚拟环境中安装 `socksio`。

- [候选索引](data/candidate_index.csv)、[正式测试索引](data/test_index.csv)和[50 张固定子集索引](data/slow_attack_index.csv)记录样本 ID、相对图像路径和 ImageNet 类别。
- [干净准确率](results/tables/clean_baseline.csv)以筛选前的 500 张候选图为分母。[逐图预测](results/tables/clean_predictions.csv)保留了两模型预测及入选标记。
- 抽样规则、模型参数和运行版本见[实验协议](docs/protocol.md)与[运行记录](docs/experiment_log.md)。

## 阶段 2 · 云端白盒预实验

ResNet-50 和 ViT-Base/16 在同一批 10 张调试图上完成四种方法、六个扰动档的预实验，共 48 组。汇总包含攻击成功率、实测扰动和预算检查。 [汇总 CSV](results/tables/whitebox_preliminary.csv) · [对比曲线](results/figures/whitebox_preliminary_asr.png) · [预实验口径](docs/experiment_log.md#2026-12-10--阶段-2-云端白盒预实验)

阶段 3 已在冻结样本上完成正式评估。两种模型分别使用 FGSM、PGD 评估 200 张正式测试图，使用 CW、AutoAttack 评估同一批 50 张固定子集，覆盖七档预算。共 56 个组合、7,000 条逐图记录。 [运行记录与正式结果](docs/experiment_log.md#2026-12-12--阶段-3-冻结样本正式评估)

## 阶段 4 · 扰动与失败案例

[四组图与失败案例分析](docs/stage4_failure_analysis.md)对照两模型的干净输入、FGSM 扰动图、亮度差热力图和七档真类分数差。[56 条复现记录](results/tables/stage4_cases.csv)保留原始预测供核对。[最大预算失败清单](results/tables/stage4_failures.csv)取自阶段 3 全部 200 张正式测试图。

复现使用阶段 1 缓存的原图与两套权重、仓库内的冻结索引和阶段 3 正式结果。先在 Linux 或 WSL2 的 Python 环境中准备 CPU 版 torch、torchvision、timm、Pillow、NumPy、Matplotlib 和 PyYAML。激活该环境后，在仓库根目录执行下列命令。实验进程使用独立网络命名空间，运行前确认仅有关闭的回环接口且无路由。

```bash
python -m experiments.04_visualization --check
unshare -Urn env HF_HUB_OFFLINE=1 MPLBACKEND=Agg bash -ec '
  ip -br link
  ip route
  python -m experiments.04_visualization
'
```

脚本按阶段 3 的结果选图，用本地 CPU 重新计算 FGSM 和分类分数，输出到 `results/figures/` 和 `results/tables/`。图中星号表示本次预测与原始 GPU 记录不同。[环境、复核及运行日志](docs/experiment_log.md#2026-12-12--阶段-4-扰动可视化与失败分析)

## 阶段 5 · 双向黑盒迁移

[迁移矩阵与结果分析](docs/stage5_transfer_analysis.md)对照 FGSM 在七档预算下的白盒成功率和双向迁移成功率，并检查固定裁剪后方向差异是否保留。[统计口径](docs/protocol.md#阶段-5-的双向黑盒迁移) · [矩阵 CSV](results/tables/stage5_matrix.csv) · [条件成功率](results/tables/stage5_directions.csv) · [图表](results/figures/stage5_transfer.png)

仅复算报告时，仓库内的逐图 CSV、冻结索引和运行清单已经足够。环境需要 PyYAML、NumPy 和 Matplotlib。

```bash
python -m experiments.05_transfer --check
python -m experiments.05_transfer --report-only
```

完整实验沿用阶段 4 的隔离环境与缓存，需备齐 200 张原图和两套权重。在仓库根目录执行以下命令会重算逐图预测和图表。

```bash
unshare -Urn env HF_HUB_OFFLINE=1 MPLBACKEND=Agg bash -ec '
  ip -br link
  ip route
  python -u -m experiments.05_transfer --batch-size 8
'
```

## 实验入口

| 模块 | 阶段 |
| --- | --- |
| `experiments.01_clean_baseline` | 干净准确率与共同正确样本筛选 |
| `experiments.02_whitebox` | 白盒评估 |
| `experiments.03_architecture_comparison` | 架构鲁棒性对比 |
| `experiments.04_visualization` | 扰动可视化与案例分析 |
| `experiments.05_transfer` | 双向迁移评估 |
| `experiments.06_defense` | 防御前后对比 |
| `experiments.07_physical` | 打印实拍评估 |

新增攻击或防御时，在 `src/attacks/` 或 `src/defenses/` 实现对应接口，由相关实验入口读取参数并调用。模型预处理、数据记录格式、指标和绘图函数可以继续共用。实施进度见 [任务清单](docs/roadmap.md)，完整题目要求见 [题目要求](docs/problem.md)。

## Git 提交格式

提交标题使用 `type: summary`，需要标明模块时使用 `type(scope): summary`。例如 `feat(whitebox): add benchmark runner` 和 `docs: record GPU environment`。

- `feat` 用于新增功能，`fix` 用于修复问题，`refactor` 用于保持行为的代码调整。
- `docs` 用于文档，`test` 用于测试，`chore` 用于依赖、仓库维护和实验结果归档。
