# 实验记录

终端导出和环境检查放在 `logs/`。阶段实验的日志与对应结果按运行编号查阅。

## 2026-12-10 · 阶段 1 干净基线

| 字段 | 记录 |
| --- | --- |
| 工作区与环境 | 基于 Git 提交 `b012cef` 的本地工作区，Windows 11、CPU。版本及下载方式见 [环境记录](environment.md)。 |
| 候选数据 | 从 `timm/mini-imagenet` 的原版 ILSVRC2012 验证图取 500 张，覆盖 100 类，每类 5 张。详见 [实验协议](protocol.md)和[候选索引](../data/candidate_index.csv)。 |
| ResNet-50 Top-1 | 403 / 500，80.60%。 |
| ViT-Base/16 Top-1 | 400 / 500，80.00%。 |
| 冻结样本 | 379 张共同正确。从中按种子 42 无放回抽取 [200 张正式测试图](../data/test_index.csv)，再按种子 42 从正式集无放回抽取 [50 张固定子集](../data/slow_attack_index.csv)。 |
| 运行入口 | `python -m experiments.prepare_imagenet`，随后执行 `python -m experiments.01_clean_baseline --device cpu --batch-size 16 --cpu-threads 8`。 |
| 日志与结果 | [终端输出](../logs/01_clean_baseline.txt)、[运行元数据](../logs/01_clean_baseline.json)、[准确率汇总](../results/tables/clean_baseline.csv)、[逐图预测](../results/tables/clean_predictions.csv)。 |
| 核验 | 三份索引的 SHA-256 与日志一致。用逐图预测复算了两个 Top-1 和共同正确数，并从候选集独立复算了 200 张正式集和 50 张子集。两套归一化前后的组合变换与 timm 原评估变换一致。 |
| AI 使用 | 使用 Codex 实现数据准备与干净基线流程、运行核验并整理阶段记录。 |

## 2026-12-10 · 阶段 2 前置核验

| 字段 | 记录 |
| --- | --- |
| 样本与协议 | 复用阶段 1 的[正式测试索引](../data/test_index.csv)、[固定子集索引](../data/slow_attack_index.csv)及[实验协议](protocol.md)。 |
| 索引完整性 | 三份索引与[阶段 1 元数据](../logs/01_clean_baseline.json)记录的 SHA-256 一致。500 张候选图均在本地，50 张子集的 ID、路径和标签均与正式测试索引中的对应记录一致。 |
| 干净基线 | 对照[逐图预测](../results/tables/clean_predictions.csv)，确认 200 张正式测试图均由两模型正确分类。 |
| 配置检查 | 默认配置的 SHA-256 与阶段 1 记录一致。`python -m experiments.02_whitebox --check` 和现有 4 项单元测试通过。 |
| 阶段状态 | FGSM、PGD、CW 和 AutoAttack 的实现与实验验证待完成。 |

## 2026-12-10 · 公共模块兼容性修复

| 字段 | 记录 |
| --- | --- |
| 公共指标 | [src/metrics.py](../src/metrics.py) 从 Git 提交 `32af1d3` 恢复 `accuracy()`，保留 `evaluate_attack()`。批次中出现超出 L∞ 预算或非有限的结果时，在模型推理与汇总前抛出 `ValueError`。 |
| 配置与文档 | [src/utils.py](../src/utils.py) 支持 `extends` 和相对父配置路径，按键合并映射，并检查循环继承。[configs/attack.yaml](../configs/attack.yaml) 从公共配置继承 `paths`、模型、数据及顶层随机种子。[README.md](../README.md) 记录继承与覆盖规则。 |
| 测试框架 | [tests/test_attacks.py](../tests/test_attacks.py) 使用可发现的 `unittest.TestCase`，以固定张量和模拟分类器检查预算校验及汇总。覆盖合法结果、批次含超预算样本、非有限扰动、非法预算和配置继承。 |
| 测试结果 | Windows、Python 3.12.7、PyTorch 2.6.0+cpu。执行 `python -m unittest discover -s tests -v`，阶段 1 原有 4 项与新增 7 项共 11 项通过。7 个入口的默认配置检查通过，`python -m experiments.02_whitebox --config configs/attack.yaml --check` 通过。 |
| 文件核对 | 三份冻结索引、`configs/default.yaml`、模型包装及 `src/attacks/` 下现有源码的 SHA-256 与本轮修改前一致。本节随兼容性修改写入 `docs/experiment_log.md`。 |
| 待验证 | FGSM、PGD、CW、AutoAttack 的实际运行、第三方库与模型适配，以及阶段 2 的端到端结果。阶段 1 本轮复查范围为现有单元测试与配置检查。 |

## 2026-12-10 · 阶段 2 云端白盒预实验

在云端 RTX 4090 上用 PyTorch `2.13.0+cu132` 完成 48 组预实验，覆盖 ResNet-50、ViT-Base/16，FGSM、PGD、CW、AutoAttack，以及六个扰动预算。汇总表每行对应一个模型、方法和预算，附有样本数、攻击成功率、稳健准确率、扰动实测值及算法配置。 [汇总 CSV](../results/tables/whitebox_preliminary.csv) · [对比曲线](../results/figures/whitebox_preliminary_asr.png)

| 字段 | 记录 |
| --- | --- |
| 样本 | `debug_non_test`。从阶段 1 的共同正确图中排除 200 张正式测试图，再用种子 42 抽取 10 张供两模型共用。 |
| 方法口径 | 像素空间统一使用 L∞，调试预算为 `ε = k/255`，`k ∈ {0, 1, 2, 4, 8, 16}`。PGD 为 40 步。CW 每图执行一次 ART L∞ 原生搜索，最多 100 次迭代。各档按搜索成功且实测距离不超过预算统计 ASR。AutoAttack 使用 `standard` 组合。 |
| 汇总与复核 | 每组使用一份已完成的结果，分母均为 10。由 480 条逐图记录复算成功率、L∞ 均值和最大值、L2 均值，与原始汇总一致。`ε=0` 时扰动和 ASR 均为 0，预算校验无超限。 |
| 原始记录 | 逐批运行日志、配置、逐样本 CSV 和原图保存在本地 `results/stage2/`。 |

2026-12-11，两个模型沿用同一批 10 张调试图重跑 CW。新版阈值统计已替换汇总中的 12 条旧投影结果。两模型在 `1/255` 均无成功样本，在 `2/255` 分别成功 8/10 和 4/10，从 `4/255` 起均为 10/10。共享搜索耗时记在首个非零预算，其余档位复用同一批候选。 [CW 评估口径](protocol.md#cw-与-autoattack-的报告口径)

阶段 3 在冻结样本上完成了正式评估，覆盖本节预实验之外的 `32/255` 档。 [正式运行与核验](#2026-12-12--阶段-3-冻结样本正式评估)

## 2026-12-12 · 阶段 3 冻结样本正式评估

| 字段 | 记录 |
| --- | --- |
| 运行与环境 | 本地运行编号 `full_l4_20261212_054157`。通过终端在 Colab NVIDIA L4 上执行，Python `3.13.18`、PyTorch `2.14.1+cu130`、CUDA `13.0`、timm `1.0.32`、ART `1.20.1`，评估批大小为 8。[运行清单](../results/stage3/full_l4_20261212_054157/run_config.json) |
| 模型与样本 | ResNet-50（`resnet50.a1_in1k`）和 ViT-Base/16（`vit_base_patch16_224.augreg_in1k`）沿用各自的冻结权重和预处理。FGSM、PGD 使用[正式测试集](../data/test_index.csv)的全部 200 张图，CW、AutoAttack 使用同一份[固定子集](../data/slow_attack_index.csv)的全部 50 张图。两份索引的 SHA-256 与阶段 1 记录一致。 |
| 扰动扫描 | 像素空间使用 L∞，预算为 `k/255`，其中 `k ∈ {0, 1, 2, 4, 8, 16, 32}`。PGD 为 40 步。CW 使用 ART 原生 L∞ 搜索，最多 100 次迭代，置信度为 0，各预算共用同一批搜索候选。AutoAttack 使用 `standard` 组合。[实验协议](protocol.md#扰动预算与对比口径) |
| 断点续跑 | 第一次连接中断后复用已回传的 14 个组合，重新计算尚未写出断点的 ResNet-50 CW。后续 Colab 会话回收时，本地已有 42 个组合，重新分配 L4 后从 ViT CW 续跑。最终回传 44 个断点，合计 56 个评估组合。两种模型各自的 CW 断点都覆盖七档预算。断点和历次终端日志保存在本地运行目录。 |
| 逐图与汇总核验 | 复核 7,000 条逐图记录。FGSM、PGD 各 2,800 条，CW、AutoAttack 各 700 条。逐组核对冻结样本 ID 和标签，并复算攻击成功率、L∞ 均值与最大值、L2 均值，与 56 组汇总一致。零预算的攻击成功率和扰动均为 0，各组实测 L∞ 均在预算及 `1e-6` 数值容差内。用 ViT 的原始 CW 候选表复核了各档的成功判据。 |
| 正式成果 | [逐图 CSV](../results/stage3/full_l4_20261212_054157/per_sample_results.csv)、[攻击汇总](../results/stage3/full_l4_20261212_054157/attack_summary.csv)、[架构对比表](../results/stage3/full_l4_20261212_054157/architecture_comparison.csv)、[方法差距汇总](../results/stage3/full_l4_20261212_054157/architecture_gaps.csv)、[对比图](../results/stage3/full_l4_20261212_054157/architecture_comparison.png)。跨方法比较使用共同覆盖的 50 张图。正式成果和运行清单已归入仓库。 |
| CW 中间产物 | 两种模型的预算内逐图结果和断点均已回传。原始候选 CSV 仅保留了 [ViT 的版本](../results/stage3/full_l4_20261212_054157/cw_search_vit_base_patch16_224.augreg_in1k.csv)，两种模型的候选张量 `.pt` 均未回传。 |
| 架构差异 | 50 张共同子集上，FGSM 的平均绝对差为 13.00 个百分点，CW 为 0.33 个百分点，分别是四种方法中的最大值和最小值。[逐档结果与架构解释](stage3_architecture_analysis.md) |

## 2026-12-12 · 阶段 4 扰动可视化与失败分析

| 字段 | 记录 |
| --- | --- |
| 输入与选样 | 以提交 `3538420` 的[阶段 3 正式结果](../results/stage3/full_l4_20261212_054157/per_sample_results.csv)为准，核对冻结索引、逐图分组、标签、距离、所选原图和模型权重。按 FGSM 在 32/255 下两模型是否改判分四组，各取 ID 最小的一张。 |
| 环境与隔离 | WSL2 Ubuntu 24.04，CPU，8 线程，批大小 4。Python 3.12.3、PyTorch 2.6.0+cpu、torchvision 0.21.0+cpu、timm 1.0.32、Pillow 13.0.0。依赖提前安装，实验用 `unshare -Urn` 在虚拟机中创建独立网络命名空间，仅有关闭的回环接口，无路由。进程通过本地文件读取数据和权重，启用 `HF_HUB_OFFLINE=1`。 |
| 运行与输出 | [复现命令](../README.md#阶段-4--扰动与失败案例) · [终端日志及输出 SHA-256](../logs/04_visualization.txt) · [四幅对照图与分析](stage4_failure_analysis.md) · [逐图复现表](../results/tables/stage4_cases.csv) · [阶段 3 失败样本及 PGD 对照](../results/tables/stage4_failures.csv) |
| 复核 | 4 张图 × 2 模型 × 7 档共 56 条，实测 L∞ 与阶段 3 差值均不超过 1e−6，Top-1 一致 54 条。两处差异均为 ResNet-50，分别是电吉他 4/255、纸箱 16/255，已在图中标星。最大档 8 条预测全部一致。原始汇总和逐图文件保持不变。18 项单元测试、两套配置检查和 6 个输出文件的 SHA-256 复核通过。 |
| AI 使用 | 使用 Codex 编写复现、可视化和测试代码，执行隔离运行与数据核对，整理案例分析。 |

## 2026-12-12 · 阶段 5 双向黑盒迁移

| 字段 | 记录 |
| --- | --- |
| 输入与方法 | 基于提交 `9453cde`，两套权重和 200 张原图的 SHA-256、冻结索引与[阶段 3 清单](../results/stage3/full_l4_20261212_054157/run_config.json)一致。种子 42，非定向 FGSM，七档 L∞ 预算。两个方向分别使用源模型的前处理，并对比两种固定裁剪。[实验协议](protocol.md#阶段-5-的双向黑盒迁移) |
| 隔离与运行 | WSL2 Ubuntu 24.04，CPU 8 线程，批大小 8。依赖提前准备，`unshare -Urn` 隔离实验网络，仅有关闭的回环接口，无路由，`HF_HUB_OFFLINE=1`。Python 3.12.3、PyTorch 2.6.0+cpu、torchvision 0.21.0+cpu、timm 1.0.32。50 批评估用时 1,268.7 秒。[命令](../README.md#阶段-5--双向黑盒迁移) · [终端日志](../logs/05_transfer.txt) |
| 样本与核验 | 200 张 × 2 裁剪 × 2 方向 × 7 档，共 [5,600 条记录](../results/tables/stage5_predictions.csv)。按[干净误判清单](../results/tables/stage5_exclusions.csv)去掉 6 个 ID，194 张共同正确。零预算无扰动，全部距离在预算和 1e−6 容差内。独立复算 21 组矩阵与 42 组分方向统计，结果一致。零预算的条件成功率无定义，日志显示分子分母 0/0，CSV 留空。 |
| 成果 | [迁移矩阵](../results/tables/stage5_matrix.csv) · [各方向及条件成功率](../results/tables/stage5_directions.csv) · [对照图](../results/figures/stage5_transfer.png) · [差异分析与逐图案例](stage5_transfer_analysis.md) |
| AI 使用 | 使用 Codex 实现迁移评估、指标和绘图，运行本地隔离实验，核对逐图记录并整理分析。 |

## 单次实验记录

| 字段 | 记录 |
| --- | --- |
| 日期、阶段与成员 | |
| Git 提交和实验环境 | |
| 配置文件、样本索引和随机种子 | |
| 运行命令或日志位置 | |
| 输出数据、图表和示例位置 | |
| 异常、原因与处理结果 | |
