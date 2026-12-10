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

## 运行骨架

在仓库根目录执行。配置检查只需 PyYAML。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install PyYAML
& .\.venv\Scripts\python.exe -m experiments.01_clean_baseline --check
& .\.venv\Scripts\python.exe -m unittest discover -s tests
```

目前七个入口支持 `--help` 和 `--check`。配置检查会读取 YAML 并确认数据与输出目录存在。用 `--config` 可指定其他 YAML 文件，配置内的相对路径以仓库根目录为基准。

进入模型与数据实现阶段时，在选定 CPU 或 CUDA 环境后安装完整依赖。

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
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

新增攻击或防御时，在 `src/attacks/` 或 `src/defenses/` 实现对应接口，由相关实验入口读取参数并调用。模型预处理、数据记录格式、指标和绘图函数可以继续共用。实施进度见 [任务清单](docs/roadmap.md)，实验定义见 [实验协议](docs/protocol.md),完整题目要求见 [题目要求](docs/problem.md)。
