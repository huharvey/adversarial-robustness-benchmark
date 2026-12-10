# 实验记录

终端导出或录屏及运行日志放在 `logs/`，根据实验编号关联结果文件。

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

## 单次实验记录

| 字段 | 记录 |
| --- | --- |
| 日期、阶段与成员 | |
| Git 提交和实验环境 | |
| 配置文件、样本索引和随机种子 | |
| 运行命令或日志位置 | |
| 输出数据、图表和示例位置 | |
| 异常、原因与处理结果 | |
