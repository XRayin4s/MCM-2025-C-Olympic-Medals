# 2025 MCM C — Olympic Medal Tables

2025 年美赛 C 题项目存档与后续复盘。比赛获 Finalist（F 奖），队号 2514137。

本目录保留比赛原始材料，并在 2026 年新增中文 Notebook 与可运行脚本。
新增基线不等同于当年的获奖模型，也不声称完整复现论文。

## 从哪里开始

在 VS Code 打开本目录，按顺序阅读：

1. `notebooks/01_比赛复盘与数据检查.ipynb`：数据清单、原模型思路、目标泄漏诊断、CSV/Excel 版本差异。
2. `notebooks/02_修订基线与时间回测.ipynb`：滞后特征、滚动回测、树数量灵敏度分析、2028 条件预测示例。

选择本目录 `.venv/bin/python` 或 `Python (MCM 2025)` 内核，再点击 **Run All**。
Notebook 已保存运行输出；共用函数在 `scripts/analysis.py`，便于修改和复用。

## 目录

- `2025美赛/`：从原 RAR 解压的比赛成果；第三方参考论文已移出。其余文件保持原样。
- 无关第三方参考论文已移至废纸篓，不纳入公开成果。
- `data/official/`：COMAP 官方五份 CSV；`source.json` 记录来源与 SHA-256。
- `notebooks/`：中文分步分析。
- `scripts/`：下载、环境修复与分析函数。
- `scripts/archive/`：三份原始代码的 `.py` 副本，只调整输入路径，保留原算法和已知问题；完整网格搜索可能较慢。
- `outputs/`：本次运行产生的结果，与原始预测表分开。
- `requirements.txt`：本次验证环境的依赖快照，不是 2025 年的依赖记录。

## 官方来源

- [COMAP 2025 赛题页面](https://www.contest.comap.org/undergraduate/contests/mcm/contests/2025/problems/)
- [C 题 PDF](https://www.contest.comap.org/undergraduate/contests/mcm/contests/2025/problems/2025_MCM_Problem_C.pdf)
- [C 题数据 ZIP](https://www.contest.comap.org/undergraduate/contests/mcm/contests/2025/problems/2025_Problem_C_Data.zip)

数据由 COMAP 提供；本仓库不对官方数据或第三方参考论文另行授予许可。
若只发布代码，可保留下载脚本和来源清单，通过官方链接取得数据。

## 重建运行环境

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/setup_macos.py
.venv/bin/python scripts/download_data.py
.venv/bin/python -m ipykernel install --sys-prefix --name mcm2025 --display-name 'Python (MCM 2025)'
.venv/bin/python scripts/analysis.py
```

macOS 修复脚本让 XGBoost 使用同一环境内 scikit-learn 自带的 OpenMP 库。
其他平台自动跳过该步骤。下载脚本遇到不同的已有数据会停止，避免覆盖。

## 原方案与复盘发现

当年比较随机森林、线性回归、XGBoost，选择 XGBoost 预测金牌和总奖牌；
用随机森林讨论三名教练的影响，并改变树数量进行灵敏度分析。

保留的代码把同届 `Gold/Total` 同时用作特征与目标，存在目标泄漏。
第一版随机森林还误用金牌模型预测总奖牌。Notebook 用简化参数重现这些问题，
省略耗时的完整网格搜索，因此不声称指标精确复现论文。
同名 CSV 与 Excel 中有 19 个国家/代表队的总奖牌预测明显不一致，原文件均保留。

## 修订基线的边界

特征为届次、上一届金牌和总奖牌、过去三届平均金牌和总奖牌。
分别用 2016、2020、2024 滚动回测，与“沿用上一届”比较。
各回测只评价此前有获牌记录的代表队，不将未来获牌队伍提前加入评估。
未出现在奖牌表的国家年份填零，不能据此认定其参赛。

2028 示例仅覆盖 2024 年已获牌的 91 个国家/代表队，无预测区间、
未约束全球奖牌总量、未建模主办国和项目设置，不能当作完整赛题答案。
未获牌国家模型、国家历史名称映射、项目分析、教练因果分析仍需后续建设。
教练部分缺少原始代码与独立数据，不能仅凭论文中的预测指标确认教练影响。

未找到原始 Notebook、完整预测表生成代码、论文源文件和最终英文提交版。


## 本次运行的结果

官方运动员表有 252,565 行；原有其余四份 CSV 与下载的官方版本逐字节一致。
完整哈希记录见 `data/official/source.json`。

三届回测 MAE 的简单平均如下（单位：枚奖牌）：

| 模型 | 金牌 MAE | 总奖牌 MAE |
| --- | ---: | ---: |
| 沿用上一届 | 1.094 | 2.508 |
| 线性回归 | 1.058 | 2.777 |
| 随机森林 | 1.287 | 3.181 |
| XGBoost | 1.191 | 2.780 |

在当前特征和评价范围下，复杂模型没有稳定超过沿用上一届的基线。
这不支持“XGBoost 一定更优”的结论，也说明移除目标泄漏后需要重新评价模型。
2028 XGBoost 输出仅是运行流程示例，不是本次回测选出的最佳模型。

## 网页上传调整

运动员表以 `.csv.gz` 无损压缩保存，脚本同时兼容原始 CSV 和压缩版。来源清单中的 SHA-256 对应解压后的官方文件。
