# 2025 MCM C · Olympic Medal Tables

**2025 Mathematical Contest in Modeling — Finalist (F 奖)**  
Problem C: Models for Olympic Medal Tables · Team 2514137

研究 2028 年洛杉矶奥运会奖牌预测与优秀教练效应。仓库保存比赛论文、原始代码、图表与预测结果，并提供赛后整理的中文 Notebook 和独立修订基线。

## 比赛工作

- 比较随机森林、线性回归与 XGBoost，探索金牌数和总奖牌数预测。
- 分析各国优势运动项目及项目设置与奖牌分布的关系。
- 以刘国梁、鲍勃·鲍曼和格伦·米尔斯为案例，讨论优秀教练效应。
- 分析模型对树数量的敏感性，将结果组织为竞赛论文和建议。

[比赛论文](2025美赛/2025C.pdf) · [原始成果](2025美赛/) · [复现范围与技术说明](docs/reproduction.md)

## Notebook

| 文件 | 内容 | 性质 |
| --- | --- | --- |
| [01 比赛复盘与数据检查](notebooks/01_比赛复盘与数据检查.ipynb) | 官方数据检查、原代码诊断、历史输出对比 | 赛后复盘 |
| [02 修订基线与时间回测](notebooks/02_修订基线与时间回测.ipynb) | 滞后特征、滚动回测、灵敏度分析、2028 条件预测 | 赛后新增 |

两份 Notebook 已从头运行并保存输出。**官方五份原始数据已齐全，但当年全部分析代码未完整保存；本仓库不声称整篇论文可复现。** 新增代码与比赛原始成果分开保存，不能用新增结果代表当年提交结果。缺失项与已知问题见[技术说明](docs/reproduction.md)。

## 在 VS Code 中运行

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/setup_macos.py
.venv/bin/python -m ipykernel install --sys-prefix --name mcm2025 --display-name 'Python (MCM 2025)'
```

选择 `.venv` 的 Python 内核运行 Notebook。也可以执行 `.venv/bin/python scripts/analysis.py`。
Windows 使用 `.venv/Scripts/python.exe` 替代 `.venv/bin/python`。依赖记录的是赛后验证环境。

## 目录

- `2025美赛/`：比赛论文、代码与历史结果。
- `notebooks/`：赛后中文 Notebook（含输出）。
- `scripts/archive/`：原代码 Python 副本，仅调整输入路径。
- `scripts/`：数据下载、环境修复与修订分析脚本。
- `data/official/`：官方五份数据及 SHA-256 来源清单。
- `outputs/`：赛后运行结果。
- `docs/`：复现边界与技术说明。

## 数据来源与归属

为方便网页上传，运动员表以 `summerOly_athletes.csv.gz` 无损压缩保存；Notebook 和脚本可直接读取。解压后的内容与官方 CSV 完全一致。本地原始 CSV 保留。需要未压缩五表时，运行 `.venv/bin/python scripts/download_data.py`。


数据来自 [COMAP 2025 官方赛题页面](https://www.contest.comap.org/undergraduate/contests/mcm/contests/2025/problems/)及其 [C 题数据包](https://www.contest.comap.com/undergraduate/contests/mcm/contests/2025/problems/2025_Problem_C_Data.zip)。可运行 `scripts/download_data.py` 重新下载；来源与哈希见 `data/official/source.json`。

比赛成果为团队合作完成，不表示所有内容由账号持有人独立完成。官方数据与赛题的权利归原权利人所有。第三方参考论文未纳入公开文件。
