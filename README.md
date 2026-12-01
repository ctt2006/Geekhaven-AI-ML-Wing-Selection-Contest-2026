# Geekhaven AI/ML Wing Selection Contest 2026 — 课程实验工作区

本目录用于完成《数据科学导论》课程实验（Task 2），比赛为 Kaggle 上的
**Geekhaven AI/ML Wing Selection Contest 2026 — E-Commerce Price Prediction Challenge**。

- 比赛主页：<https://www.kaggle.com/competitions/geekhaven-ai-ml-wing-selection-contest-2026>
- 任务：根据商品类别、品牌、描述、评分和规格预测商品零售价格 `price`
- 评价指标：RMSE（越低越好）
- 课程实验截止时间：2026-12-08

## 1. 本地环境

| 项目 | 当前值 / 说明 |
| --- | --- |
| 操作系统 | Windows |
| Python | 3.13.5（Anaconda） |
| numpy | 2.1.3 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| scipy | 1.15.3 |
| matplotlib | 3.10.0 |
| seaborn | 0.13.2 |
| PyTorch | 2.11.0+cu126 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU，6 GB 显存，CUDA 可用 |
| 尚未安装 | lightgbm、xgboost、catboost、kaggle CLI |
| 日志 | Python 标准库 `logging`，同时输出到控制台和 `logs/` |

安装缺失的建模依赖：

```powershell
python -m pip install lightgbm xgboost catboost
```

说明：

- 当前 PyTorch 已是 CUDA 版本，不要再用普通 `pip install torch` 覆盖成 CPU 版本。
- 以上版本是 2026-11-30 的实测值；安装新库后请更新本表。
- 如果某个库在 Python 3.13 下安装失败，优先升级到支持 3.13 的最新版本；仍失败时再考虑用 Python 3.11 建独立虚拟环境。

## 2. 目录结构

```text
experiment/
├─ data/          # 原始数据 train.csv / test.csv / sample_submission.csv（不打包提交）
├─ src/           # 数据处理、特征工程、训练、推理脚本
├─ logs/          # 每次运行生成的 .log 文件（每条记录带时间戳）
├─ submissions/   # 不同版本的预测 CSV
├─ README.md      # 本文件：环境、目录、运行方式
└─ exp-challenge-2026.pdf  # 课程实验要求原件
```

## 3. 数据放置

将 Kaggle Data 页面下载的三个文件放到 `data/`：

```text
data/train.csv
data/test.csv
data/sample_submission.csv
```

注意：

- 原始数据体积可能较大，**不要**打进最终提交的 zip；报告中写明数据来源和下载方式即可。
- 不要重命名列或手工修改原始 CSV，所有清洗都应在 `src/` 脚本中完成，保证可复现。
- `data/` 下的原始数据不要提交到公开仓库。

## 4. 运行方式

> 当前阶段只完成了目录和 README，`src/` 中的脚本尚未创建。
> 每完成一个脚本，就在这里补充**实际可执行**的命令和输出文件说明。

计划中的脚本与顺序：

| 顺序 | 脚本（规划） | 作用 | 主要输出 |
| --- | --- | --- | --- |
| 1 | `src/01_eda.py` | 数据概况、缺失值、价格分布、字段形态排查 | `logs/` 日志、报告用图 |
| 2 | `src/02_features.py` | 清洗、类别/品牌/评分/`specs`/文本特征 | 特征表或特征缓存 |
| 3 | `src/03_train.py` | 5 折交叉验证、多模型对比、调参 | OOF 预测、模型文件、日志 |
| 4 | `src/04_predict.py` | 融合并生成提交文件 | `submissions/submission_final.csv` |

计划命令（脚本落地后以此为准）：

```powershell
python src/01_eda.py
python src/02_features.py
python src/03_train.py --model lgbm
python src/04_predict.py
```

运行前请确认当前目录是本仓库根目录（即包含 `data/`、`src/` 的这一层）。

## 5. 日志规范

所有脚本统一使用 Python `logging`，同时输出到屏幕和 `logs/` 下的文件。格式固定为：

```text
YYYY-MM-DD HH:MM:SS - LEVEL - message
```

对应的 `logging.Formatter`：

```python
fmt = "%(asctime)s - %(levelname)s - %(message)s"
datefmt = "%Y-%m-%d %H:%M:%S"
```

约定：

- 每次运行生成独立日志文件，例如 `logs/eda_20261130_163000.log`，避免多次运行互相覆盖。
- 日志至少记录：数据行列数、缺失值处理、特征维度变化、每折/每轮 Loss 与 RMSE、最佳参数、随机种子、输出文件路径。
- 训练日志按 epoch 或每 N 个 step 记录一次，不要把每个 step 都写进文件导致日志过大。
- 复跑前把旧日志重命名或移到工作区外备份，不要直接删除，保留实验过程证据。

## 6. 最终提交物

按课程要求打包：

- 实验报告 PDF
- 全部可运行代码（含本 `README.md`）
- 自己运行生成的 `.log` 文件
- 最终 `submission_final.csv`（可选，建议附上）

压缩包命名为 `姓名-学号-课程实验.zip`，邮件主题为 `姓名-学号-课程实验`，发送至 `ds_intro2026@163.com`。

## 7. 备注

- 该比赛已结束，课程说明中写明支持补交；补交可以获得评测分数，但通常不会进入原排行榜排名，报告中的“比赛排名”需要用分数与公开榜单做近似对比，并向助教确认写法。
- 比赛 Rules 中有模型/API 限制（例如预训练模型参数量上限、禁止闭源或商用 LLM API），使用预训练模型或外部工具前先阅读 Rules 页。
- 组队与选题的课程截止节点为 2026-10-20；如果还没有在课程在线表格中登记，尽快联系助教确认。
