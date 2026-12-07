# 《数据科学导论》Task 2 实验报告（LaTeX 工程）

本目录是一个**隔离的** LaTeX 报告工程，用于避免改动项目根目录的代码、日志和原始 README。根目录中的 `src/`、`logs/`、`outputs/`、`data/` 均未被修改。

## 1. 目录内容

```text
report_latex/
├─ main.tex                         # 报告 LaTeX 源码（XeLaTeX + ctex）
├─ main.pdf                         # 44 页最终版（清理后的报告）
├─ README.md                        # 本文件：编译、个人信息与项目说明
├─ figures/
│  ├─ eda_missing_rate.png          # 缺失率图（复制自 outputs/）
│  ├─ eda_price_distribution.png    # 价格长尾图（复制自 outputs/）
│  ├─ model_comparison_v3.png       # 全模型对比图（复制自 outputs/）
│  ├─ pred_vs_actual_v3.png         # 预测-真实散点图（复制自 outputs/）
│  ├─ 1.png                         # Kaggle 提交记录第一屏（最新在上）
│  ├─ 2.png                         # Kaggle 提交记录第二屏
│  └─ 3.png                         # Kaggle 提交记录第三屏
└─ data/
   └─ report_io_examples_v3.csv     # 输入/输出样例表（复制自 outputs/）
```

## 2. 编译方式

推荐使用 TeX Live 2023 或更新版本，并用 **XeLaTeX** 编译（不要用 pdfLaTeX）：

```powershell
xelatex main.tex
xelatex main.tex
```

或：

```powershell
latexmk -xelatex main.tex
```

需要两次编译才能正确生成目录、交叉引用和图表编号。当前模板使用 `ctex` 的 `fandol` 字体集，不依赖 Windows 商业字体；如果本机没有 Fandol，请安装 TeX Live 的 `fandol` 包，或在 `main.tex` 第 1 行把 `fontset=fandol` 改为 `fontset=windows`（需要 SimSun/SimHei 等字体）。

依赖宏包：`ctex`、`amsmath`、`amssymb`、`mathtools`、`graphicx`、`booktabs`、`tabularx`、`longtable`、`array`、`multirow`、`makecell`、`enumitem`、`xcolor`、`tcolorbox`、`listings`、`caption`、`subcaption`、`fancyhdr`、`float`、`tikz`、`url`、`pdflscape`、`hyperref`、`cleveref`。TeX Live 2023 full 已包含这些包。

## 3. 个人信息与截图

`main.tex` 顶部当前为：

```latex
\newcommand{\StudentName}{陈天添}
\newcommand{\StudentID}{PB23000073}
\newcommand{\TeamInfo}{单人独立完成}
```

已处理的位置：

1. **封面**：姓名、学号、单人独立完成；
2. **第 1.4 节表 3**：所有负责人均为陈天添；
3. **第 1.4 节图 1**：已插入 `figures/1.png`（最新提交在上，显示最终 Public/Private 分数）；
4. **附录 A**：已插入 `figures/2.png`、`figures/3.png`，并注明三屏之间的少量重叠；
5. **第 8.5 节**：已改为“单人完成说明”。

> 截图 `3.png` 右下角带有 Windows 截图工具的提示浮层，不影响分数阅读；如果希望画面更干净，可以用原截图重新截取第三屏，替换 `figures/3.png` 后重编译。

## 4. 报告内容与评分点对应

| 课程要求 | 报告位置 |
| --- | --- |
| 比赛名称、成绩、分工 | 封面、第 1.1、1.4 节，表 2–4 |
| 问题定义、RMSE、数据分析 | 第 1.2–1.3、2 节 |
| 完整特征工程流程 | 第 3 节（3.6 节为单行样本全流程） |
| 模型选择依据与原理 | 第 4 节 |
| 训练、消融、调参 | 第 5 节 |
| Loss 函数与目标变换 | 第 6 节 |
| 最终结果与输入/输出样例 | 第 7 节 |
| 个人总结与感悟 | 第 8 节 |
| 代码、日志与复现 | 第 9 节 |

## 5. 最终打包清单（课程提交）

压缩包与邮件主题均严格命名为：

```text
姓名-学号-课程实验
```

压缩包后缀为 `.zip`，发送至 `ds_intro2026@163.com`。

**必须放入：**

- `实验报告.pdf`（由 `main.pdf` 重命名）
- `README.md`（项目根目录的代码运行说明；本报告第 9 节也给出了完整版本）
- `src/*.py`（18 个脚本）
- `logs/*.log`（18 个带时间戳的日志）
- `outputs/*.png`（报告插图）
- `outputs/report_io_examples_v3.csv`
- `submissions/sub_20_ensemble_v3_calibrated.csv`

**严禁放入：**

- `data/`（约 81 MB）
- `outputs/*.pkl`、`outputs/*.npy`、`outputs/*.npz`
- `catboost_info/`
- 任何临时预览图、`.aux`、`.log`、`.out`、`.toc` 等编译中间文件

建议在打包前运行一次：

```powershell
python src/train_09_ensemble_v3.py
```

确认最终提交文件为 3,985 行、无 NaN、`id` 与 `sample_submission.csv` 顺序一致，再执行打包。

## 6. 说明

- 根目录 `README.md` 是项目早期版本，其中“尚未安装 lightgbm/xgboost/catboost”等描述已经过时；为避免改动其它文件，本工程没有修改它。报告第 9 节和本文件给出了最新环境与运行顺序。
- 报告中的全部数字来自 `logs/` 与 `outputs/`；第 7.5 节按最终融合权重复算的 OOF 误差已在正文注明。
- `main.pdf` 已清理报告中的操作清单与打包说明，并插入三张 Kaggle 截图；如修改 `main.tex`，请重新用 XeLaTeX 编译两次即可。
