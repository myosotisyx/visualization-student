# Project 2 · Iris 分类器可视化

使用 scikit-learn 的 Iris 鸢尾花数据和 Matplotlib，比较逻辑回归和随机森林在花瓣特征空间中的预测，并用三维视图解释二分类逻辑回归。

## 复现步骤

建议使用 Python 3.12。在项目根目录执行：

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --completed
```

Windows PowerShell 中使用 `.venv\Scripts\Activate.ps1` 激活环境。默认输出目录为 `outputs/`，可通过 `--out 路径` 指定其他目录。终端打印验证准确率、混淆矩阵与错分样本，行号从 0 起算。

## 文件结构及输出

| 文件或目录 | 用途 |
| --- | --- |
| `main.py` | 数据划分、训练、评估、保存图像和读取历史状态 |
| `tasks.py` | 决策区域、二维概率、三维平面、三维概率和单状态绘图 |
| `requirements.txt` | Python 依赖范围 |
| `data/` | 课程提供的学习状态 NPZ 与准确率 CSV |
| `task-sources/` | 课程四项绘图任务讲义 |
| `outputs/` | 七张可复现结果图 |

| 任务 | 图文件 |
| --- | --- |
| 1 | `logistic_regions.png`、`forest_regions.png`、`logistic_probabilities.png`、`forest_probabilities.png` |
| 2 | `boundary_3d.png` |
| 3 | `probability_3d.png` |
| 4 | `learning_replay.png` |

Iris 由 `sklearn.datasets.load_iris()` 本地加载。二维部分按三类分层划分 105 条训练、45 条验证，随机种子为 42，标准化参数只从训练集估计。随机森林使用 100 棵树和种子 42。三维部分取两种非 setosa 花的 100 条样本，在原始厘米坐标中拟合独立二分类模型。

扩展使用课程提供的权重、偏置和准确率记录。以同一标准化探针网格计算第 0、15、300 轮的预测，配合完整训练与验证准确率曲线比较边界演变。该历史模型和 Task 1 现拟合模型各自运行。

## 实验验证

2026-12-10 使用 Python 3.12.14 重新运行全部任务，七张图均成功生成；逻辑回归 41/45、随机森林 43/45，与报告一致。全部 301 个保存状态的训练与验证准确率重算后均与课程 CSV 在 1e-6 容差内一致。原始数据与课程提供文件一致。

`verification/run.log` 保存实际运行结果，`verification/checks.json` 保存环境和检查项目。核验环境的直接依赖通过 `python -m pip install -r requirements-verified.txt` 安装。此文件固定直接依赖，不锁定全部间接依赖。
