# 图像与信号处理 · 12 个可运行实验

从 [P01](P01_采样与图像质量/README.md) 开始，优先把 **P04 多线圈重建** 与 **P09 批量拟合** 做成可展示的作品。每周按 8～10 小时估算。数字是项目编号，学习顺序看下表。P03 按需插入，P08 贯穿整个过程。第 20 周以后按目标岗位选择 P05 → P11 或 P06 → P08。

## 安装环境

安装 64 位 Python 3.15.2，然后在仓库根目录打开 PowerShell。已有本仓库的 `.venv315` 时可跳过创建步骤。若 PowerShell 找不到 `py`，可将第一行改为 `& "你的 Python 3.15 安装路径\python.exe" -m venv .venv315`。

```powershell
py -3.15 -m venv .venv315
$python = ".\.venv315\Scripts\python.exe"
& $python --version
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
& $python -m pip install -r requirements.txt
& $python -m pip check
```

通过虚拟环境的解释器运行命令，无需激活环境。[依赖清单](requirements.txt) 固定了项目直接依赖的版本。上面的安装命令先获取 PyTorch CPU 版，再安装其余依赖。

## 第一次运行

全套实验使用 CPU 和合成数据，无需下载模型。运行会刷新各项目 `outputs` 下的同名文件。改参数前先把要保留的结果复制到 `reports`。

```powershell
$python = ".\.venv315\Scripts\python.exe"
& $python -X utf8 run.py P01
```

将 `P01` 换成对应编号即可运行其他单项，例如 `P04`、`P09` 或 `P12`。运行全套默认实验并检查输出时，按以下顺序执行。

```powershell
& $python -X utf8 run.py all
& $python -X utf8 verify.py
```

| 建议时间 | 项目与学习卡 | 面试主问题 | 结果 |
|---|---|---|---|
| 第 1～2 周 | [P01 采样与图像质量](P01_采样与图像质量/README.md) | 采样行数相同，为什么横纹先消失？ | [打开结果](P01_采样与图像质量/outputs/quality.csv) |
| 第 3～6 周 · 主作品 | [P04 MRI多线圈并行重建](P04_MRI多线圈并行重建/README.md) | 多线圈怎样在同一掩模下减少折叠？ | [打开结果](P04_MRI多线圈并行重建/outputs/cases.csv) |
| 第 7～10 周 · 主作品 | [P09 MRS批量拟合加速](P09_MRS批量拟合加速/README.md) | 复用基组能节省多少时间，怎样证明没有少算？ | [打开结果](P09_MRS批量拟合加速/outputs/timing.csv) |
| 第 7 周选修，服务 P09 | [P03 MRS校正与信号处理](P03_MRS校正与信号处理/README.md) | 重复 FID 相位不一致会怎样影响平均？ | [打开结果](P03_MRS校正与信号处理/outputs/drift.csv) |
| 第 11～13 周 | [P10 三维配准与定量质控](P10_三维配准与定量质控/README.md) | 变换方向写反，如何用已知真值发现？ | [打开结果](P10_三维配准与定量质控/outputs/summary.json) |
| 第 14～15 周 | [P02 传统降噪与AI图像恢复](P02_传统降噪与AI图像恢复/README.md) | CNN 学到了什么，哪些观测被它改写了？ | [打开结果](P02_传统降噪与AI图像恢复/outputs/03_metrics.json) |
| 第 16～19 周 | [P07 模型驱动AI重建](P07_模型驱动AI重建/README.md) | 显式使用测量数据能带来多少改善？ | [打开结果](P07_模型驱动AI重建/outputs/ablation.csv) |
| 第 20 周起 · CT 前置 | [P05 图像恢复与逆问题](P05_图像恢复与逆问题/README.md) | 求解得更精确为什么仍可能更差？ | [打开结果](P05_图像恢复与逆问题/outputs/summary.json) |
| P05 后 · CT 分支 | [P11 少角度CT重建](P11_少角度CT重建/README.md) | 角度减少导致的条纹来自哪里？ | [打开结果](P11_少角度CT重建/outputs/angles.csv) |
| 第 20 周起 · 工业分支 | [P06 医学与工业图像分割](P06_医学与工业图像分割/README.md) | 漏检与误报如何分开解释？ | [打开结果](P06_医学与工业图像分割/outputs/inspection.csv) |
| P02、P06 后 · 医学分割 | [P12 仿真脑肿瘤分割](P12_nnUNet仿真脑肿瘤分割/README.md) | 为什么阳性 Dice 提升时阴性误报也会增加？ | [分割对照](P12_nnUNet仿真脑肿瘤分割/outputs/comparison.png) |
| 随主项目持续进行 | [P08 算法部署与软件工程](P08_算法部署与软件工程/README.md) | 怎样把算法交给另一位开发者复现？ | [打开结果](P08_算法部署与软件工程/outputs/summary.json) |

## 今天的第一小时

1. 前 10 分钟，预测只保留中心 32 行时，横纹和竖纹哪个更难分开。
2. 用 20 分钟比较 [中心截断](P01_采样与图像质量/outputs/bars_central.png) 与 [混合采样](P01_采样与图像质量/outputs/bars_mixed.png)。先看图，再核对 H1、V1 和全图 NRMSE。
3. 用 20 分钟把新模体种子 15 改成 16，保持掩模不变，记录哪些结论保持稳定。
4. 最后 10 分钟写下一个反例。下次从 [PSF 数据](P01_采样与图像质量/outputs/psf.csv) 解释副峰位置。

## 从示例走到作品

[主作品周计划](主作品周计划.md) 给出每周要交的证据。每个项目的 README 分开列出最低掌握、提高任务、面试演练和扩展方向。**运行通过只代表程序能工作**。个人验收分四级，依次为复跑结果、独立重写核心函数、控制变量解释失败、让另一人复现并回答追问。主作品目标为第四级，选修至少第二级。

## 代码来源与边界

- 根据原目录项目规划与各 README 重排。保留 P01～P08，按规划加入 P09，另给配准和 CT 编为 P10、P11。原 P01 的 common.py 与采样逻辑分别用于 [共享算子](mri_utils.py) 和新实验，原 P02 的 03_train_reconstruction.py 改为 [mri_reconstruction_cnn.py](mri_reconstruction_cnn.py)，保留训练、验证、测试和最佳权重逻辑。
- [experiment_utils.py](experiment_utils.py) 提供 CSV、JSON 和共轭梯度，[multicoil_encoding.py](multicoil_encoding.py) 服务 P04/P07，[scratch_detection.py](scratch_detection.py) 服务 P06/P08。src 放入口，data/raw 留给授权输入，data/processed 放衍生数据，notes、references、tests、reports 供后续积累。跨项目检查集中在 [verify.py](verify.py)。
- 所有数字仅描述教学模拟。P09 尚未接入业务拟合器，P10 只覆盖离散变换。未训练工业分割模型或部署生产服务。学习卡中未勾选的实验均为后续练习。
