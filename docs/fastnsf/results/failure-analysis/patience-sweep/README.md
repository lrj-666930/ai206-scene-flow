# FastNSF 早停耐心值对照

在原 AutoDL 017 的 Tesla V100-PCIE-32GB 上，使用旧 AV2 Sensor demo val 的同一场景和 31 对输入。对照原配置 10，测试耐心值 5、10、20、30、50。真实帧序、有效配置和评分由试跑与正式运行分别核验。 [旧失败分析](../README.md) · [实际帧清单](manifest.csv)

![五档误差与耗时对照](patience-tradeoff.png)

[主图 PDF](patience-tradeoff.pdf) · [五档汇总 CSV](summary.csv) · [逐帧结果 CSV](per-frame.csv)

[当前双车案例图与快照复跑](../vehicle-patience-replay/README.md)。原 31 对五档证据沿用本页。

## 实验与评分口径

- OpenSceneFlow 固定提交 `72d2672a5dc74023a63849204c76c4d223734ff4`。沿用原 AV2 数据加载器、GPU 子进程种子 42069、最大前向迭代数 5000、损失改善阈值 0.00005、优化器和历史最低损失的预测导出规则。 [生效配置](config.yaml) · [诊断补丁](diagnostic.patch)
- 原 AV2 环境为 Python 3.8.10、PyTorch 2.0.0+cu118、CUDA 11.8、FastGeodis 1.0.4、NumPy 1.24.2、h5py 3.11.0。 [GPU 和驱动记录](gpu.txt)
- 每个帧对按 10、5、20、30、50 执行。原顺序中每对仅构建一次模型输入及距离图。第一次前向前保存权重、输入、网格轴、距离图、空 Adam 更新状态和 Python、NumPy、PyTorch CPU/CUDA 随机状态，每档恢复同一份起点。公开于表中的步数从 1 开始。发生早停的最后一次前向不执行更新。FD 候选规则在看正式结果前确定。
- 每档计时在 GPU 同步前后覆盖优化循环，含前向、损失计算、早停判定和 Adam 更新。预计算、共享初态保存或恢复、额外 GPU 到 CPU 传输、评分及导出均在计时之外。固定顺序计时，未随机轮换顺序；较小的耗时差值可能受 GPU 状态影响。
- FD 是原 AV2 评价器的前景动态端点误差。评价先套用发布掩码、去地面、有效流、非 NaN 和源点 XY 半径 ≤35 m 的规则。动态阈值为扣除自车刚体流后真值位移 ≥0.05 m。帧内使用原评价器，帧间等权平均。若遇无有效 FD 点的帧，旧评价器返回 0，聚合沿用这项约定；表中另列 FD 有效帧数。整体 EPE 是同一有效评估范围内逐点三维 EPE，跨帧按点数加权。Three-way 另列，使用原评价器 FD、BS、FS 三项等权均值。

## 31 对五档结果

| 耐心值 | 成功 | FD 有效帧 | 平均优化时间（s/对） | FD（m） | 整体点加权 EPE（m） | Three-way EPE（m） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 31/31 | 31 | 0.395586 | 0.850632 | 0.138792 | 0.303100 |
| 10 | 31/31 | 31 | 0.817875 | 0.512995 | 0.089479 | 0.190377 |
| 20 | 31/31 | 31 | 1.358086 | 0.371369 | 0.070135 | 0.146530 |
| 30 | 31/31 | 31 | 1.823812 | 0.290876 | 0.061583 | 0.119699 |
| 50 | 31/31 | 31 | 2.938264 | 0.243264 | 0.054940 | 0.108490 |

**旧 31 对上的候选折中值为 50。** 五档最低 FD 的 1.05 倍为 0.255428 m。相对原配置 10，平均耗时变化 +2.120389 s/对，FD 变化 -0.269731 m，整体 EPE 变化 -0.034539 m。样本来自同一场景。

无有效 FD 点的帧对（从 1 开始）为 无。

## 核验

两对试跑的 10 份预测复评通过后运行全量。主实验包含 155 份独立导出的预测，全量前缀差值均为 0。Windows 重新核验全部逐步曲线和 31 份初态的下载哈希，从第 1、7、19、31 对抽查 24 份预测的 FD 与 EPE。两个证据包的 SHA-256 均与服务器一致。

正式实验服务器目录为 `/root/autodl-tmp/ai206-scene-flow/runs/patience-sweep.zrwjzg/`，完整命令和控制台保存在该目录下的 `full/`。Windows 初态与预测包分开归档，见[证据索引](evidence-index.csv)。

## 复现命令和证据

将此目录的脚本与输入哈希清单复制到 **AutoDL 上一个新建的空实验目录**。保留团队已有的原 AV2 环境、固定上游源码、导出补丁和归档。运行脚本会先执行两对试跑，通过复评后继续全量。实际服务器路径和命令已另存。

```bash
bash /path/to/new-run-directory/run.sh
```

下载证据后，将完整预测包解压到可写目录。下方命令使用包含固定 OpenSceneFlow 代码的 `PYTHONPATH`，以及具有 NumPy、h5py、PyTorch 和 AV2 评价器依赖的 Python，在 CPU 上从预测重建原归档 CSV 与候选记录。原归档及证据建议通过团队私有渠道获取，并按证据清单校验。

```bash
export PYTHONPATH=/path/to/opensceneflow-fastnsf
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python summarize.py /path/to/original-fastnsf-archive /path/to/writable-evidence/full 31
python plot.py /path/to/writable-evidence/full
python report.py /path/to/writable-evidence/full
```

[证据位置与 SHA-256](evidence-index.csv) · [实际命令](command.sh) · [共同损失前缀](prefix.jsonl) · [候选记录](choice.json) · [前缀复评脚本](summarize.py)

这个候选值只描述同一场景中的旧 31 对表现。后续一般化判断需要未参与本次选择的场景。

完整原始包保持原哈希，包含当时附带的四份 60/70 档历史预测和旧案例 CSV。此处版本化表格只保留五档主实验行。原脚本和日志以归档实验口径保留，可重建历史记录。
