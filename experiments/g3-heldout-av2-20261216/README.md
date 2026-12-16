# G3 在三个独立 AV2 场景上的验证

[汇总](results/summary.csv) · [逐场景](results/scenes.csv) · [逐帧与种子](results/frames.csv) · [180 次计时](results/per_run.csv) · [决策核对](results/decisions.csv) · [冻结配置](freeze.json)

![同批次精度与耗时](results/tradeoff.svg)

左图看动态前景，右图看三类等权平均。向左更快，向下误差更小。V100 上 A_CG 最快（1.148 s），B500_CG 的 FD 最低（0.1504 m）。G3 平均 3.180 s，FD 0.1695 m，Three-way 0.0954 m。比 A_CG 的 FD 低 38.2%，但整体 EPE 从 0.0600 升至 0.0718 m。比 B500_CG 少用 29.5% 时间，动态 BNEPE 较高。三场景不足以证明普遍优势。不能把旧 4090 D 的时间当作同机对照。

## 清单和计分

- 以 169bf44fa30ffd4e7a439d4fb29f9e661742654b 为基线，复用表 10 归档循环与原 MLP，见 freeze.json。先从官方 val-masks.zip 中提取 .feather 条目的首段目录，去重排序共 150 个，以 Python random.Random(1216).shuffle 取前三。核对 [历史排除表](excluded.csv)，无交集。每场景取带掩码且有下一扫的时间序列中 floor(j*(N-1)/4)，j=0..4，目标为紧随其后的扫描。见 [pairs.json](pairs.json)。无按结果换样。
- 旧场景首个测试帧仅用于 6 项 [图执行等价验证](validation.json)。每对先预热 3 轮，正式每次前 3 轮正常执行，第 4 轮建图，Adam 在图外。三个方法、两种子、两重复在帧对内打乱。相同种子重建初始参数，同一对共用冻结距离场，每次仍计新建成本。同步 GPU 后从建网计至最佳预测回传，含控制和建图，排除读盘、预热、评分、保存及清理。P95 取 60 次原始时间分位数。
- 每组按 15 对 × 2 种子计分。逐点预测两次 SHA256 一致。每种子 777338 / 815752 个有效非地面点评分。覆盖范围与 [第一步](../../reproduction/table10_cpu/) 一致。整体 EPE 先按评分点平均，再按组合等权。FD/FS/BS 分别为动态前景、静态前景、静态背景，Three-way 为三者均值。动态 BNEPE 先汇总类别与速度桶内的误差和真值位移，再按非空桶、非空类别平均，不能平均逐帧 BNEPE。legacy_check.csv 为相同 CPU 环境核对旧预测的结果，未混入新场景。
- 场景 2ff4f798、种子 42069，起始时间 315974486059905000 时 G3 从 114 轮延至 500 轮，FD 从 0.771 降至 0.215 m。315974478059539000 时在 139 轮停止，FD 仍为 0.638 m，固定 500 轮达到 0.202 m。种子 42070 在 315974474560006000 追加后 FD 从 0.049 升至 0.139 m。
- 复核 134 次决策与原 pickle 推理一致。训练环境与本次 scikit-learn 版本不同，export.py 将原 StandardScaler 和 MLP 的参数无训练地转为数组，bench.py 恢复前向。原始日志见 logs/，控制器逐次收益见 results/decisions.csv。独立输入 H5 保留在本地。纯预测和逐次决策已发布到 [Release](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/g3-heldout-av2-20261216)，可按 [CPU 复核说明](CPU.md) 核对。

## 从空目录运行

先按 [表 10 复现说明](../../reproduction/table10_cpu/README.md) 准备解压后的 runtime/FastNSF、demo/val 原始 H5 与 OpenSceneFlow 源码 72d2672a5dc74023a63849204c76c4d223734ff4，使用 Linux LF 换行。源码目录需直接包含 src 和 dataprocess。无需重新训练。GPU 环境 Python 3.8.10、torch 2.0.0+cu118、FastGeodis 1.0.4、numpy 1.24.2、h5py 3.11.0、scikit-learn 1.3.2、av2 0.2.1、pandas 2.0.3、pyarrow 17.0.0、scipy 1.10.1、rich 14.3.4、opencv-python 4.11.0.86、tabulate，另按 OpenSceneFlow 补齐预处理依赖。另备 Python 3.12，安装 numpy==2.3.2 scikit-learn==1.9.1 pillow。修改以下绝对路径，激活 GPU 环境。脚本会下载官方掩码、地图和选定的扫描及标注。

~~~bash
H=/repo/experiments/g3-heldout-av2-20261216
mkdir heldout-run && cd heldout-run
export CJK_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
bash "$H/rerun.sh" /G3/runtime/FastNSF /OpenSceneFlow /demo/val /env312/bin/python
~~~

运行后查看 results/summary.csv 和 results/tradeoff.png。若下载中断可在本次工作目录重跑 python prepare_hold.py . 并按 rerun.sh 后续命令继续。跨机器重建距离场和不同 CUDA 内核可能影响数值及停止位置。保留新 freeze.json 用于核对。原始 .pt 距离场未上传。预测和控制器推理只使用两帧输入，GT 用于评分。
