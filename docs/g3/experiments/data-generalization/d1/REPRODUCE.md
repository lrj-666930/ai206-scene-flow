# D1 复核与复跑

## 查看与重画

在仓库根目录用 Python 3.12 和 matplotlib 3.11 运行下行命令。从归档 CSV 汇总三次训练的均值和样本标准差，重画 PNG、PDF。请在临时工作副本执行，防止改动原图。

```bash
python docs/g3/experiments/data-generalization/d1/plot.py
```

## 复算现有预测

完整文件位于团队 AutoDL 数据盘 `/root/autodl-tmp/g3-d1-v1`。需要实例访问权，或请团队按[哈希索引](results/evidence.sha256)交接 data、results/runs、pairs.json、results/per_run.csv。模型、点云与预测不进入 Git。以下命令在该实例 Linux 终端执行，评分输出另存，不需要 GPU 训练。

```bash
cd /root/autodl-tmp/g3-d1-v1
set -eu
work=$(mktemp -d "$PWD/recheck.XXXXXX")
mkdir "$work/results"
for f in data repo src dataprocess pairs.json check_cpu.py arrays.py rescore.py; do ln -s "$PWD/$f" "$work/$f"; done
ln -s "$PWD/results/runs" "$work/results/runs"
cp results/per_run.csv "$work/results/"
export PYTHONPATH="$PWD/jit:$PWD/deps:$PWD/tab:$PWD/vision:$PWD/extra:$PWD/fix:$PWD/scoring"
(cd "$work" && ../py -B rescore.py)
cmp results/summary.csv "$work/results/summary.csv"
```

## 在同一克隆环境独立重跑

需要原训练归档 fastnsf_adaptive（code、data、results）、公共挂载、四个历史 H5、原始权重和 63 份缓存。操作前检查余量，至少为新增训练原料及留出距离图留出空间。不要并发启动两个副本。以下命令使用原机依赖和脚本，独立输出，不改历史目录。

```bash
set -eu
cd /root/autodl-tmp
src="$PWD/g3-d1-v1"
run=$(mktemp -d "$PWD/d1-rerun.XXXXXX")
cd "$run"
for f in py repo dataprocess src jit deps tab vision extra fix scoring masks.zip pairs.json; do ln -s "$src/$f" "$f"; done
cp "$src"/*.py "$src/reproduce.sh" .
nohup bash reproduce.sh > run.log 2>&1 </dev/null &
echo "$run"
```

断点恢复在同一新目录重新执行 `bash reproduce.sh`。依照 verified.json、逐轨迹落盘目录、模型元数据和逐次测试 metrics.json 核验已完成项。半成品或校验冲突应先排查。新运行时间、距离图和浮点数可能有波动。重跑脚本合并了实际分阶段使用的 [batch.sh](batch.sh)、[resume.sh](resume.sh) 与 [after.sh](after.sh)，已知需全帧筛查的四个场景直接全筛。首次运行先完成单对两种子检查。重跑脚本本身未再跑第二轮完整 GPU 实验。

## 版本与来源

- 代码基线 dd0f17a。[原训练](../../../../../experiments/fastnsf-adaptive-20261209/adaptive.py)提供优化与收益生成，[图执行](../../../../../experiments/fastnsf-graph-controls-20261213/code/accelerated.py)提供 G3，[独立测试](../../../../../experiments/g3-heldout-av2-20261216/)提供冻结帧、H5 生成及计分。rescore.py 只适配模型名和运行数量。
- 使用 [OpenSceneFlow 72d2672](https://github.com/KTH-RPL/OpenSceneFlow/tree/72d2672a5dc74023a63849204c76c4d223734ff4) 的 dataprocess/{extract_av2,misc_data}.py 和 src/utils/{av2_eval,eval_metric}.py。官方 val-masks.zip 与原 rerun.sh 哈希一致。check_cpu.py、arrays.py 来自[团队复现包](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/fastnsf-reproduce-20261213) FastNSF_reproduce.zip，SHA-256 为 `528228fb44388e5579cb29c4a99f895f3c6943a4af8be7e956456915e088c409`。
- [原机环境](../server-audit.md)。保留原环境，独立加载 av2 0.3.6、pandas 3.1.2、pyarrow 26.0.1、shapely 2.2.0、opencv-python-headless 5.1.0.95、numba 0.68.1、llvmlite 0.50.0、tabulate 0.10.0 等。首次预处理在临时 av2 副本将无关的绘图导入延迟到渲染调用，未改几何或 GT。Numba 安装完成后可使用未改包。仅在预处理与评分中加载附加依赖。
- [提取](extract.py)、[全帧提取](all_pairs.py)、[预处理](prepare.py)、[全帧筛选](screen.py)、[测试帧定位](held.py)、[测试输入](test_inputs.py)、[轨迹](trajectory.py)、[训练](fit.py)、[推理](benchmark.py)、[复算](rescore.py)、[归档](verify.py)与[绘图](plot.py)为本轮封装。时间戳按字符串或 int64 读取，勿用 Excel 自动转换。
