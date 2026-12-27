# G3 独立场景 · CPU 复核

先克隆本仓库，在仓库根目录执行以下命令。私有仓库需要读取权限。已登录 GitHub CLI 时可直接下载，也可以从 [Release](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/g3-heldout-av2-20261216) 手动下载两个 ZIP 放到 assets 目录，不用解压。

```sh
gh release download g3-heldout-av2-20261216 -R lrj-666930/ai206-scene-flow -D assets -p 'G3_*.zip'
python experiments/g3-heldout-av2-20261216/verify_cpu.py assets
```

这条命令仅使用标准库，检查两个包的 SHA-256、180 次运行的预测映射和 134 次控制器判断。78 个 NPZ 按内容去重，重复计时以及部分策略产生了相同预测。每个 NPZ 仅有 residual_flow、source_indices、best_step。决策包每次运行一个 decisions.json，未调用控制器时为空列表。完整性校验不能代替精度复算。

## 用真值重新计算精度

使用 Python 3.12 独立环境。需要三个原始 H5 和 [OpenSceneFlow](https://github.com/KTH-RPL/OpenSceneFlow/tree/72d2672a5dc74023a63849204c76c4d223734ff4) 评价器。下列命令使用 Linux 或 Git Bash，Windows 也可分别执行 Python 命令。请保持评价器源码 LF 换行。不要使用 python -O。

```sh
git -c core.autocrlf=false clone https://github.com/KTH-RPL/OpenSceneFlow.git OSF
git -C OSF -c core.autocrlf=false checkout 72d2672a5dc74023a63849204c76c4d223734ff4
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 scipy==1.15.3 h5py==3.16.0 pandas==2.2.3 tabulate rich==14.3.4 pyarrow==17.0.0 opencv-python==4.11.0.86
python -m pip install av2==0.2.1 --no-deps
python experiments/g3-heldout-av2-20261216/verify_cpu.py assets --data heldout-run/data --osf OSF --out checked
```

**没有 H5 时**，请按[数据准备环境](README.md)配置 OpenSceneFlow 的预处理依赖。只需执行下面的数据准备步骤，无需运行 FastNSF。数据来自 AV2 官方 val，不包含在 Release 中。已有独立验证工作目录时直接使用其中的 data/，不能用旧的 31 对 demo 数据代替。

```bash
export PYTHONPATH="$PWD/OSF"
mkdir -p heldout-run/masks
curl -fL --retry 4 https://argoverse.s3.us-east-1.amazonaws.com/tasks/3d_scene_flow/zips/val-masks.zip -o heldout-run/masks/val-masks.zip
python experiments/g3-heldout-av2-20261216/prepare_hold.py heldout-run
cmp heldout-run/pairs.json experiments/g3-heldout-av2-20261216/pairs.json
```

输出目录必须不存在。成功时显示 CPU metrics match，结果在 checked/results/。程序重用 score.py 和原表 10 的掩码逻辑，对 frames、scenes、seeds、summary 四张表逐行核对整体 EPE、FD、FS、BS、Three-way 和动态 BNEPE，逐帧米制误差的绝对容差为 2e-6 m（跨环境复核曾出现约 1.103e-6 m 的差异）。汇总和动态 BNEPE 的容差仍为 1e-6，样本标识与点数必须完全一致。逐项差异见输出目录下的 differences.csv。每组 30 个精度样本，耗时引用已归档的 V100 实测值，CPU 不重新测量 GPU 时间。完整 GPU 复现见 [rerun.sh](rerun.sh)。
