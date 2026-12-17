# 全新环境独立复现验证（2026-12-17）

本次起点为 `9f7470114647372a6e3b69b0299bbb0c1eb0070d`。核心 800 次真实 GPU 测量全部完成；克隆设备上追加窗口另完成 744 次，共 **1544 次完整批次正式测量**。用户随后要求因余额不足停止，其余任务已停止，不能称为全项目完整复现。

[逐项状态](experiment_status.csv) · [新旧数值差异](original_vs_new.csv) · [报告表图索引](report_index.csv) · [验证范围](verification.json) · [数据哈希](dataset_manifest.csv)

## 助教最简入口：先在 CPU 复算已发布归档预测

1. 安装 64 位 Python 3.12。下载并完整解压原公开 [FastNSF_G3.zip](https://github.com/lrj-666930/ai206-scene-flow/releases/download/fastnsf-reproduce-20261213/FastNSF_G3.zip)。内层 `FastNSF_reproduce.zip` 保持压缩。
2. 进入含 `one_click.py` 的 G3 目录，执行：

```bash
python one_click.py
# 已下载官方固定版本 demo ZIP 时：
python one_click.py --zip /path/to/demo-data-v2.zip
```

该命令安装 CPU 依赖，获取并校验输入，将归档逐点预测与 GT 重新评分。CPU 结果中的秒数是历史 GPU 时间，**不是本次新测时间**。本次对六批 3844 条归档记录复算通过，最大逐次 EPE 差为 2.7939677238464355e-7 m。只运行 `--check-only` 属于文件完整性检查，不属于精度复算。

CPU 标准指标另见 [原表10入口](../table10_cpu/README.md) 与 [独立场景 CPU 入口](../../experiments/g3-heldout-av2-20261216/CPU.md)。本次两套归档标准评分均已实际完成，不能与新 GPU 预测混用。

## 新 GPU 五组测量：已从新环境验证

在独立 Python 3.12 环境中、G3 目录执行下列安装命令。系统需有匹配 CUDA 12.8 的驱动、NVCC 和 C++ 编译器。

```bash
python -m pip install -r requirements-train.txt matplotlib==3.10.5 ninja setuptools==69.5.1 wheel
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install FastGeodis==1.0.5 --no-build-isolation --no-deps
python one_click.py --gpu --zip /path/to/demo-data-v2.zip --runtime /path/to/new-run
```

`setuptools==69.5.1` 修复全新环境中 `pkg_resources` 缺失的构建失败。首次失败、修复过程及第二套干净环境的 CPU 复算/GPU 等价性试跑日志分别保留于 `logs/`，未改变模型或评价规则。新运行目录必须为空，避免覆盖旧输出。

等待 `FastNSF/rerun/graph_controls/results/progress.json` 的 `state=complete`，再读取比较表和预测审计。31 对、种子 42069/42070、两次计时，每组124次，共620次。原报告误差、停止规则、计时范围、冻结控制器保持不变。

本次设备报告为 NVIDIA vGPU-48GB（49140 MiB，计算能力8.9），驱动580.76.05。不能从该名称推断物理GPU型号。重建的32份距离场张量均与原哈希不同，完整差异见 `manifests/new_distance_field_audit.json`；不能据此证明单一因果来源。

| 方法 | 新动态 EPE（m）↓ | 新均时（s）↓ |
|---|---:|---:|
| A | 0.472266 | 0.571714 |
| A_CG | 0.472266 | 0.309775 |
| B500 | 0.202359 | 3.144662 |
| B500_CG | 0.202359 | 1.346736 |
| G3 | 0.216015 | 0.981200 |

A/A_CG、B500/B500_CG 的对应预测逐点一致，CUDA Graph 加速成立。G3 改善 A_CG 动态误差并较 B500_CG 节约平均时间的主要折中结论成立；新数值并非历史数值的逐点重现。

## 三个独立场景：180次完成

使用 [原 README](../../experiments/g3-heldout-av2-20261216/README.md)、`freeze.json` 和 `pairs.json`，固定三个场景和15对，不换样、不重训。三个新 H5 的字节哈希全部与原冻结值一致。

本次独立使用 Python3.8.10、torch2.0.0+cu118、FastGeodis1.0.4。系统只有CUDA12.8时，必须另装CUDA11.8工具链并设置CUDA_HOME。已测试的构建修复是显式固定 `cuda-nvcc=11.8 cuda-cudart-dev=11.8 cuda-cccl=11.8 cuda-cudart=11.8 cuda-version=11.8`；仅固定NVCC/开发头文件可能被求解器混入较新的runtime。CUDA_HOME下需同时存在NVCC、Thrust头文件及可链接的libcudart。全部安装日志与包清单见 `logs/`。

数据准备除原依赖外还需 `tqdm`、`fire`；绘图需可用的中文字体，本次安装开源 `fonts-noto-cjk` 后重跑成功。冻结MLP参数用原 `export.py` 导出，GPU只执行 `bench.py` 的优化和推理；使用原 `score.py`、`audit.py` 和 `plot.py`。未训练或改阈值。

| 方法 | 新 FD（m）↓ | 新 Three-way（m）↓ | 新均时（s）↓ |
|---|---:|---:|---:|
| A_CG | 0.294101 | 0.126522 | 0.456178 |
| B500_CG | 0.162578 | 0.100575 | 1.795178 |
| G3 | 0.218912 | 0.109335 | 1.109118 |

动态误差与时间折中仍有支持；**历史上G3的Three-way略优于B500_CG的排序本次未复现**。每种子覆盖777338/815752个点；本批122条控制器决策与冻结pickle前向核验一致，不等于与历史134条决策相同。

## 克隆实例的追加窗口批次：744次完成

克隆后设备报告为 NVIDIA GeForce RTX4090、49140 MiB，驱动595.71.05。原800份核心预测SHA-256核验通过。旧设备138次部分计时保留，没有与新设备混合。

本批使用原 `reproduction/run_history.py budget --pack RUNTIME --out NEW_DIRECTORY`，六组、每组124次，完整744次及预测审计通过。原脚本已经直接加载冻结策略，无重训；见 `budget_gpu/`。两个设备的秒数单独保存，不拼接公平速度表。

## 三种证据的边界与未完成项

- 文件检查：归档SHA、运行ID、预测映射及冻结代码核验；不能替代GT评分。
- 归档复算：六批3844条记录、粗算精修2068份预测、独立场景180条记录；合计6092条记录核验，不将标准指标的重复评分另算独立实验。
- 真GPU运行：主场景620、留出180、追加窗口744。所有新耗时来自对应设备；预测审计均通过。
- P1：最终在本地用默认网络配置取得官方 `argoverse.zip` 和 `seflow_best.ckpt`，SHA与原记录一致；因用户预算要求停止，212样本和SeFlow31对的新GPU推理未执行。SeFlow实际训练帧清单仍未核实。
- 其余P2：门槛批次中止，M0–M4/宽度/粗算/初版/G1–G3/几何队列停止；不以预备脚本或历史汇总称为本次GPU完成。早期车辆原初态快照缺口保留。
- **新预测尚未上传Release。** 本目录提交逐次指标、源索引审计、预测哈希和日志，原始新NPZ仍保存在用户实例数据盘。不能把本目录当作可离线复评分新预测的完整分发包；需重新运行模型，或后续正式发布预测包。

## 文件与代码归属

FastNSF 作者优化、网络和距离变换实现来自 [Lilac-Lee/FastNSF](https://github.com/Lilac-Lee/FastNSF/tree/386ab3862be22a09542570abc7032e46fcea0802)。OpenSceneFlow 的AV2数据与评价器来自 [KTH-RPL/OpenSceneFlow](https://github.com/KTH-RPL/OpenSceneFlow/tree/72d2672a5dc74023a63849204c76c4d223734ff4)。SeFlow权重来自 [Zenodo13744999](https://zenodo.org/records/13744999)。保留原许可证与来源说明。

团队原有 `adaptive.py`、`mlp_opt.py`、`accelerated.py`、`controls.py`、各批次driver及原评价适配的归属，以对应目录SOURCE_README和提交历史为准，不能把上游算法整体归为团队原创。本次新增的是环境核验、原始失败记录、新运行证据、路径/依赖说明、比较与完整性校验；本次未修改优化方法或官方评价器。

## 本地检查已发布证据

```bash
python reproduction/fresh_gpu_verification_20261217/verify_evidence.py
```

这只核验已提交文件的SHA、完整批次记录数和审计字段，**不运行GPU，也不重新计算GT指标**。B1已有至少一项新环境端到端评价的证据；全报告R1、B1满分仍需考虑索引中的缺口。B2/R3应与原报告来源和贡献声明一起审查；R2的SeFlow帧级隔离仍未证实。本次不代替教师评分。
