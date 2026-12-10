# FastNSF 学习式自适应迭代实验

4个独立场景，训练24对、验证8对、测试31对，两个初始化种子。完成126条完整轨迹及780次实际运行对照，训练梯度提升树和32/16隐藏层MLP。

## 报告、图表和数据入口

- [PDF图文报告：12页、10张图](artifacts__report__实验报告.pdf)
- [HTML图文报告：下载后打开](artifacts__report__实验报告.html)
- [实际迭代次数分布：当前讨论的箱线图](artifacts__report__02_iterations.png)
- [汇总CSV](artifacts__report__summary.csv)
- [逐帧CSV](artifacts__report__per_pair.csv) · [逐物体CSV](artifacts__report__per_object.csv)
- [车辆81、52对照](artifacts__report__vehicles_81_52.csv)
- [完整目录结构的代码、模型、报告和日志包](FastNSF_adaptive_review.zip)
- [预测与全部原始产物下载](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/fastnsf-adaptive-20261209)

本目录中的独立浏览副本使用 `__` 表示目录分隔符；例如 `artifacts__report__02_iterations.png` 对应代码包中的 `artifacts/report/02_iterations.png`。**运行代码请先解压 FastNSF_adaptive_review.zip，保留其原目录结构。**

## A～E分别做什么

| 实验 | 操作 | 动态EPE（米） | 平均秒/对 |
|---|---|---:|---:|
| A | 原始早停 | 0.431 | 0.508 |
| B | 关闭早停，固定500次前向 | 0.214 | 2.418 |
| C | 用局部距离和位移变化判断是否继续 | 0.246 | 2.418 |
| D | C类规则加水平平移探测 | 0.237 | 2.570 |
| E tree | 训练的梯度提升树预测继续收益 | 0.290 | 1.638 |
| E MLP | 训练的小型MLP预测继续收益 | 0.264 | 2.034 |
| E no probe | 去掉平移特征的树模型 | 0.323 | 1.314 |

数据为独立测试场景31对、两种初始化的帧对等权均值，未与旧V100耗时混合。树模型/MLP相对B省时32.3%/15.9%，动态误差增加35.6%/23.4%；尚未同时达到B的精度和避免正常案例追加计算的目标。MLP救回更多案例，也使用更多计算，不能据此证明它判断更准。

## 实现与复现

复用OpenSceneFlow固定版本 `72d2672a5dc74023a63849204c76c4d223734ff4` 的DT、Neural_Prior和EarlyStopping。各方法使用相同初态和每帧固定距离场，计入一次新建距离场成本；优化和检查均实际执行，正式耗时不来自完整轨迹回放。

触发原始早停后才检查。C/D/E追加承诺窗口160次，每20次记录检查，总上限500次；保留网络、Adam和历史最低DT损失预测。阈值只用验证集确定。GT仅用于离线收益标签与事后评价，判断模型的输入没有GT、真实实例或未来量。完整E方法引入了监督训练，不再是整体无需训练。

解压代码包后，按其README准备冻结的split.json和H5：

```bash
python adaptive.py --data DATA --out RESULTS --stage trajectories --cap 500 --seeds 42069 42070
python adaptive.py --data DATA --out RESULTS --stage train
python adaptive.py --data DATA --out RESULTS --stage evaluate --cap 500 --seeds 42069 42070 --sweep
python verify.py RESULTS
python verify_native.py RESULTS
```

2020项一致性检查通过；两辆车、两个种子的4次上游原始优化函数复算，停止次数一致，位移分量最大差异1.91e-6米。测试只覆盖一个独立场景，不能宣称广泛泛化。

原始H5及固定距离场留在实验服务器 `/root/autodl-tmp/fastnsf_adaptive`，固定距离场不重复放入证据包。完整预测包中 residual_flow 为自车补偿后的位移，source_indices 对应源H5点序，不能重复扣除自车运动。

## 文件索引

- [.gitattributes](.gitattributes)
- [adaptive.py](adaptive.py)
- [artifacts/environment.json](artifacts__environment.json)
- [artifacts/feature_schema.json](artifacts__feature_schema.json)
- [artifacts/inventory.json](artifacts__inventory.json)
- [artifacts/models/E_mlp.pkl](artifacts__models__E_mlp.pkl)
- [artifacts/models/E_noprobe.pkl](artifacts__models__E_noprobe.pkl)
- [artifacts/models/E_tree.pkl](artifacts__models__E_tree.pkl)
- [artifacts/models.json](artifacts__models.json)
- [artifacts/native_baseline_verification.json](artifacts__native_baseline_verification.json)
- [artifacts/report/01_accuracy_time.png](artifacts__report__01_accuracy_time.png)
- [artifacts/report/01_accuracy_time.svg](artifacts__report__01_accuracy_time.svg)
- [artifacts/report/02_iterations.png](artifacts__report__02_iterations.png)
- [artifacts/report/02_iterations.svg](artifacts__report__02_iterations.svg)
- [artifacts/report/03_decisions.png](artifacts__report__03_decisions.png)
- [artifacts/report/03_decisions.svg](artifacts__report__03_decisions.svg)
- [artifacts/report/04_ablation.png](artifacts__report__04_ablation.png)
- [artifacts/report/04_ablation.svg](artifacts__report__04_ablation.svg)
- [artifacts/report/04_vehicle_errors.png](artifacts__report__04_vehicle_errors.png)
- [artifacts/report/04_vehicle_errors.svg](artifacts__report__04_vehicle_errors.svg)
- [artifacts/report/05_validation.png](artifacts__report__05_validation.png)
- [artifacts/report/05_validation.svg](artifacts__report__05_validation.svg)
- [artifacts/report/06_case_52.png](artifacts__report__06_case_52.png)
- [artifacts/report/06_case_52.svg](artifacts__report__06_case_52.svg)
- [artifacts/report/06_case_81.png](artifacts__report__06_case_81.png)
- [artifacts/report/06_case_81.svg](artifacts__report__06_case_81.svg)
- [artifacts/report/06_case_categories.png](artifacts__report__06_case_categories.png)
- [artifacts/report/06_case_categories.svg](artifacts__report__06_case_categories.svg)
- [artifacts/report/07_threshold_sweep.png](artifacts__report__07_threshold_sweep.png)
- [artifacts/report/07_threshold_sweep.svg](artifacts__report__07_threshold_sweep.svg)
- [artifacts/report/decisions.csv](artifacts__report__decisions.csv)
- [artifacts/report/integrity.json](artifacts__report__integrity.json)
- [artifacts/report/object_recovery.csv](artifacts__report__object_recovery.csv)
- [artifacts/report/per_object.csv](artifacts__report__per_object.csv)
- [artifacts/report/per_pair.csv](artifacts__report__per_pair.csv)
- [artifacts/report/per_seed_summary.csv](artifacts__report__per_seed_summary.csv)
- [artifacts/report/summary.csv](artifacts__report__summary.csv)
- [artifacts/report/threshold_sensitivity.csv](artifacts__report__threshold_sensitivity.csv)
- [artifacts/report/training_samples.csv](artifacts__report__training_samples.csv)
- [artifacts/report/vehicles_81_52.csv](artifacts__report__vehicles_81_52.csv)
- [artifacts/report/实验报告.html](artifacts__report__实验报告.html)
- [artifacts/report/实验报告.pdf](artifacts__report__实验报告.pdf)
- [artifacts/rules.json](artifacts__rules.json)
- [artifacts/split.json](artifacts__split.json)
- [artifacts/verification.json](artifacts__verification.json)
- [data_provenance.json](data_provenance.json)
- [experiment_version.json](experiment_version.json)
- [fetch_data.py](fetch_data.py)
- [package_results.py](package_results.py)
- [prepare_data.py](prepare_data.py)
- [report.py](report.py)
- [requirements.txt](requirements.txt)
- [run.sh](run.sh)
- [upstream/fastnsf.py](upstream__fastnsf.py)
- [upstream/nsfp_module.py](upstream__nsfp_module.py)
- [verify.py](verify.py)
- [verify_native.py](verify_native.py)
