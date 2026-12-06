# FastNSF 车身重叠与最近邻歧义实验 · 2026-12-06

使用 AV2 同一场景的车辆 81、52，完成六条 GPU 优化轨迹和 24 组构造点云对，验证第二个猜想。

**结论：车身内部最近邻歧义存在，但现有证据不能证明它造成零运动局部最优或直接导致旧失败。** 真实位移的几何代价更低；沿 GT 方向从零位移出发损失下降。六条新轨迹都恢复主要运动，但早停可截断停留阶段。

## 阅读与下载

- [中文图文报告（下载后在浏览器打开，图已内嵌）](实验报告.html)
- [纯文字分析](实验分析.txt)
- [实验总览](results__overview.png)
- [完整证据包：保留原目录结构](FastNSF_overlap_complete.zip)
- [文件路径、字节数与 SHA-256 清单](file-manifest.json)

此目录提供每个文件的独立浏览副本。为便于一次浏览器上传，原路径分隔符使用 `__` 表示，例如 `results__vehicle_81__loss_slice.csv` 对应包内 `results/vehicle_81/loss_slice.csv`。**重跑和制图请使用完整 ZIP 解压后的目录结构。**

## 四项实验

| 实验 | 操作 | 结果 |
|---|---|---|
| A：真实最近邻 | 不动和 GT 终点分别查询完整目标/同车目标，核对实例 ID | 两车最近邻均来自同车；平均距离 81：0.403→0.092 m，52：0.870→0.117 m |
| B：损失切片 | α·GT，α=-0.25…1.5，71 档；精确 NN 与实际 DT 对照 | 零流沿 GT 有下降方向，没有在该路径发现零流低谷 |
| C：优化轨迹 | 三个初始化种子/车，冻结每对 DT，1000 步，关闭早停 | patience=10 离线回放中 5/6 导出 EPE>1 m；固定预算最低全局损失导出 EPE 约0.101–0.163 m |
| D：可控平移 | 真实车身点复制平移，2车×2方向×6距离 | 无遮挡/重新采样也可产生错误车身位置近邻；构造物理对应只对本实验有效 |

## 范围与来源

场景 `25e5c600-36fe-3245-9cc0-40ef91620c22`；车辆 81 帧对 `315966113460081000 → 315966113560278000`、753 点；车辆 52 帧对 `315966107460266000 → 315966107559799000`、630 点。

H5 的 SHA-256 与团队记录一致。复用 OpenSceneFlow 固定提交 `72d2672a5dc74023a63849204c76c4d223734ff4` 中 DT、Neural_Prior、EarlyStopping 类，保留源码与许可证。实际为新初始化、新 DT，使用 RTX 4080 SUPER、PyTorch 2.8.0+cu128、FastGeodis 1.0.5，**不是 V100 旧快照的逐步复现**。GT 和实例标记仅用于离线诊断/评价，不进入网络优化损失。

1000 步为诊断预算；时间含逐步诊断，不能与旧模型耗时直接比较。早停结果是已有轨迹的离线回放。实验仅覆盖两车，未进行跨场景泛化或 DT 独立重建方差评价。

原始 H5 与约 263 MB/份的 DT 张量保留在实验服务器 `/root/autodl-tmp/fastnsf_overlap_study/`，未进入此目录或 ZIP；哈希、来源与重新获取脚本已保留。目录包含本次六份车辆计分点残余流预测，不是旧 31 对完整预测归档。

## 独立文件索引

### 图表

- [results/D_controlled_geometry.png](results__D_controlled_geometry.png)
- [results/overview.png](results__overview.png)
- [results/vehicle_52/A_distance_cdf.png](results__vehicle_52__A_distance_cdf.png)
- [results/vehicle_52/A_nearest_neighbors.png](results__vehicle_52__A_nearest_neighbors.png)
- [results/vehicle_52/A_overlay.png](results__vehicle_52__A_overlay.png)
- [results/vehicle_52/B_loss_slice.png](results__vehicle_52__B_loss_slice.png)
- [results/vehicle_52/C_earlystop_zoom.png](results__vehicle_52__C_earlystop_zoom.png)
- [results/vehicle_52/C_optimization.png](results__vehicle_52__C_optimization.png)
- [results/vehicle_81/A_distance_cdf.png](results__vehicle_81__A_distance_cdf.png)
- [results/vehicle_81/A_nearest_neighbors.png](results__vehicle_81__A_nearest_neighbors.png)
- [results/vehicle_81/A_overlay.png](results__vehicle_81__A_overlay.png)
- [results/vehicle_81/B_loss_slice.png](results__vehicle_81__B_loss_slice.png)
- [results/vehicle_81/C_earlystop_zoom.png](results__vehicle_81__C_earlystop_zoom.png)
- [results/vehicle_81/C_optimization.png](results__vehicle_81__C_optimization.png)

### CSV

- [results/A_distance_summary.csv](results__A_distance_summary.csv)
- [results/C_run_summary.csv](results__C_run_summary.csv)
- [results/D_controlled_geometry.csv](results__D_controlled_geometry.csv)
- [results/D_controlled_loss_slices.csv](results__D_controlled_loss_slices.csv)
- [results/vehicle_52/earlystop_seed_42069.csv](results__vehicle_52__earlystop_seed_42069.csv)
- [results/vehicle_52/earlystop_seed_42070.csv](results__vehicle_52__earlystop_seed_42070.csv)
- [results/vehicle_52/earlystop_seed_42071.csv](results__vehicle_52__earlystop_seed_42071.csv)
- [results/vehicle_52/loss_slice.csv](results__vehicle_52__loss_slice.csv)
- [results/vehicle_52/nearest_point_distances.csv](results__vehicle_52__nearest_point_distances.csv)
- [results/vehicle_52/trajectory_seed_42069.csv](results__vehicle_52__trajectory_seed_42069.csv)
- [results/vehicle_52/trajectory_seed_42070.csv](results__vehicle_52__trajectory_seed_42070.csv)
- [results/vehicle_52/trajectory_seed_42071.csv](results__vehicle_52__trajectory_seed_42071.csv)
- [results/vehicle_81/earlystop_seed_42069.csv](results__vehicle_81__earlystop_seed_42069.csv)
- [results/vehicle_81/earlystop_seed_42070.csv](results__vehicle_81__earlystop_seed_42070.csv)
- [results/vehicle_81/earlystop_seed_42071.csv](results__vehicle_81__earlystop_seed_42071.csv)
- [results/vehicle_81/loss_slice.csv](results__vehicle_81__loss_slice.csv)
- [results/vehicle_81/nearest_point_distances.csv](results__vehicle_81__nearest_point_distances.csv)
- [results/vehicle_81/trajectory_seed_42069.csv](results__vehicle_81__trajectory_seed_42069.csv)
- [results/vehicle_81/trajectory_seed_42070.csv](results__vehicle_81__trajectory_seed_42070.csv)
- [results/vehicle_81/trajectory_seed_42071.csv](results__vehicle_81__trajectory_seed_42071.csv)

### 预测

- [results/vehicle_52/best_prediction_seed_42069.npz](results__vehicle_52__best_prediction_seed_42069.npz)
- [results/vehicle_52/best_prediction_seed_42070.npz](results__vehicle_52__best_prediction_seed_42070.npz)
- [results/vehicle_52/best_prediction_seed_42071.npz](results__vehicle_52__best_prediction_seed_42071.npz)
- [results/vehicle_81/best_prediction_seed_42069.npz](results__vehicle_81__best_prediction_seed_42069.npz)
- [results/vehicle_81/best_prediction_seed_42070.npz](results__vehicle_81__best_prediction_seed_42070.npz)
- [results/vehicle_81/best_prediction_seed_42071.npz](results__vehicle_81__best_prediction_seed_42071.npz)

### 脚本

- [build_report.py](build_report.py)
- [controlled_overlap.py](controlled_overlap.py)
- [fetch_av2_scene.py](fetch_av2_scene.py)
- [OpenSceneFlow-72d2672a5dc74023a63849204c76c4d223734ff4/src/models/basic/nsfp_module.py](OpenSceneFlow-72d2672a5dc74023a63849204c76c4d223734ff4__src__models__basic__nsfp_module.py)
- [OpenSceneFlow-72d2672a5dc74023a63849204c76c4d223734ff4/src/models/fastnsf.py](OpenSceneFlow-72d2672a5dc74023a63849204c76c4d223734ff4__src__models__fastnsf.py)
- [refine_figures.py](refine_figures.py)
- [run_overlap_study.py](run_overlap_study.py)

### 日志

- [experiment.log](experiment.log)
- [fetch.log](fetch.log)

### 配置、来源与校验

- [checksums.json](checksums.json)
- [data_provenance.json](data_provenance.json)
- [environment.json](environment.json)
- [README.txt](README.txt)
- [results/A_geometry_summary.json](results__A_geometry_summary.json)
- [results/distance_map_sha256.json](results__distance_map_sha256.json)
- [results/provenance.json](results__provenance.json)
- [results/SUCCESS.txt](results__SUCCESS.txt)
- [results/vehicle_52/geometry_summary.json](results__vehicle_52__geometry_summary.json)
- [results/vehicle_81/geometry_summary.json](results__vehicle_81__geometry_summary.json)
- [validation.json](validation.json)
- [实验分析.txt](实验分析.txt)

