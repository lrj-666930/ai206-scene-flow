# SeFlow 整合审计

本轮是 AV2 Sensor demo val 场景 25e5c600-36fe-3245-9cc0-40ef91620c22 的 31 对单场景基线。先看 [统一评价表](results/SUMMARY.md)、[参考图](figures-original/reference_sample_00.png) 与 [失败案例](figures-original/failure_1_zoom_sample_29.png)。

## A1 数据、版本与权重

双方精确字符串帧清单逐条一致。10 Hz LiDAR XYZ（米）、两帧、batch 1、自车位姿。实际模型为 DeFlow/SeFlow，voxel 0.2×0.2×6 m，GRU 2 次迭代，leaderboard_version=1。初始 Hydra 的 4 次被 checkpoint 模型配置覆盖。[配置](configs/effective_eval_config.yaml) · [权重参数](configs/checkpoint_hyperparameters.yaml)

原始源码包 147 个 Git blob 全部匹配 OpenSceneFlow commit 72d2672a5dc74023a63849204c76c4d223734ff4。队友“无法解析 commit”的旧说明已有补证。实际源码只改 eval.py 两处 map_location=cpu，并新增环境/捕获/运行脚本。加载器和评价器与原始包一致。[版本审计](results/version-audit.json) · [补丁](source-changes.patch)

权重来自 https://zenodo.org/records/13744999/files/seflow_best.ckpt ，队友捕获的 SHA-256 为 9040ff180e925a8b0215a08ec470b97c6197aa8ceddf0f65f56932506b5ea9aa，与此前公开发布摘要一致。本次材料无 checkpoint 本体，独立下载核验待补。权重配置写 Sensor train，论文说明 train/val 分开，demo 场景无交集。但权重实际训练帧清单缺失，不能认定帧级排除已通过。[来源](configs/provenance.json) · [重叠审计](configs/training_overlap_audit.json)

## A2、A3 完整运行与统一复评

原成功日志、补跑均为 31/31，31 份 NPZ 可读，point_index 与原始源点顺序逐点一致。pred 是前帧到相邻后帧的场景流，包含刚体分量，单位米。双方点坐标、刚体流、地面/有效标记和实际计分 mask 一致。

Windows CPU 用原评价器复算 SeFlow 原真值，Three-way 为 0.07215089602766143 m，BNEPE 为 0.31031579613612537，匹配捕获日志。最初运行 Three-way 0.07215089642128635 m，差约 4e-10 m，原记录保存在 Release。

计分点中 4,583 个真值流、4,328 个类别标签与 FastNSF H5 不同，预处理原因待核查。新增 SeFlow_common_GT 用原预测与 FastNSF 同一 H5 的真值、类别及有效标记重评，才纳入统一表。原分数分别保留。[差异](results/pair-alignment.json) · [统一表](results/SUMMARY.md)

范围是源点 XY 半径 ≤35 m、有效性、非 NaN 和去地面后的 eval_mask。点加权 EPE 对所有有效点平均，Three-way 为 FD/FS/BS 先逐帧平均再三项等权平均。BNEPE 在整个子集累计类别/运动幅度桶后归一化，缺失类别 N/A。

SeFlow 使用共享 RTX 2080 Ti、驱动 510.54，排除前 5 对预热后去地面+前向+拆包同步计时均值 49.733 ms/对，整轮含加载、指标与导出 20.271 s，峰值分配 717.704 MiB。FastNSF V100 包含逐对优化且无同样预热策略，0.873 s/对、整轮 55.920 s。硬件及边界不同，分别记录。[计时](configs/timing.json)

## A4 图与失败分析

九张原图保留。图注标明帧对、米制坐标和刚体扣除。前两栏共享流颜色与 1 m/pair 饱和度上限，误差色条按每张图选择，不能跨图按深浅比较。局部箭头可能超出取景边界。

案例 29 与 9 相隔 20 个评价索引，主要实例 ID 分别 1、2，属于不同目标和时刻，均在一个场景。ROI 动态 EPE 0.944647 m 和 0.422646 m 已从预测复算。前者低估位移，后者高估位移。静态约束、最近邻歧义或簇传播仍是待消融假设。[案例](results/failure_cases.json) · [实例核验](results/failure-audit.json)

原图基于 SeFlow 原真值，统一真值复评尚未重画图，原图作为原实验的分析证据。

## B1 材料获取与复算

[私有证据 Release](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/seflow-evidence-20261117) 已上传并校验 SHA-256，提供 31 份 NPZ（内嵌对应真值、点坐标和 mask）、源码、原始日志和图。ZIP SHA-256 为 69fc084725ac9235871e95f469e14ae96d793272b2d07f55fd9d983b57c6ce0d。队友已有仓库权限，外部助教仍需负责人授权私有仓库访问。

本地归档 D:\3D\seflow-results\archive-20261117 的 80 个文件与来源全部验 SHA-256。独立 CPU 环境 D:\3D\seflow-results\audit-env，锁定依赖见 configs/audit-environment.txt。AutoDL 连接拒绝，本轮上传 0 文件，CPU 已完成复算。

Windows PowerShell 中执行。SOURCE 为把包内 source/actual_source_snapshot.tar.gz 安全解压后的根目录。

~~~powershell
$PY='D:\3D\seflow-results\audit-env\Scripts\python.exe'
$DOC='D:\3D\project\docs\seflow'
$PACKAGE='D:\3D\seflow-results\archive-20261117'
$SOURCE='D:\3D\seflow-results\audit-20261117\actual'
& $PY "$DOC\scripts\evaluate_saved.py" $PACKAGE $SOURCE "$env:TEMP\ai206-seflow"
& $PY "$DOC\scripts\compare_predictions.py" $PACKAGE 'D:\3D\fastnsf-results-full-20261117' $SOURCE "$env:TEMP\ai206-pair-check"
& $PY "$DOC\scripts\make_table.py" "$DOC\results\comparison.json"
~~~

新电脑可用 Python 3.12 venv 安装 torch==2.5.1+cpu、numpy==1.26.4、av2==0.2.1、pyarrow==17.0.0、pandas==2.2.3、scipy==1.15.3、h5py、tabulate，完整版本见环境锁定。复算已报告数值无需权重或重训。完整 FastNSF 预测仍需负责人额外提供，SeFlow 单方法复算所需数据均在 Release 中。

原逐帧表由 audit_capture.py 实际指标入口捕获生成。原九张图由 audit_figures.py 与 add_success_examples.py 生成。在临时实际源码根目录放这两个脚本，把证据包复制为其 evidence_seflow/ 后运行 python audit_figures.py、python add_success_examples.py。原脚本兼做来源检查与打包，需要原压缩包、元数据和队友环境。干净机一键重建所有旧图仍待完善。

未来如迁移 AutoDL，独立 runs/seflow/ 下只需 predictions/、manifest、provenance、配置和复算脚本。FastNSF H5 仅用于明确标注的统一真值复评，模型重新推理才需权重和 SeFlow 环境。

## B2、R3 来源、分工与缺口

复用 OpenSceneFlow 模型、加载器和官方 AV2 评价移植，BSD-3-Clause 许可证见 LICENSE.OpenSceneFlow。队友完成 SeFlow 环境修复、运行、捕获、图和分析；负责人完成 FastNSF 基线。本轮新增归档、版本比对、CPU 复算、统一真值复评和材料整合。

待补权重实际训练帧清单、独立权重摘要、预处理差异原因、统一真值重画图、相同测试范围的论文/仓库数字对照、正式留出评价。当前按单场景基线记录，Part E 仍需明确问题、控制变量和解释深度。

额外范围限制：预测 NPZ 保存评价入口的源点与自带真值，没有保存模型实际读取的目标点云。目标帧身份来自捕获清单与当时的加载器配置，无法仅凭 NPZ 独立逐点核对目标点云。统一真值表为现有预测的复评，不替代统一输入后重新推理的实验。


[双车互补基线对照](results/vehicle-comparison/README.md) · 对同一批计分点复算归档预测，SeFlow 在车辆 81 和 52 上的 EPE 分别为 0.244 m 和 0.125 m。结论限于这两个 FastNSF 失败案例，两组结果均来自归档。
