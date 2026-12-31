# DynamicNSF 代码归属

下表路径相对 [最终复现源码](source/)。归属按实现划分。算法论文、基线实现、第三方库的贡献分别说明，项目内的封装沿用原作者许可与署名。

|来源|文件及函数或类|使用与修改范围|
|---|---|---|
|[FastNSF](https://github.com/Lilac-Lee/FastNSF) 经 [OpenSceneFlow 72d2672](https://github.com/KTH-RPL/OpenSceneFlow/tree/72d2672) 适配|[fastnsf.py](source/gpu/upstream/fastnsf.py) 的 DT、[nsfp_module.py](source/gpu/upstream/nsfp_module.py) 的 Neural_Prior、EarlyStopping|沿用距离场、主网络和早停实现。项目通过语法树加载这三个类，网络宽度和层数由实验入口指定。|
|DeFlow / OpenSceneFlow 的 AV2 预处理|[extract_av2.py](source/dataprocess/extract_av2.py) 的 read_pose_pc_ground、compute_sceneflow 及 [misc_data.py](source/dataprocess/misc_data.py)|复用点云读取、姿态和场景流构造逻辑。团队在外层处理坐标转换、选帧和缓存检查。|
|OpenSceneFlow 评价代码，参考 AV2 与 BucketedSceneFlowEval|[av2_eval.py](source/src/utils/av2_eval.py)、[eval_metric.py](source/src/utils/eval_metric.py) 的 OfficialMetrics、evaluate_leaderboard、evaluate_leaderboard_v2|沿用标准计分实现。团队在 score.py 中对齐点索引、检查掩码并按种子和场景汇总。|
|团队改写基线执行流程|[baseline_adaptive.py](source/gpu/baseline_adaptive.py) 的 load_pair、prepare_dt、Observer，[engine.py](source/gpu/engine.py) 的 run|在原有逐帧优化基础上加入配对输入、距离场缓存、状态观测和预算控制。|
|团队实现控制器训练和调度|[trajectory.py](source/gpu/trajectory.py) 的 run、train，[train_mlp.py](source/train_mlp.py) 的 reconstruct，[core.py](source/gpu/core.py) 的 M1State，[run_gpu.py](source/gpu/run_gpu.py) 的 TimedPolicy、execute|构造收益标签，训练并调用控制器。回归器和标准化使用 scikit-learn。真值只用于离线监督和评估。|
|团队实现局部损失、选步与加速|[accelerated.py](source/gpu/accelerated.py) 的 LocalLoss、GraphStep、accelerated，[run_gpu_pair.py](source/run_gpu_pair.py) 的 freeze、reset、call|加入 L6、ALL2 和重新激活，配置 96×6、精度与配对运行。CUDA Graph、BF16 和 Adam 由 PyTorch 提供，距离变换使用 FastGeodis。|
|团队实现数据与复现入口|[coordinates.py](source/coordinates.py) 的 ego_points、check_frame，[prepare.py](source/prepare.py) 的 build_h5，[score.py](source/score.py) 的 summary，[reproduce.py](source/reproduce.py) 的 verify、[quick_dynamic.py](quick_dynamic.py) 的 check|统一车身坐标，生成帧对数据，核对归档，组织重跑并汇总结果。|

[上游许可](source/LICENSE) · [固定控制器](source/source/E_mlp.pkl) · [文件校验清单](source/SHA256SUMS)。论文表 15 列举团队成员分工。此处说明代码来源，不按提交账号推断个人贡献。
