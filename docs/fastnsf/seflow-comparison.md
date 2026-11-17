# SeFlow 对照核对

用户提供的队友命令表明其使用本地工作副本 `/raid5/qiaozm/OpenSceneFlow-main`、物理可见编号 5、`eval.py`、名为 `seflow_best.ckpt` 的文件、`data_mode=val`、`supervised_flag=False`、`wandb_mode=disabled` 和 AV2 demo 风格的数据路径。用户提供的 31 对与公开 demo val 清单完全吻合。队友本次运行的实际 31 对与点级输入尚无证据。

- 公开候选权重为 OpenSceneFlow README 链接的 [seflow_best.ckpt](https://huggingface.co/kin-zhang/OpenSceneFlow/resolve/e16957f1b6093c912c7f90844b8a023e419145ff/seflow_best.ckpt)。发布元数据给出 82,887,101 字节，`X-Linked-ETag` 为 `9040ff180e925a8b0215a08ec470b97c6197aa8ceddf0f65f56932506b5ea9aa`。需与队友的文件 SHA-256 核对。
- SeFlow 论文 §5.1 和附录 A.2 记录 AV2 Sensor 官方划分为 700 train / 150 val，并另有使用 LiDAR 额外训练数据的实验。[SeFlow 论文](https://arxiv.org/html/2407.01702)
- 本实验场景在 AV2 官方 S3 Sensor 数据的 val 路径有对象。以完全相同 ID 查询 train 与 test 路径均为空，证据见 `split-evidence/`。按官方 Sensor train 训练的权重，其训练集合不包含此场景。队友使用的实际文件与训练数据清单尚未核实，因此目前无法证实该 checkpoint 未见过本实验帧。
- 对照缺少队友 Git commit 和本地差异、Hydra 实际配置与 checkpoint 运行时覆盖、加载器实际帧数、`leaderboard_version`、完整实际帧对与所用索引、预处理 H5 或对应点级数组的哈希、掩码以及官方评价原始输出。若 H5 文件因封装不同导致 SHA 不同，可核对点顺序、时间戳、真值、有效标记、地面/评价掩码和位姿等数组。
- 缺少队友 GPU 型号、驱动与时间测量边界。即使通过精度对齐，跨硬件的耗时也须标注双方条件。团队私有仓库查询时只有初始化 main，无相关 PR 或议题。本轮无 SeFlow 分数纳入同表。
