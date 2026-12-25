# DynamicNSF · 复现报告表 32

使用 Python 3.12，无需安装第三方库。下载包请先完整解压。Windows 双击 `verify.cmd`，或在本目录执行 `python one_click.py`。在完整仓库中运行时，脚本从 `experiments/fastnsf-96x6` 读取归档。

脚本先运行原实验的 verify.py，核对 1,260 条运行记录、汇总值和决策中的预测哈希，再按 pairs.csv 匹配三个场景、30 个帧对与两个种子。表 32 只取 A 和 96x6 两组，各 60 条。其中 22 对有动态点，动态 EPE 只平均对应的 44 条记录。静态与整体 EPE、平均迭代次数和计时使用每组全部 60 条。P95 使用线性插值。

通过后显示 PASS，生成或覆盖本目录的 DynamicNSF_table32.csv。误差单位为米，耗时单位为秒。降幅按论文显示的四位小数计算。计时来自原 RTX 4090 D 实验。本包用于从逐次指标重建表格，不含点云或逐点预测，不执行 GPU 推理。

[在 GPU 上重新运行完整结构对照](https://github.com/lrj-666930/ai206-scene-flow/tree/main/experiments/fastnsf-96x6) 需要完整仓库及三个场景的 H5 文件。