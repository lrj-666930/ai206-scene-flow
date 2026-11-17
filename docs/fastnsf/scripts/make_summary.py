"""Generate the readable FastNSF table from archived metric JSON."""
import json
from pathlib import Path
import sys


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def main():
    full, smoke = map(read, sys.argv[1:3])
    epe = full["three_way_epe_m"]
    timing = full["method_seconds"]
    print("# FastNSF · AV2 demo val 单场景")
    print()
    print("| 指标 | 完整 31 对 |")
    print("| --- | ---: |")
    for label, value in [
        ("成功 / 失败", f"{full['success']} / {full['failed']}"),
        ("有效评价点", f"{full['eval_points']:,}"),
        ("点加权 EPE ↓ (m)", f"{full['epe_point_weighted_m']:.6f}"),
        ("Three-way EPE ↓ (m)", f"{epe['Three-way']:.6f}"),
        ("前景动态 FD ↓ (m)", f"{epe['EPE_FD']:.6f}"),
        ("前景静态 FS ↓ (m)", f"{epe['EPE_FS']:.6f}"),
        ("背景静态 BS ↓ (m)", f"{epe['EPE_BS']:.6f}"),
        ("Mean Dynamic BNEPE ↓ (无单位)", f"{full['mean_dynamic_bnepe']:.6f}"),
        ("逐对方法耗时均值 (s/对)", f"{timing['mean']:.3f}"),
        ("逐对方法耗时合计 (s)", f"{timing['sum']:.3f}"),
        ("整轮墙钟时间 (s)", f"{full['execution_wall_seconds']:.3f}"),
        ("PyTorch CUDA 峰值分配 (MiB)", f"{full['peak_cuda_allocated_mib']:.3f}"),
        ("PyTorch CUDA 峰值保留 (MiB)", f"{full['peak_cuda_reserved_mib']:.0f}"),
    ]:
        print(f"| {label} | {value} |")
    print()
    print(f"首对单独试跑成功 {smoke['success']} 对，失败 {smoke['failed']} 对。"
          f"点加权 EPE 为 {smoke['epe_point_weighted_m']:.6f} m，"
          f"Mean Dynamic BNEPE 为 {smoke['mean_dynamic_bnepe']:.6f}。")


if __name__ == "__main__":
    main()
