import json,sys
m=json.load(open(sys.argv[1],encoding="utf-8"))
print("# AV2 demo val 单场景，31 对帧\n")
print("统一口径使用 FastNSF H5 真值、类别与掩码，SeFlow 预测保持原样。\n")
print("| 方法 | 点加权 EPE ↓ (m) | Three-way EPE ↓ (m) | FD ↓ (m) | FS ↓ (m) | BS ↓ (m) | BNEPE ↓ |")
print("|---|---:|---:|---:|---:|---:|---:|")
for name,key in [("FastNSF","FastNSF"),("SeFlow 同真值复评","SeFlow_common_GT")]:
 x=m[key];v=x["three_way"]
 print(f'| {name} | {x["point_weighted_epe_m"]:.6f} | {v["Three-way"]:.6f} | {v["EPE_FD"]:.6f} | {v["EPE_FS"]:.6f} | {v["EPE_BS"]:.6f} | {x["bnepe"]["Mean"]["Dynamic"]:.6f} |')
print("\nSeFlow 原真值 Three-way 0.07215089602766143 m、BNEPE 0.31031579613612537 单独保留。WHEELED_VRU 动态项 N/A，BACKGROUND 只有静态桶。")
