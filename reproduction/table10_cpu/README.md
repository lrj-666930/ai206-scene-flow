# Table 10 — CPU rescore

Historical experiment: 1f016509549f9a343ecd3efc6656ce25e3908755.
The split and per_run.csv matched experiments/fastnsf-graph-controls-20261213;
the 31 timestamp pairs matched docs/fastnsf/manifest.csv. No model fitting or timing.

## Reproduce

Extract the outer FastNSF_G3.zip from [the release](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/fastnsf-reproduce-20261213).
Keep FastNSF_reproduce.zip intact. Use Python 3.12 in G3. Obtain
[demo-data-v2.zip](https://huggingface.co/kin-zhang/OpenSceneFlow/resolve/e16957f1b6093c912c7f90844b8a023e419145ff/demo-data-v2.zip)
and extract demo/val/25e5c600-36fe-3245-9cc0-40ef91620c22.h5 as well.
The reduced files prepared by one_click omit category indices.
Use [OpenSceneFlow 72d2672](https://github.com/KTH-RPL/OpenSceneFlow/tree/72d2672a5dc74023a63849204c76c4d223734ff4)
with original LF source bytes. Replace REPO and OSF below with checkout paths.

~~~sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 h5py==3.16.0 av2==0.2.1 pandas==2.2.3 scipy==1.15.3 pyarrow==17.0.0 tabulate==0.10.0 rich==15.0.0 opencv-python==4.11.0.86
python one_click.py --current-env --zip demo-data-v2.zip
python runtime/FastNSF/check_cpu.py --restore graph_controls --check-only
python REPO/reproduction/table10_cpu/evaluate.py runtime/FastNSF demo/val/25e5c600-36fe-3245-9cc0-40ef91620c22.h5 OSF
~~~

The recorded run used --current-env with already prepared, hash-checked runtime/FastNSF/data
(omit --zip in that case). Run without -O. Outputs go beside the script.
Full H5 and evaluator SHA-256 checks are embedded in evaluate.py.

## Protocol

Each model has 124 runs. Both repeats had identical NPZ SHA-256 per pair and seed.
frames.csv retains one per combination, seeds.csv aggregates 31 pairs and summary.csv
pools both seeds (62 combinations). No missing frames or empty FD/FS/BS splits.
scored and eligible count observations, including repeats across seeds.

Source indices follow original non-ground LiDAR order within ±51.2 m XY and ±3 m Z.
Verify adjacent timestamps, input arrays and source-to-target ego pose. Add rigid flow
to the archived residual in the target coordinate system before calling the Table 4
OpenSceneFlow functions. Intersect prediction support with eval_mask, non-ground,
valid finite flow and XY radius ≤35 m. Per seed 914,075 of 1,033,405 eligible points
are covered (88.45%). No filling of missing predictions. Avoid direct comparison
with the broader Table 4 support.

original_dynamic_m uses all scored points with GT residual norm ≥0.05 m.
FD uses dynamic foreground only. Values agree to six decimals here.
FD, FS and BS average per-combination EPE equally in metres. Three-way is
their arithmetic mean. Dynamic BNEPE is dimensionless. OfficialMetrics pools
point-weighted errors and GT displacement in each class and speed bin before
division, averages populated dynamic bins within a class, then averages populated
classes. Do not average frame BNEPE. dynamic_bins counts populated dynamic bins
(out of 50 each) in BACKGROUND/CAR/OTHER_VEHICLES/PEDESTRIAN/WHEELED_VRU
order. Pooled counts are 0/50/16/2/0. Empty bins and classes are skipped.
