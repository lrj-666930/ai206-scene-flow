"""Score archived SeFlow and FastNSF flows on identical AV2 instance points."""
import argparse
import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np

CASES = {81: ("315966113460081000", "315966113560278000", 753),
         52: ("315966107460266000", "315966107559799000", 630)}
SCENE = "25e5c600-36fe-3245-9cc0-40ef91620c22"
HASH = "69fc084725ac9235871e95f469e14ae96d793272b2d07f55fd9d983b57c6ce0d"
TRUTH = "5491a6c2d7f6890ec50962c60d3cae4bded1a0c8b7505329ab61b8a92e39c947"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score(archive, truth_path, fast, out):
    if digest(archive) != HASH or digest(truth_path) != TRUTH:
        raise ValueError("Input archive or H5 SHA-256 differs from the recorded source")
    rows = []
    with ZipFile(archive) as z, h5py.File(truth_path) as h5:
        manifest = "av2_seflow_demo_31_samples.csv"
        frames = list(csv.DictReader(StringIO(z.read(manifest).decode("utf-8-sig"))))
        for vehicle, (a, b, count) in CASES.items():
            pair = dict(scene_id=SCENE, timestamp0=a, timestamp1=b)
            i = frames.index(pair)
            member = f"predictions/{i:02d}.npz"
            fast_path = fast / "full" / "predictions" / SCENE / f"{a}_{b}.npz"
            raw = h5[a]
            with np.load(BytesIO(z.read(member))) as se, np.load(fast_path) as fs:
                idx = se["point_index"]
                release = raw["eval_mask"][:].ravel() & ~raw["ground_mask"][:].ravel()
                xyz, truth = raw["lidar"][:, :3], raw["flow"][:]
                np.testing.assert_array_equal(idx, np.flatnonzero(release))
                np.testing.assert_array_equal(xyz[idx], se["pc"])
                np.testing.assert_array_equal(xyz, fs["source_xyz"])
                for key, value in pair.items():
                    assert fs[key].item() == value
                rigid = fs["pose_flow"]
                np.testing.assert_allclose(rigid[idx], se["rigid"], rtol=1e-5, atol=1e-5)
                valid = release & raw["flow_is_valid"][:].ravel() & (np.linalg.norm(xyz[:, :2], axis=1) <= 35)
                valid &= np.isfinite(truth).all(1) & np.isfinite(rigid).all(1)
                np.testing.assert_array_equal(valid, fs["official_point_mask"])
                points = valid & (raw["flow_instance_id"][:].ravel() == vehicle)
                points &= np.linalg.norm(truth - rigid, axis=1) >= .05
                assert points.sum() == count and points[idx].sum() == count
                for method, pred, source, sha in (
                    ("FastNSF archive", fs["final_flow"][points], fast_path.name, digest(fast_path)),
                    ("SeFlow archive", se["pred"][points[idx]], member, hashlib.sha256(z.read(member)).hexdigest()),
                ):
                    assert np.isfinite(pred).all()
                    rows.append(dict(vehicle=vehicle, **pair, method=method, points=count,
                                     epe_m=np.linalg.norm(pred-truth[points],axis=1).mean(),
                                     pred_motion_m=np.linalg.norm(pred-rigid[points],axis=1).mean(),
                                     gt_motion_m=np.linalg.norm(truth[points]-rigid[points],axis=1).mean(),
                                     source=source, sha256=sha))
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("seflow_zip", "truth_h5", "fastnsf_archive", "output_csv"):
        parser.add_argument(arg, type=Path)
    score(*vars(parser.parse_args()).values())
