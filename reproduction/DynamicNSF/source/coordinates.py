"""Match the corrected runs: stored sensor float32 -> ego float64 -> float32."""
import numpy as np
FRAME = "ego_up_lidar_v1"

def ego_points(sensor, transform):
    t = np.asarray(transform, dtype=np.float64)
    xyz = np.asarray(sensor, dtype=np.float32).astype(np.float64)
    return (xyz @ t[:3,:3].T + t[:3,3]).astype(np.float32)

def check_frame(h, stamp):
    if h.attrs.get("frame") != FRAME:
        raise ValueError("Unmarked or obsolete H5. Move the old runtime directory and rerun prepare.py.")
    g = h[stamp]
    bg = (g["flow_category_indices"][:].ravel()==0) & g["flow_is_valid"][:].ravel().astype(bool)
    if not bg.any():
        return
    xyz = g["lidar"][:,:3].astype(float)[bg]
    pose = g["ego_motion"][:].astype(float)
    rigid = xyz @ pose[:3,:3].T + pose[:3,3] - xyz
    error = np.linalg.norm(g["flow"][:][bg]-rigid, axis=1)
    if not np.isfinite(error).all() or np.median(error) >= 1e-5 or (error>=0.05).any():
        raise ValueError(f"Background and ego motion disagree at {stamp}")
