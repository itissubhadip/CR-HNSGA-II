"""Build and cache all problem instances used in the paper."""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/work")
import crh  # noqa: E402

OUT = "/home/claude/work/problems"
os.makedirs(OUT, exist_ok=True)


def build_uji():
    root = "/home/claude/data/uji"
    tr = pd.read_csv(os.path.join(root, "trainingData.csv"))
    te = pd.read_csv(os.path.join(root, "validationData.csv"))
    wap = [c for c in tr.columns if c.startswith("WAP")]
    assert len(wap) == 520 and list(te.columns[:520]) == wap
    grp = (tr.LONGITUDE.round(3).astype(str) + "_" + tr.LATITUDE.round(3).astype(str)
           + "_" + tr.FLOOR.astype(str) + "_" + tr.BUILDINGID.astype(str))
    prob = crh.make_problem(
        "UJIIndoorLoc",
        tr[wap].to_numpy(dtype=np.float64), tr[["LONGITUDE", "LATITUDE"]].to_numpy(),
        tr.FLOOR.to_numpy(), tr.BUILDINGID.to_numpy(), grp.to_numpy(),
        te[wap].to_numpy(dtype=np.float64), te[["LONGITUDE", "LATITUDE"]].to_numpy(),
        te.FLOOR.to_numpy(), te.BUILDINGID.to_numpy(), H=4.0)
    return prob


def build_sod(name, train_file, test_file, H=3.5):
    root = "/home/claude/data/sod"
    tr = pd.read_csv(os.path.join(root, train_file))
    te = pd.read_csv(os.path.join(root, test_file))
    meta = ["ECoord", "NCoord", "FloorID", "BuildingID", "SceneID", "UserID", "PhoneID", "SampleTimes"]
    macs = [c for c in tr.columns if c not in meta]
    assert macs == [c for c in te.columns if c not in meta], "MAC columns must align"
    grp = (tr.ECoord.round(3).astype(str) + "_" + tr.NCoord.round(3).astype(str)
           + "_" + tr.FloorID.astype(str))
    prob = crh.make_problem(
        name,
        tr[macs].to_numpy(dtype=np.float64), tr[["ECoord", "NCoord"]].to_numpy(),
        tr.FloorID.to_numpy(), tr.BuildingID.to_numpy(), grp.to_numpy(),
        te[macs].to_numpy(dtype=np.float64), te[["ECoord", "NCoord"]].to_numpy(),
        te.FloorID.to_numpy(), te.BuildingID.to_numpy(), H=H,
        n_ref_fit=3000, n_val_fit=600)
    return prob


def save(prob):
    path = os.path.join(OUT, prob["name"] + ".pkl")
    with open(path, "wb") as f:
        pickle.dump(prob, f, protocol=pickle.HIGHEST_PROTOCOL)
    p = prob
    print(f"{p['name']:24s} M={p['M']:4d}  train_ref={len(p['train']['X']):6d}  "
          f"val={len(p['val']['X']):5d}  test={len(p['test']['X']):5d}  "
          f"fit_ref={len(p['fit_ref']['X'])}  fit_val={len(p['fit_val']['X'])}  "
          f"floors={p['NF']} bldgs={p['NB']}  active_train={int(np.sum(p['V'].sum(0) > 0))}  "
          f"mi_max={p['mi'].max():.3f}", flush=True)


if __name__ == "__main__":
    t = time.time()
    save(build_sod("SOD-CETC331", "CETC331/Training_CETC331.csv", "CETC331/Testing_CETC331.csv"))
    save(build_sod("SOD-HCXY", "HCXY/Training_HCXY_AP_30.csv", "HCXY/Testing_HCXY_AP.csv"))
    save(build_sod("SOD-SYL", "SYL/Training_SYL_AP_30.csv", "SYL/Testing_SYL_AP.csv"))
    print(f"SOD done in {time.time() - t:.1f}s", flush=True)
    t = time.time()
    save(build_uji())
    print(f"UJI done in {time.time() - t:.1f}s", flush=True)
