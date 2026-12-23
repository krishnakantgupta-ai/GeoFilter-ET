"""Score particle picks against reference annotations (downstream test of a filter).

Picks: a STAR file from pytom-match-pick's candidate extraction (columns rlnCoordinateX/Y/Z and a
score column, default rlnLCCmax), or a CSV with x,y,z,score.
Truth: a CSV with x,y,z, or a CryoET Data Portal point-annotation .ndjson (one JSON object per
line with a "location": {"x","y","z"}).  Use --truth-scale to convert truth coordinates to the
picks' voxel size (truth_voxel_size / picks_voxel_size).

Matching is greedy by descending score within --radius voxels; each true particle is matched once.
Output: average precision, best F1 with its precision/recall and score threshold, and the full
precision-recall curve as CSV.

Usage:
  python eval_picks.py --picks tm_gaussian/particles.star --truth ribosomes.ndjson --radius 8 \
         --truth-scale 1.0 --out pr_gaussian.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def read_star(path, score_col="rlnLCCmax"):
    cols, rows, in_loop = [], [], False
    for line in open(path):
        s = line.strip()
        if s.startswith("loop_"):
            in_loop, cols, rows = True, [], []
            continue
        if in_loop and s.startswith("_"):
            cols.append(s.split()[0].lstrip("_"))
            continue
        if in_loop and s and not s.startswith("#") and not s.startswith("data_") and cols:
            rows.append(s.split())
    idx = {c: i for i, c in enumerate(cols)}
    xyz = np.array([[float(r[idx["rlnCoordinateX"]]), float(r[idx["rlnCoordinateY"]]), float(r[idx["rlnCoordinateZ"]])] for r in rows])
    sc = np.array([float(r[idx[score_col]]) for r in rows]) if score_col in idx else -np.arange(len(rows), dtype=float)
    return xyz, sc


def read_truth(path, scale=1.0):
    if path.endswith(".ndjson") or path.endswith(".json"):
        pts = []
        for line in open(path):
            if line.strip():
                loc = json.loads(line)["location"]
                pts.append([loc["x"], loc["y"], loc["z"]])
        return np.array(pts, float) * scale
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2), ndmin=2)
    return a * scale


def match(picks, scores, truth, radius):
    from scipy.spatial import cKDTree
    order = np.argsort(-scores)
    tree = cKDTree(truth)
    used = np.zeros(len(truth), bool)
    tp = np.zeros(len(order), bool)
    for k, i in enumerate(order):
        for j in tree.query_ball_point(picks[i], radius):
            if not used[j]:
                used[j] = True; tp[k] = True
                break
    ctp = np.cumsum(tp)
    prec = ctp / np.arange(1, len(tp) + 1)
    rec = ctp / max(len(truth), 1)
    # average precision (all-point interpolation)
    p_interp = np.maximum.accumulate(prec[::-1])[::-1]
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * p_interp))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    b = int(np.argmax(f1))
    return dict(ap=ap, best_f1=float(f1[b]), precision=float(prec[b]), recall=float(rec[b]),
                threshold=float(scores[order][b]), n_picks=int(len(picks)), n_true=int(len(truth))), \
        np.column_stack([scores[order], prec, rec])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--picks", required=True); p.add_argument("--truth", required=True)
    p.add_argument("--radius", type=float, default=8.0, help="match tolerance in voxels")
    p.add_argument("--truth-scale", type=float, default=1.0)
    p.add_argument("--score-col", default="rlnLCCmax")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.picks.endswith(".star"):
        xyz, sc = read_star(a.picks, a.score_col)
    else:
        d = np.loadtxt(a.picks, delimiter=",", skiprows=1, ndmin=2); xyz, sc = d[:, :3], d[:, 3]
    res, curve = match(xyz, sc, read_truth(a.truth, a.truth_scale), a.radius)
    print(json.dumps(res, indent=2))
    if a.out:
        np.savetxt(a.out, curve, delimiter=",", header="score,precision,recall", comments="")
    return res


if __name__ == "__main__":
    main()
