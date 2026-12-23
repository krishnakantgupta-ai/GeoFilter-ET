#!/usr/bin/env python
"""STEP 2 (slow internet) - download only a block of each raw tomogram from the CryoET Data Portal.

The Portal stores every tomogram as chunked OME-Zarr, so a sub-volume can be read without
downloading the whole file. Per run this script reads the ground-truth ribosome points, then
fetches only:
  * z: the slices that contain ribosomes (+- --margin), and
  * x-y: a --crop x --crop window placed where the ribosomes are densest (aligned to chunks),
at full resolution (--scale 0) or 2x/4x binned (--scale 1/2). It prints the bytes that must be
fetched before downloading anything.

Needs (login node, once):  pip install "zarr<3" fsspec aiohttp
Run from /scratch/$USER/geofilter:
  python GeoFilter-ET-v2/cdac/01b_portal_crop.py --datasets 10000 10001 --runs 10000-TS_027   # dry run
  python GeoFilter-ET-v2/cdac/01b_portal_crop.py --datasets 10000 10001 --runs ... --download

Output per run in data/<RUN>/: <RUN>_crop.mrc, <RUN>.tlt, <RUN>_ribosome_gt_crop.csv (x,y,z in crop
voxels). Appends to tomos.txt (RUN tomo tlt thickness) and truth.txt (RUN truth.csv 1.0 n).
The crop origin is recorded in <RUN>_crop.json.
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
from cryoet_data_portal import Client, Run

BUCKET_HTTPS = "https://cryoet-data-portal-public.s3.amazonaws.com/"


def g(o, k, d=None):
    try:
        v = getattr(o, k)
    except Exception:
        return d
    return d if v is None else v


def https(s3path):
    return BUCKET_HTTPS + s3path.split("://", 1)[1].split("/", 1)[1]


def raw_tomogram(run):
    toms = [t for t in (g(run, "tomograms") or []) if str(g(t, "processing", "")).lower() == "raw"]
    return max(toms, key=lambda t: float(g(t, "voxel_spacing", 0))) if toms else None


def gt_ribosomes(run):
    for a in g(run, "annotations") or []:
        if "ribosom" not in str(g(a, "object_name", "")).lower() or not g(a, "ground_truth_status", False):
            continue
        for s in g(a, "annotation_shapes") or []:
            for f in g(s, "annotation_files") or []:
                if str(g(f, "format", "")).lower() == "ndjson" and g(f, "s3_path"):
                    tvs = g(a, "tomogram_voxel_spacing") or g(f, "tomogram_voxel_spacing")
                    return a, f, (g(tvs, "voxel_spacing") if tvs is not None else None)
    return None, None, None


def tilt_angles(run):
    for ts in g(run, "tiltseries") or []:
        p = g(ts, "s3_angle_list")
        if p:
            return "s3", p
        mn, mx, st = g(ts, "tilt_min"), g(ts, "tilt_max"), g(ts, "tilt_step")
        if None not in (mn, mx, st) and float(st) > 0:
            n = int(round((float(mx) - float(mn)) / float(st))) + 1
            return "range", [round(float(mn) + i * float(st), 2) for i in range(n)]
    return None, None


def s3cp(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", src, dst], check=True)


def read_points(ndjson):
    pts = []
    with open(ndjson) as fh:
        for line in fh:
            if line.strip():
                loc = json.loads(line)["location"]
                pts.append([loc["x"], loc["y"], loc["z"]])
    return np.array(pts, float).reshape(-1, 3)


def best_origin(coord, n, crop, chunk):
    """Origin of a window of length crop along one axis, on the chunk grid when chunks <= crop."""
    if crop >= n:
        return [0]
    step = chunk if chunk <= crop else 32
    starts = list(range(0, n - crop + 1, step))
    if starts[-1] != n - crop:
        starts.append(n - crop)
    return starts


def chunks_touched(lo, hi, c):
    return (hi - 1) // c - lo // c + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="+", required=True)
    ap.add_argument("--runs", nargs="+", default=None, help="e.g. 10000-TS_027")
    ap.add_argument("--scale", type=int, default=0, help="0 = full resolution, 1 = 2x binned, 2 = 4x")
    ap.add_argument("--crop", type=int, default=512, help="x-y window in voxels of that scale; 0 = full")
    ap.add_argument("--margin", type=int, default=20, help="voxels added around the ribosome z-range")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()

    import fsspec
    import zarr

    c = Client()
    rows_t, rows_g, total = [], [], 0.0
    for dsid in a.datasets:
        for r in sorted(Run.find(c, [Run.dataset_id == dsid, Run.annotations.object_name.ilike("%ribosom%")]),
                        key=lambda r: r.name):
            name = f"{dsid}-{r.name}"
            if a.runs and name not in a.runs:
                continue
            t = raw_tomogram(r)
            ann, f, avs = gt_ribosomes(r)
            kind, ang = tilt_angles(r)
            zdir = g(t, "s3_omezarr_dir") if t is not None else None
            if t is None or f is None or kind is None or not zdir:
                print(f" SKIP {name}: raw={t is not None} GT={f is not None} angles={kind} zarr={bool(zdir)}")
                continue
            tvs = float(g(t, "voxel_spacing"))
            arr = zarr.open(fsspec.get_mapper(https(zdir).rstrip("/") + f"/{a.scale}"), mode="r")
            nz, ny, nx = arr.shape
            cz, cy, cx = arr.chunks
            vs = tvs * 2 ** a.scale
            d = os.path.join("data", name)
            gt_full = os.path.join(d, f"{name}_ribosome_gt.ndjson")
            s3cp(g(f, "s3_path"), gt_full)                       # small; needed to place the crop
            pts = read_points(gt_full) * ((float(avs) / tvs) if avs else 1.0) / 2 ** a.scale  # -> this scale
            zlo = max(0, int(math.floor(pts[:, 2].min())) - a.margin)
            zhi = min(nz, int(math.ceil(pts[:, 2].max())) + a.margin + 1)
            cyx = a.crop if a.crop else max(ny, nx)
            wy, wx = min(cyx, ny), min(cyx, nx)
            best = (-1, 0, 0)
            for y0 in best_origin(None, ny, wy, cy):
                iny = (pts[:, 1] >= y0) & (pts[:, 1] < y0 + wy)
                for x0 in best_origin(None, nx, wx, cx):
                    k = int((iny & (pts[:, 0] >= x0) & (pts[:, 0] < x0 + wx)).sum())
                    if k > best[0]:
                        best = (k, y0, x0)
            n_in, y0, x0 = best
            nchunks = chunks_touched(zlo, zhi, cz) * chunks_touched(y0, y0 + wy, cy) * chunks_touched(x0, x0 + wx, cx)
            mb = nchunks * cz * cy * cx * arr.dtype.itemsize / 1e6
            total += mb
            print(f" {name}: full {nx}x{ny}x{nz} @ {vs:.2f} A, chunks {cx}x{cy}x{cz} {arr.dtype} | "
                  f"crop x{x0}:{x0+wx} y{y0}:{y0+wy} z{zlo}:{zhi} -> {wx}x{wy}x{zhi-zlo}, "
                  f"{n_in}/{len(pts)} ribosomes, fetch <= {mb:.0f} MB", flush=True)
            if not a.download:
                continue
            tomo = os.path.join(d, f"{name}_crop.mrc")
            if not (os.path.exists(tomo) and os.path.getsize(tomo) > 0):
                # fetch each needed chunk as its own file with aws (retries, no time-out, resumable),
                # then read the crop from the local copy of the zarr store
                src = zdir.rstrip("/") + f"/{a.scale}"
                local = os.path.join(d, "zarr", str(a.scale))
                s3cp(src + "/.zarray", os.path.join(local, ".zarray"))
                sep = json.load(open(os.path.join(local, ".zarray"))).get("dimension_separator", ".")
                keys = [(iz, iy, ix)
                        for iz in range(zlo // cz, (zhi - 1) // cz + 1)
                        for iy in range(y0 // cy, (y0 + wy - 1) // cy + 1)
                        for ix in range(x0 // cx, (x0 + wx - 1) // cx + 1)]
                for i, k in enumerate(keys, 1):
                    key = sep.join(map(str, k))
                    dst = os.path.join(local, *key.split("/"))
                    try:
                        s3cp(src + "/" + key, dst)
                    except subprocess.CalledProcessError:
                        print(f"   chunk {key} not on server (empty chunk, filled with zeros)", flush=True)
                    print(f"   chunk {i}/{len(keys)} done", flush=True)
                arr_l = zarr.open(local, mode="r")
                vol = np.asarray(arr_l[zlo:zhi, y0:y0 + wy, x0:x0 + wx], dtype=np.float32)
                import mrcfile
                with mrcfile.new(tomo + ".part", overwrite=True) as m:
                    m.set_data(vol)
                    m.voxel_size = vs
                os.replace(tomo + ".part", tomo)
            tlt = os.path.join(d, f"{name}.tlt")
            if kind == "s3":
                s3cp(ang, tlt)
            else:
                with open(tlt, "w") as fh:
                    fh.write("\n".join(f"{x:.2f}" for x in ang) + "\n")
            inb = ((pts[:, 0] >= x0) & (pts[:, 0] < x0 + wx) & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + wy)
                   & (pts[:, 2] >= zlo) & (pts[:, 2] < zhi))
            sub = pts[inb] - np.array([x0, y0, zlo])
            truth = os.path.join(d, f"{name}_ribosome_gt_crop.csv")
            np.savetxt(truth, sub, delimiter=",", header="x,y,z", comments="", fmt="%.2f")
            with open(os.path.join(d, f"{name}_crop.json"), "w") as fh:
                json.dump({"x0": x0, "y0": y0, "z0": zlo, "shape_xyz": [wx, wy, zhi - zlo],
                           "scale": a.scale, "voxel_A": vs, "full_shape_xyz": [nx, ny, nz]}, fh)
            rows_t.append(f"{name} {tomo} {tlt} {zhi - zlo}")
            rows_g.append(f"{name} {truth} 1.0 {len(sub)}")
            print(f"   saved {tomo} ({len(sub)} ribosomes)", flush=True)
    print(f"\ntotal fetch <= {total:.0f} MB (uncompressed chunk size; compressed transfer is smaller)")
    if a.download and rows_t:
        with open("tomos.txt", "a") as fh:
            fh.write("\n".join(rows_t) + "\n")
        with open("truth.txt", "a") as fh:
            fh.write("\n".join(rows_g) + "\n")
        print("appended", len(rows_t), "lines to tomos.txt and truth.txt")


if __name__ == "__main__":
    sys.exit(main())
