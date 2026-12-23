#!/usr/bin/env python
"""STEP 2 - download raw WBP tomograms, tilt angles and ground-truth ribosome points
from the CryoET Data Portal, and write tomos.txt / truth.txt for the later steps.

Run on the LOGIN node (compute nodes have no internet), from /scratch/$USER/geofilter:
  python GeoFilter-ET-v2/cdac/01_portal_download.py --datasets 10000 10001            # dry run: list only
  python GeoFilter-ET-v2/cdac/01_portal_download.py --datasets 10000 10001 --download # fetch

Per run it takes: the tomogram whose processing is "raw" (plain WBP; denoised or filtered
tomograms are skipped, because comparing filters on already-filtered data is meaningless),
the tilt angles, and the ribosome annotation marked ground truth (.ndjson points).
Files go to data/<RUN>/.  tomos.txt gets:  RUN tomo.mrc angles.tlt thickness zmin zmax
where zmin/zmax is the z-range of the ground-truth ribosomes +- a margin (used to limit the
template-matching search; the same range for every filtered version) and thickness = zmax-zmin.
truth.txt gets:  RUN truth.ndjson truth_scale n_annotated
"""
import argparse
import json
import os
import subprocess
import sys

from cryoet_data_portal import Client, Run


def g(o, k, d=None):
    try:
        v = getattr(o, k)
    except Exception:
        return d
    return d if v is None else v


def raw_tomogram(run):
    toms = [t for t in (g(run, "tomograms") or []) if str(g(t, "processing", "")).lower() == "raw"]
    # several raw tomograms: take the coarsest voxel (smallest file)
    return max(toms, key=lambda t: float(g(t, "voxel_spacing", 0))) if toms else None


def gt_ribosomes(run):
    for a in g(run, "annotations") or []:
        if "ribosom" not in str(g(a, "object_name", "")).lower() or not g(a, "ground_truth_status", False):
            continue
        for s in g(a, "annotation_shapes") or []:
            for f in g(s, "annotation_files") or []:
                if str(g(f, "format", "")).lower() == "ndjson" and g(f, "s3_path"):
                    vs = None
                    tvs = g(a, "tomogram_voxel_spacing") or g(f, "tomogram_voxel_spacing")
                    if tvs is not None:
                        vs = g(tvs, "voxel_spacing")
                    return a, f, vs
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
        print("   exists:", dst)
        return
    subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", src, dst], check=True)


def z_range(ndjson, size_z, margin):
    zs = []
    with open(ndjson) as fh:
        for line in fh:
            line = line.strip()
            if line:
                zs.append(float(json.loads(line)["location"]["z"]))
    if not zs:
        return 0, size_z - 1, 0
    zmin = max(0, int(min(zs)) - margin)
    zmax = min(size_z - 1, int(max(zs)) + margin)
    return zmin, zmax, len(zs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="+", required=True)
    ap.add_argument("--max-runs", type=int, default=0, help="per dataset; 0 = all")
    ap.add_argument("--download", action="store_true", help="without it: list only (dry run)")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="only these runs, named as printed (e.g. 10000-TS_027)")
    ap.add_argument("--margin", type=int, default=30, help="voxels added around the ribosome z-range")
    a = ap.parse_args()

    c = Client()
    rows_t, rows_g, total_gb = [], [], 0.0
    for dsid in a.datasets:
        runs = Run.find(c, [Run.dataset_id == dsid, Run.annotations.object_name.ilike("%ribosom%")])
        runs = sorted(runs, key=lambda r: r.name)
        if a.max_runs:
            runs = runs[:a.max_runs]
        print(f"\n##### dataset {dsid}: {len(runs)} runs")
        for r in runs:
            t = raw_tomogram(r)
            ann, f, avs = gt_ribosomes(r)
            kind, ang = tilt_angles(r)
            if t is None or f is None or kind is None:
                print(f" SKIP {r.name}: raw tomogram={t is not None} GT ribosomes={f is not None} angles={kind}")
                continue
            name = f"{dsid}-{r.name}"                     # dataset prefix keeps names unique
            if a.runs and name not in a.runs:
                continue
            vs = float(g(t, "voxel_spacing"))
            sx, sy, sz = int(g(t, "size_x", 0)), int(g(t, "size_y", 0)), int(g(t, "size_z", 0))
            gb = sx * sy * sz * 4 / 1e9
            total_gb += gb
            scale = 1.0 if not avs else float(avs) / vs   # truth voxels -> tomogram voxels
            print(f" {name}: vs={vs} size={sx}x{sy}x{sz} (<= {gb:.1f} GB)  GT n={g(ann,'object_count','?')}"
                  f"  annot_vs={avs} scale={scale:.3f}  angles={kind}")
            if not a.download:
                continue
            d = os.path.join("data", name)
            tomo = os.path.join(d, f"{name}_tomo.mrc")
            tlt = os.path.join(d, f"{name}.tlt")
            truth = os.path.join(d, f"{name}_ribosome_gt.ndjson")
            s3cp(g(t, "s3_mrc_file"), tomo)
            s3cp(g(f, "s3_path"), truth)
            if kind == "s3":
                s3cp(ang, tlt)
            else:
                with open(tlt, "w") as fh:
                    fh.write("\n".join(f"{x:.2f}" for x in ang) + "\n")
            zmin, zmax, n = z_range(truth, sz, a.margin)
            # z-range is in tomogram voxels after scaling
            zmin, zmax = int(zmin * scale), min(sz - 1, int(zmax * scale))
            rows_t.append(f"{name} {tomo} {tlt} {zmax - zmin} {zmin} {zmax}")
            rows_g.append(f"{name} {truth} {scale:.4f} {n}")
            print(f"   -> {n} ribosomes, z {zmin}-{zmax}")
    print(f"\ntotal download <= {total_gb:.0f} GB")
    if a.download and rows_t:
        with open("tomos.txt", "a") as fh:
            fh.write("\n".join(rows_t) + "\n")
        with open("truth.txt", "a") as fh:
            fh.write("\n".join(rows_g) + "\n")
        print("appended", len(rows_t), "lines to tomos.txt and truth.txt")


if __name__ == "__main__":
    sys.exit(main())
