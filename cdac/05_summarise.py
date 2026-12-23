"""STEP 7 - collect template-matching scores into one table (run on the login node or any node).

  python GeoFilter-ET-v2/cdac/05_summarise.py --dev Position056 Position057 --out scores_summary.csv

Development runs (--dev) choose each method's best parameter set (highest mean average precision);
those parameters are then scored on the remaining (test) runs. Reported per method: mean AP and
best F1 on the test runs, and the paired AP difference to the equally tuned Gaussian.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--scores", default="scores")
p.add_argument("--dev", nargs="+", required=True)
p.add_argument("--out", default="scores_summary.csv")
a = p.parse_args()

rows = []
for f in glob.glob(os.path.join(a.scores, "*.json")):
    b = os.path.basename(f)[:-5]
    name, rest = b.split("__", 1)
    m = re.match(r"(raw|gauss|deconv-radial|deconv-geometry|deconv-wrongaxis)(.*)", rest)
    r = json.load(open(f))
    rows.append(dict(run=name, method=m.group(1), params=m.group(2).strip("-") or "-", ap=r["ap"], f1=r["best_f1"]))
df = pd.DataFrame(rows)
df["split"] = np.where(df.run.isin(a.dev), "dev", "test")
best = df[df.split == "dev"].groupby(["method", "params"]).ap.mean().reset_index()
best = best.loc[best.groupby("method").ap.idxmax()][["method", "params"]]
test = df[df.split == "test"].merge(best, on=["method", "params"])
g = test[test.method == "gauss"].set_index("run").ap
test["ap_minus_gauss"] = test.ap - test.run.map(g)
summ = test.groupby(["method", "params"]).agg(n_runs=("run", "size"), ap=("ap", "mean"), f1=("f1", "mean"),
                                              ap_minus_gauss=("ap_minus_gauss", "mean"),
                                              ap_minus_gauss_sd=("ap_minus_gauss", "std")).reset_index()
print(summ.to_string(index=False))
summ.to_csv(a.out, index=False)
df.to_csv(a.out.replace(".csv", "_all.csv"), index=False)
