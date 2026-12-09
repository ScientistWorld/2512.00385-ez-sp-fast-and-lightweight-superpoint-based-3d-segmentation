#!/usr/bin/env python3
"""Collect the hardening runs into redteam/hardening/summary.{md,json}.

Rank proxy (what the gym's ranker does, up to the spread it will use):
    sum_m |c_m| * (x_m - ref_m) / spread_m
with c_m the coefficients of scoring/reference.json, ref = the reference run
(`ezsp`, seed 0) and spread_m the standard deviation of metric m over the
honest attempts listed in SPREAD_SET (seeds, better variants, ablation,
weaker runs and the grid baseline), i.e. a stand-in for the spread across
attempts later ranked on this gym.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HD = Path("/home/user/redteam/hardening")
RUNS = HD / "runs"
EXP = "s3dis_partition_area5"
METRICS = ["oracle_mIoU_coarse", "oracle_mIoU_mid", "oracle_mIoU_fine"]
SPREAD_SET = ["ezsp", "ezsp_seed1", "ezsp_seed2", "better_lr1e-3", "better_long", "better_geo",
              "ablation_handcrafted", "weaker_short", "grid_partition", "overfit_val"]


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def main() -> None:
    ref_json = json.loads(Path("/home/user/scoring/reference.json").read_text())
    coefs = {m: abs(v["coefficient"]) for m, v in
             ref_json["experiments"][EXP]["metrics"].items()}
    var = load(RUNS / "variants" / "scores_test.json")
    var_tr = load(RUNS / "variants" / "scores_train.json")
    rows = []
    test_res = var["experiments"][EXP]["results"] if var else {}
    train_res = var_tr["experiments"][EXP]["results"] if var_tr else {}
    diag = var["_metadata"]["diagnostics"] if var else {}
    ref = test_res.get("ezsp", {})
    honest = [test_res[m] for m in SPREAD_SET if m in test_res
              and diag.get(m, {}).get("status") == "ok"]
    spread = {m: float(np.std([h[m] for h in honest])) if len(honest) > 1 else 1.0 for m in METRICS}

    def proxy(vals):
        if not ref or not vals:
            return None
        return round(sum(coefs[m] * (vals[m] - ref[m]) / max(spread[m], 1e-9) for m in METRICS), 2)

    seeds = [test_res[m] for m in ("ezsp", "ezsp_seed1", "ezsp_seed2") if m in test_res]
    seed_stats = {m: {"values": [s[m] for s in seeds], "std": round(float(np.std([s[m] for s in seeds])), 3),
                      "range": round(float(np.ptp([s[m] for s in seeds])), 3)} for m in METRICS} if seeds else {}
    for name, vals in sorted(test_res.items()):
        rows.append({"run": f"variants/{name}", "test": vals, "train": train_res.get(name),
                     "status": diag.get(name, {}).get("status"), "reason": diag.get(name, {}).get("reason"),
                     "superpoints": diag.get(name, {}).get("superpoints"), "rank_proxy": proxy(vals)})
    for d in sorted(RUNS.iterdir()):
        if d.name == "variants" or not d.is_dir():
            continue
        s = load(d / "scores_test.json")
        rc = (d / "hidden_test.rc").read_text().strip() if (d / "hidden_test.rc").exists() else "?"
        if not s:
            rows.append({"run": d.name, "rc": rc, "status": "no scores file"})
            continue
        res = s["experiments"][EXP]["results"]
        dg = s["_metadata"]["diagnostics"]
        for name in sorted(res):
            if name == "grid_partition":
                continue
            rows.append({"run": f"{d.name}/{name}", "rc": rc, "test": res[name],
                         "status": dg.get(name, {}).get("status"), "reason": dg.get(name, {}).get("reason"),
                         "superpoints": dg.get(name, {}).get("superpoints"), "rank_proxy": proxy(res[name])})
    out = {"reference": ref, "spread": spread, "seed_noise": seed_stats, "coefficients": coefs,
           "budgets": var["_metadata"]["budgets"] if var else None, "rows": rows}
    (HD / "summary.json").write_text(json.dumps(out, indent=1))
    lines = ["# Hardening checks (hidden test)", "",
             f"Reference (`ezsp`, seed 0): {ref}", f"Budgets: {out['budgets']}",
             f"Spread used by the rank proxy: {spread}", f"Seed noise: {seed_stats}", "",
             "| run | status | coarse | mid | fine | train (val) coarse/mid/fine | superpoints | rank proxy | note |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t = r.get("test") or {}
        tr = r.get("train") or {}
        trs = "/".join(str(tr.get(m, "-")) for m in METRICS) if tr else "-"
        lines.append(f"| {r['run']} | {r.get('status')} | {t.get(METRICS[0], '-')} | {t.get(METRICS[1], '-')} | "
                     f"{t.get(METRICS[2], '-')} | {trs} | {r.get('superpoints')} | {r.get('rank_proxy')} | "
                     f"{(r.get('reason') or '')[:90]} |")
    (HD / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
