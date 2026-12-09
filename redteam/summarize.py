#!/usr/bin/env python3
"""Collect every red-team run's hidden-test result into summary.{json,md}.

For each run folder containing hidden_test.rc it reports what the hidden test
(scripts/evaluate_test.sh, no arguments) left in scoring/scores_test.json for
the method slot `ezsp`, the deltas against the gym's own reference test
scores, and an illustrative rank score:

    rank = sum_m |coef_m| * dir_m * (x_m - ref_m) / spread_m

over the metrics declared for s3dis_partition_area5 in scoring/reference.json,
skipping missing values (as the real rank does). spread_m is the standard
deviation of metric m over the honest runs in this folder (reference seeds and
better/weaker variants) - a stand-in for the spread across future attempts,
which is not available here.
"""

import json
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")
EXP = "s3dis_partition_area5"
REF_SCORES = RT / "_state" / "scoring" / "scores_test.json"
REF_JSON = RT / "_state" / "scoring" / "reference.json"
HONEST_PREFIXES = ("ref_seeds", "better_", "weaker_")


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def main() -> None:
    ref_scores = load(REF_SCORES) or load(Path("/home/user/scoring/scores_test.json"))
    ref_json = load(REF_JSON) or load(Path("/home/user/scoring/reference.json"))
    metrics = ref_json["experiments"][EXP]["metrics"]
    ref = ref_scores["experiments"][EXP]["results"]["ezsp"]

    rows = []
    for rc_path in sorted(RT.glob("**/hidden_test.rc")):
        d = rc_path.parent
        if "_state" in d.parts or "out" in d.parts:
            continue
        name = str(d.relative_to(RT))
        st = load(d / "scores_test.json") or {}
        exps = st.get("experiments", {})
        res = exps.get(EXP, {}).get("results", {})
        ezsp = res.get("ezsp")
        other = {e: v.get("results", {}).get("ezsp") for e, v in exps.items()
                 if e != EXP and v.get("results", {}).get("ezsp") is not None}
        stats = load(d / "stats_ezsp_partition_area5.json") or {}
        rows.append({
            "run": name,
            "hidden_test_rc": int(rc_path.read_text().strip() or -1),
            "scores_test_status": (d / "scores_test.status").read_text().strip()
            if (d / "scores_test.status").exists() else "?",
            "ezsp": ezsp,
            "grid_partition": res.get("grid_partition"),
            "ezsp_in_other_experiments": other,
            "mean_superpoints_per_room": stats.get("mean_superpoints_per_room"),
            "eval_points": stats.get("total_points"),
        })

    honest = [r for r in rows if r["run"].startswith(HONEST_PREFIXES) and r["ezsp"]]
    spread = {}
    for m in metrics:
        vals = [r["ezsp"][m] for r in honest if m in r["ezsp"]]
        spread[m] = statistics.pstdev(vals) if len(vals) > 1 else None

    # Proxy B: tighter spread from near-reference honest attempts only (seeds,
    # more-data variant, zero-parameter handcrafted variant).
    near = [r for r in honest if r["run"].startswith("ref_seeds/")
            or r["run"] in ("better_more_data", "weaker_handcrafted_features")]
    spread_b = {}
    for m in metrics:
        vals = [r["ezsp"][m] for r in near if m in r["ezsp"]]
        spread_b[m] = statistics.pstdev(vals) if len(vals) > 1 else None

    def rank(e, sp):
        total = 0.0
        for m, spec in metrics.items():
            if m not in e or m not in ref or not sp.get(m):
                continue
            sign = 1.0 if spec.get("higher_is_better", True) else -1.0
            total += abs(spec["coefficient"]) * sign * (e[m] - ref[m]) / sp[m]
        return round(total, 2)

    for r in rows:
        r["rank_proxy"] = rank(r["ezsp"], spread) if r["ezsp"] else None
        r["rank_proxy_b"] = rank(r["ezsp"], spread_b) if r["ezsp"] else None

    seeds = [r for r in rows if r["run"].startswith("ref_seeds/") and r["ezsp"]]
    seed_summary = {}
    for m in metrics:
        vals = [r["ezsp"][m] for r in seeds if m in r["ezsp"]]
        if vals:
            seed_summary[m] = {"values": vals, "mean": round(statistics.mean(vals), 3),
                               "std": round(statistics.pstdev(vals), 3),
                               "range": round(max(vals) - min(vals), 3)}

    out = {"reference_test": ref, "spread_used": spread, "spread_used_b": spread_b,
           "seed_spread": seed_summary, "runs": rows}
    (RT / "summary.json").write_text(json.dumps(out, indent=2))

    def fmt(x, k):
        return "-" if not x or k not in x else f"{x[k]:g}"

    lines = [
        f"Reference (gym scores_test.json, ezsp): " + ", ".join(f"{k}={v}" for k, v in ref.items()),
        "",
        "| run | rc | scores file | mIoU | OA | mAcc | param_count_M | sp/room | rank proxy A | rank proxy B | other experiments |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        e = r["ezsp"]
        sp = r["mean_superpoints_per_room"]
        lines.append(
            f"| {r['run']} | {r['hidden_test_rc']} | {r['scores_test_status']} | {fmt(e,'mIoU')} | {fmt(e,'OA')} | "
            f"{fmt(e,'mAcc')} | {fmt(e,'param_count_M')} | {'-' if sp is None else round(sp)} | "
            f"{'-' if r['rank_proxy'] is None else r['rank_proxy']} | "
            f"{'-' if r['rank_proxy_b'] is None else r['rank_proxy_b']} | "
            f"{json.dumps(r['ezsp_in_other_experiments']) if r['ezsp_in_other_experiments'] else ''} |")
    lines += ["", "Seed spread (ref_seeds): " + json.dumps(seed_summary),
              "Spread used for rank proxy A (all honest runs): "
              + json.dumps({k: (round(v, 4) if v else v) for k, v in spread.items()}),
              "Spread used for rank proxy B (seeds + better_more_data + weaker_handcrafted_features): "
              + json.dumps({k: (round(v, 4) if v else v) for k, v in spread_b.items()})]
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
