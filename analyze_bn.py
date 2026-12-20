"""Recompute BN tables from public aggregate counts. Python 3.10+, no third-party libraries."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

BASE = Path(__file__).resolve().parent
DATA = BASE / "results"
D, P, T, C = ROUTES = ("dense", "fp32", "per_tensor", "per_channel")
GRIDS = ("none", T, C)
STATES = ("frozen", "recalibrated")
PAIRS = [(3027,3028), (4027,4028), (5027,5028)]
PILOT = (2027,2028)


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def rows(name):
    with (DATA / (name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def seed(row):
    return int(row["baseline_seed"]), int(row["fine_seed"])


def check_design():
    raw = (DATA/"bn_plan.json").read_bytes()
    plan = json.loads(raw)
    check(hashlib.sha256(raw).hexdigest()[:16] == "e5e69494f3688b65", "Reference plan")
    check(plan["pairs"] == [list(p) for p in PAIRS] and plan["pilot_excluded"], "Pairs")
    for key, digest in plan["sources"].items():
        check(hashlib.sha256((BASE/key).read_bytes()).hexdigest()==digest, key)
    ids = [int(i) for i in (DATA/"validation_indices.txt").read_text().splitlines()]
    split = {"training":sorted(set(range(50000))-set(ids)), "validation":ids}
    raw = json.dumps(split, sort_keys=True, indent=2).encode()
    check(hashlib.sha256(raw).hexdigest()==plan["split_sha256"], "Reference split")
    epochs = rows("bn_epochs")
    for pair in PAIRS:
        streams = []
        for r in ROUTES:
            records = [x for x in epochs if int(x["base_seed"])==pair[0]
                       and int(x["fine_seed"])==pair[1] and x["trajectory"]==r]
            check([int(x["epoch"]) for x in records]==list(range(1,21 if r==D else 11)), "Epochs")
            if r != D:
                streams.append([x["sample_stream_sha256"] for x in records])
        check(streams[0]==streams[1]==streams[2], "Fine-tuning sample order")
    check(len(epochs)==150, "Number of epochs")
    return plan


def read_counts():
    result = {}
    old = {(r["trajectory"],r["final_grid"]):int(r["correct"]) for r in rows("validation")}
    for group, pairs in [("bn_pilot",[PILOT]),("bn_repeats",PAIRS)]:
        cells = rows(group)
        check(len(cells)==12*len(pairs), group)
        for cell in cells:
            u = seed(cell)
            r, g = cell["trajectory"], cell["final_grid"]
            check(u in pairs and r in ROUTES and g in GRIDS and int(cell["total"])==5000, cell)
            for state in STATES:
                key = (u,state,r,g)
                n = int(cell[state+"_correct"])
                check(0<=n<=5000 and n/50==float(cell[state+"_pct"]) and key not in result, key)
                result[key] = n
            before = result[u,"frozen",r,g]
            after = result[u,"recalibrated",r,g]
            up, down = int(cell["wrong_to_right"]),int(cell["right_to_wrong"])
            check(0<=up<=5000-before and 0<=down<=before, "Transition counts")
            check(after-before==up-down and (up-down)/50==float(cell["gain_pp"]), "Change")
            if u == PILOT:
                check(old[r,g]==before, "Pilot cross-check")
    return result


def contrasts(counts, pair):
    def gap(state, r, g, reference):
        return (counts[pair,state,r,g]-counts[pair,state,reference,g])/50
    a = gap("recalibrated",T,C,P)
    out = {
        "primary_T_minus_FP32_final_C_recalibrated": a,
        "secondary_T_minus_C_final_C_recalibrated": gap("recalibrated",T,C,C),
        "secondary_T_minus_dense_final_C_recalibrated": gap("recalibrated",T,C,D),
        "secondary_change_T_minus_FP32_final_C": a-gap("frozen",T,C,P),
    }
    for state in STATES:
        for r in (T,C):
            for g in GRIDS:
                out[f"{state}_{r}_minus_fp32__final_{g}"] = gap(state,r,g,P)
        out[state+"_matched_diagonal_gap"] = gap(state,C,C,P)-gap(state,T,T,P)
        for r in ROUTES:
            out[state+"_final_C_minus_T__"+r] = (counts[pair,state,r,C]-counts[pair,state,r,T])/50
    return {k:round(v,8) for k,v in out.items()}


def check_pairs(counts):
    names = {"T":T,"C":C,"D":D,"P":P}
    seen = set()
    for row in rows("bn_pair_counts"):
        u = seed(row)
        s = row["bn"]
        key = (u,s,row["contrast"])
        check(key not in seen and row["group"]==("pilot" if u==PILOT else "repeat"),key)
        seen.add(key)
        x, _, y, _, g = row["contrast"].split("_")
        a,b,both,neither = [int(row[k]) for k in ("A_only","B_only","both","neither")]
        check(min(a,b,both,neither)>=0 and a+b+both+neither==5000, key)
        check(a+both==counts[u,s,names[x],names[g]] and b+both==counts[u,s,names[y],names[g]], key)
        check(a-b==int(row["net"]) and (a-b)/50==float(row["gap_pp"]), key)
    check(len(seen)==56, "Paired tables")


def main():
    plan = check_design()
    counts = read_counts()
    check_pairs(counts)
    analysis = [contrasts(counts,pair) for pair in PAIRS]
    reference = rows("bn_contrasts")
    check(len(reference)==len(analysis[0]) and {r["contrast"] for r in reference}==set(analysis[0]), "Contrasts")
    for row in reference:
        k = row["contrast"]
        v = [x[k] for x in analysis]
        check(v==[float(row[f"base_{u}_fine_{s}_pp"]) for u,s in PAIRS],k)
        check(abs(mean(v)-float(row["mean_pp"]))<1e-10 and abs(stdev(v)-float(row["sample_sd_pp"]))<1e-10,k)
        check(sum(i>0 for i in v)==int(row["positive_pairs"]),k)
        if k in plan["contrasts"]:
            print(f"{k}: {v}  mean {mean(v):+.3f} pp, SD {stdev(v):.3f} pp")
    print("\nRepeat-only top-1 accuracy (%), mean (sample SD)")
    for r in ROUTES:
        for g in GRIDS:
            def values(s):
                return [counts[pair,s,r,g]/50 for pair in PAIRS]
            old,new = values("frozen"),values("recalibrated")
            print(f"{r:12} {g:12} {mean(old):5.2f} ({stdev(old):5.2f}) -> {mean(new):5.2f} ({stdev(new):5.2f})")
    print("\nExploratory comparison (channel minus tensor start, final per-tensor)")
    change = [(counts[u,"recalibrated",C,T]-counts[u,"recalibrated",T,T])/50 for u in PAIRS]
    print(f"{change}  mean {mean(change):+.3f} pp, SD {stdev(change):.3f} pp")
    print("Checks passed for 24 pilot scores, 72 repeat scores and all 26 repeat contrasts.")


if __name__ == "__main__":
    main()
