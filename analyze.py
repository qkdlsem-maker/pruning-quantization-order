"""Check published counts, or audit a newly generated PQ_CROSS archive.

Python 3.10+, standard library only. No extraction or execution of archive code.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
D, P, T, C = ROUTES = ("dense", "fp32", "per_tensor", "per_channel")
N = "none"
GRIDS = (N, T, C)
sha = lambda data: hashlib.sha256(data).hexdigest()


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def rows(text):
    return list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))


def table(items):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, list(items[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return buf.getvalue()


def analyze(cells, summary):
    """All numbers in pp come directly from integer top-1 counts."""
    correct = {}
    check(len(cells) == 12, "Expected 12 cells")
    for row in cells:
        k = (row["trajectory"], row["final_grid"])
        a, n = int(row["correct"]), int(row["total"])
        check(n == 5000 and 0 <= a <= n and a / 50 == float(row["accuracy_pct"]), k)
        check(k not in correct and a / 50 == summary["accuracy_pct_by_trajectory_then_final_grid"][k[0]][k[1]], k)
        correct[k] = a
    check(set(correct) == {(r,g) for r in ROUTES for g in GRIDS}, "Missing grid cell")
    out = []
    def add(name, value):
        out.append(dict(contrast=name, net_correct_difference=value, percentage_points=f"{value/50:.2f}"))
    for r in ROUTES:
        add(f"final_channel_minus_tensor__{r}", correct[r,C]-correct[r,T])
    delta = {}
    for r in (T,C):
        for g in GRIDS:
            d = correct[r,g] - correct[P,g]
            check(d/50 == summary["delta_vs_fp32_trajectory_pp"][r][g], (r,g))
            delta[r,g] = d
            add(f"{r}_start_minus_fp32_start__final_{g}", d)
        change = delta[r,C] - delta[r,T]
        check(change/50 == summary["same_trajectory_channel_minus_tensor_delta_pp"][r], r)
        add(f"channel_minus_tensor_final_change_in_gap__{r}_start", change)
    for g in GRIDS:
        d = correct[C,g] - correct[T,g]
        check(d/50 == summary["same_grid_channel_minus_tensor_trajectory_pp"][g],g)
        add(f"channel_minus_tensor_start__final_{g}",d)
    diag = delta[C,C] - delta[T,T]
    check(diag / 50 == summary["interaction_channel_minus_tensor_pp"], "Diagonal contrast")
    add("matched_grid_diagonal_difference",diag)
    add("start_by_final_interaction_C_vs_T", (delta[C,C]-delta[C,T])-(delta[T,C]-delta[T,T]))
    return out


def audit(path):
    with ZipFile(path) as z:
        check(len(z.namelist()) == len(set(z.namelist())) == 14, "Archive entries")
        check(sum(f.file_size for f in z.infolist()) < 64_000_000 and z.testzip() is None, "Size or CRC")
        def read(name):
            return json.loads(z.read(name+".json"))
        cfg, split, s = map(read, ["protocol","split","summary"])
        rid = sha(z.read("protocol.json"))[:16]
        check(rid == s["id"] and s["completed_fits"] == 4 and s["validation_evaluations"] == 12, "Run ID")
        check(cfg["model"] == "mobilenetv2" and cfg["weight_only_qdq"]["bits"] == 4
              and cfg["pruning_ratio"] == 0.70, "Design")
        check(sha(z.read("pq_int4_cross.py")) == cfg["script_sha256"] and
              sha(z.read("split.json")) == cfg["split_sha256"], "Code or split digest")
        a, b = split["training"], split["validation"]
        check(len(a) == 45000 and len(b) == 5000 and sorted(a+b) == list(range(50000)), "Partition")
        m = read("masks")
        shapes = dict(m["layout"])
        w = sum(math.prod(v) for v in shapes.values())
        check(w == 2317760 and len(shapes) == 53, "Layout")
        mask_info = []
        zeros = {D:0}
        for r in (P,T,C):
            info = m["metadata"][r]
            packed = z.read(info["packed_file"])
            check(len(packed)*8 == w and sha(packed)==info["packed_sha256"], "Packed mask")
            flat = b"".join(bytes((x >> i) & 1 for i in range(8)) for x in packed)
            check(sha(flat) == info["mask_sha256"], "Mask")
            zeros[r] = flat.count(0)
            check(zeros[r] == info["masked_count"] == 1622432, "Sparsity")
            if r == P:
                ref = int.from_bytes(packed, "little")
            bits = int.from_bytes(packed, "little")
            diff = (ref ^ bits).bit_count()
            jac = (ref & bits).bit_count()/(ref | bits).bit_count()
            check(abs(jac - info["kept_jaccard_vs_fp32"]) < 1e-12, "Jaccard")
            check(abs(diff/w - info["fraction_changed_all_weights"]) < 1e-12, "Mask difference")
            mask_info.append(dict(trajectory=r, eligible=w, removed=zeros[r], changed_vs_fp32=diff,
                                  kept_jaccard_vs_fp32=jac, tied_total=info["tied_total"],
                                  tied_pruned=info["tied_pruned"], mask_sha256=info["mask_sha256"]))
        cells = rows(z.read("validation.csv").decode("utf-8-sig"))
        contrasts = analyze(cells, s)
        recorded = {(c["trajectory"],c["final_grid"]):c for c in cells}
        losses, streams, scale_checks = [], [], []
        dense = read(D)["evaluations"]
        initial = read("initial_scales")
        for r in ROUTES:
            data = read(r)
            fit, ev = data["fit"], data["evaluations"]
            check(fit["trajectory"] == r and fit["id"] == rid and fit["state_sha256"] == ev[N]["state_sha256"], r)
            start = cfg["initial_state_sha256"] if r == D else dense[N if r == P else r]["state_sha256"]
            check(fit["source_sha256"] == start, "Start state")
            if r != D:
                check(fit["mask_sha256"] == m["metadata"][r]["mask_sha256"], "Mask assignment")
                streams.append(fit["sample_stream_sha256"])
            check(fit["seed"] == cfg["baseline_seed" if r == D else "fine_seed"], "Seed")
            check(len(fit["epochs_mean_loss"]) == len(fit["sample_stream_sha256"]) == (20 if r==D else 10), "Epochs")
            for i, loss in enumerate(fit["epochs_mean_loss"],1):
                check(math.isfinite(loss) and loss >= 0, "Loss")
                losses.append(dict(trajectory=r,seed=fit["seed"],epoch=i,mean_loss=loss,
                                   sample_stream_sha256=fit["sample_stream_sha256"][i-1]))
            for g in GRIDS:
                x, row = ev[g], recorded[r,g]
                check(x["correct"] == int(row["correct"]) and x["total"] == 5000 and
                      x["accuracy_pct"] == float(row["accuracy_pct"]), "JSON vs CSV")
                sp = x["sparsity"]
                check(abs(sp["zero_pct"]-100*sp["zero_count"]/w)<1e-10 and sp["zero_pct"] == float(row["zero_pct"])
                      and sp["zero_count"] >= zeros[r], "Zero count")
                if g == N:
                    check(sp["zero_count"] == zeros[r] and not x["final_scales"], "Pre-final")
                else:
                    check(set(x["final_scales"]) == set(shapes), "Scale coverage")
                    if r == D:
                        check(x["final_scales"] == initial[g], "Starting quantizer")
            # A per-channel scale s_j equals max(peak_j, 1e-8)/7.
            # A row strictly below 0.5 of the tensor step rounds to zero.
            # Use this only to predict zero weight rows, never zero activations.
            for layer, shape in shapes.items():
                t = ev[T]["final_scales"][layer]
                c = ev[C]["final_scales"][layer]
                check(t > 0 and len(c) == shape[0] and all(math.isfinite(v) and v>0 for v in c), layer)
                q = [14*v/t for v in c]
                check(math.isclose(max(c),t,rel_tol=1e-6), layer)
                scale_checks.append(dict(trajectory=r,layer=layer,rows=len(c),
                    below_half_step=sum(u < 1-1e-5 for u in q), near_tie=sum(abs(u-1) <= 1e-5 for u in q)))
        check(streams[0] == streams[1] == streams[2], "Fine-tuning sample streams")
        print(f"Verified {rid}, 50 epochs, three masks, 12 evaluations, train/validation partition.")
        return {"protocol.json":z.read("protocol.json").decode(), "summary.json":z.read("summary.json").decode(),
                "validation.csv":table(cells),"contrasts.csv":table(contrasts),"masks.csv":table(mask_info),
                "epochs.csv":table(losses),"scale_diagnostics.csv":table(scale_checks),
                "validation_indices.txt":"".join(f"{i}\n" for i in b)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,help="Local PQ_CROSS_*.zip created by the experiment")
    ap.add_argument("--out",type=Path,help="New directory for the audited run")
    args = ap.parse_args()
    if args.archive:
        result = audit(args.archive)
        if args.out:
            args.out.mkdir(exist_ok=False,parents=True)
            for k,v in result.items():
                (args.out/k).write_bytes(v.encode())
        print(result["contrasts.csv"])
        return
    if args.out:
        ap.error("--out requires --archive")
    root = BASE/"results"
    def read(name):
        return (root/name).read_text(encoding="utf-8")
    summary = json.loads(read("summary.json"))
    cfg = json.loads(read("protocol.json"))
    check(sha(read("protocol.json").encode())[:16] == summary["id"], "Reference protocol ID")
    check(sha((BASE/"pq_int4_cross.py").read_bytes()) == cfg["script_sha256"], "Experiment source digest")
    ids = [int(i) for i in read("validation_indices.txt").splitlines()]
    check(len(ids)==len(set(ids))==5000 and ids==sorted(ids) and min(ids)>=0 and max(ids)<50000, "Validation IDs")
    split = dict(training=sorted(set(range(50000))-set(ids)),validation=ids)
    check(sha(json.dumps(split,sort_keys=True,indent=2).encode()) == cfg["split_sha256"], "Split digest")
    computed = table(analyze(rows(read("validation.csv")),summary))
    check(computed == read("contrasts.csv"), "Published contrasts")
    epochs = rows(read("epochs.csv"))
    streams = [[e["sample_stream_sha256"] for e in epochs if e["trajectory"] == r] for r in (P,T,C)]
    check(len(epochs)==50 and streams[0]==streams[1]==streams[2] and len(streams[0])==10, "Epoch streams")
    print("Reference checks passed. 12 accuracies and all contrasts match the recorded counts.")
    print(computed)


if __name__ == "__main__":
    main()
