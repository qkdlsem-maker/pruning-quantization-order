#!/usr/bin/env python3
"""Frozen vs recalibrated BatchNorm on the 12 cells of CIFAR-100 run 451c238fed3b53a0.

From qp_exp: python -B -u pq_cross_bn.py --check-only
             python -B -u pq_cross_bn.py --run
Use the original tqm Python. Foreground evaluation only. No optimizer, backward,
download, official test set, or checkpoint writes. --self-test uses CPU toy data.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import tempfile
import zipfile

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

RUN = "451c238fed3b53a0"
T, C = "per_tensor", "per_channel"
ROUTES = ("dense", "fp32", T, C)
GRIDS = ("none", T, C)
BATCH, CAL_SEED = 128, 20261221
# Anchors from the supplied original archive. All inputs are read from the
# saved run directory, including its own copy of the original Python source.
PIN = {
    "protocol.json": "451c238fed3b53a0c67e88721eacf6c743d5a2fe674173692ee9b53c26bd5d3e",
    "split.json": "d20fe4832170ac903596ec4eb4be731d65399bf1168b56abecd64b5cbfa1e6ac",
    "pq_int4_cross.py": "d7fe34682b433eee6373bc9f892c3003c59ec11ad50bdb1c0df7c546fd0c1c18",
    "dense.json": "b2d01aeeff81a070e230f2f68d1080f95b18513fd0806100de18559d13a7e9ba",
    "fp32.json": "7bb4e68e437c7067f8e117045e24f4d772ebc5e70973a3f2a416c949ead38421",
    "per_tensor.json": "6d7be3cdbd7059f7e9acbf9f873fe463bff304a8cc6bfd20aab01255013e9618",
    "per_channel.json": "872f8e82c0e6de65f2447297c49dc9cf004f538151cbb235832d466de52709ef",
    "summary.json": "2d6ca8a19af9d382589c2e70c2c65d5b60972788aba97d78edbd18a9f2818c9d",
}


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=2).encode()


def checked(path, expected):
    raw = path.read_bytes()
    need(digest(raw) == expected, f"Input mismatch: {path}")
    return raw


def tensor_hash(model, fixed_only=False):
    out = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        if fixed_only and name.endswith((".num_batches_tracked", ".running_mean", ".running_var")):
            continue
        out.update(f"{name}:{t.dtype}:{tuple(t.shape)}".encode())
        out.update(t.detach().cpu().contiguous().numpy().tobytes())
    return out.hexdigest()


def load_records(folder):
    inputs = {k: checked(folder / k, h) for k, h in PIN.items()}
    cfg, split, summary = (json.loads(inputs[k + ".json"]) for k in ("protocol", "split", "summary"))
    need(cfg["script_sha256"] == PIN["pq_int4_cross.py"] and cfg["split_sha256"] == PIN["split.json"]
         and summary["id"] == RUN == PIN["protocol.json"][:16], "Source protocol mismatch")
    return cfg, split, summary, {r: json.loads(inputs[r + ".json"]) for r in ROUTES}


def load_model(folder, fit, model):
    name = fit["trajectory"]
    need(fit["id"] == RUN and name in ROUTES and fit["local_file"] == name + "_pre_final.pt",
         "Bad model ID or filename")
    raw = checked(folder / fit["local_file"], fit["local_file_sha256"])
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    expected_meta = {k: v for k, v in fit.items() if k not in ("local_file", "local_file_sha256", "mask_sha256")}
    need(saved["meta"] == expected_meta, f"Changed checkpoint metadata: {name}")
    model.load_state_dict(saved["state_dict"], strict=True)
    need(tensor_hash(model) == fit["state_sha256"], f"Changed model tensors: {name}")
    return model.eval().requires_grad_(False)


def layers(net):
    return {name: m for name, m in net.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))}


@torch.no_grad()
def make_final(source, grid):
    need(grid in GRIDS, "Unknown final grid")
    model = copy.deepcopy(source).eval()
    if grid == "none":
        return model
    for layer in layers(model).values():
        w = layer.weight
        if grid == T:
            peak = w.abs().max()
            if peak == 0:
                continue
            scale = peak / 7
        else:
            peak = w.abs().reshape(w.shape[0], -1).max(dim=1).values
            scale = (peak.clamp(min=1e-8) / 7).view(w.shape[0], *([1] * (w.ndim - 1)))
        w.copy_(torch.round(w / scale).clamp(-8, 7) * scale)
    return model


def zero_rows(source, model):
    """Output rows count weights only. Bias and BN may still produce nonzero activations."""
    before = layers(source)
    report = {}
    for name, mod in layers(model).items():
        u = before[name].weight.detach().flatten(1).eq(0).all(1)
        v = mod.weight.detach().flatten(1).eq(0).all(1)
        need(not (u & ~v).any(), f"Regrown row in {name}")
        report[name] = {"type": type(mod).__name__, "n_rows": len(u),
                        "all_zero_pre_final": int(u.sum()), "all_zero_final": int(v.sum()),
                        "new_all_zero": int((v & ~u).sum())}
    return report


def pick_calibration(targets, split, classes=100, n_train=450, n_valid=50, each=32):
    labels = np.asarray(targets)
    tr = np.asarray(split["training"], dtype=np.int64)
    va = np.asarray(split["validation"], dtype=np.int64)
    need(len(tr) == classes*n_train and len(va) == classes*n_valid and
         np.array_equal(np.sort(np.r_[tr, va]), np.arange(len(labels))), "Invalid partition")
    for indices, count in ((tr, n_train), (va, n_valid)):
        need(np.array_equal(np.bincount(labels[indices]), np.full(classes, count)), "Class imbalance")
    rng = np.random.default_rng(CAL_SEED)
    selection = np.concatenate([rng.permutation(tr[labels[tr] == k])[:each] for k in range(classes)])
    indices = rng.permutation(selection).tolist()
    need(len(set(indices)) == classes*each and set(indices).issubset(split["training"]) and
         not set(indices).intersection(split["validation"]), "Invalid calibration split")
    return indices


def data_loaders(data, split, calibration, workers, batch_size):
    def make(ids):
        return DataLoader(Subset(data, ids), batch_size=batch_size, shuffle=False,
                          num_workers=workers, persistent_workers=workers > 0, pin_memory=torch.cuda.is_available(),
                          generator=torch.Generator().manual_seed(0))
    return make(calibration), make(split["validation"])


@torch.inference_mode()
def assess(model, loader, device):
    model.eval()
    parts = []
    for images, targets in loader:
        logits = model(images.to(device, non_blocking=True))
        need(torch.isfinite(logits).all(), "Validation logits are nonfinite")
        parts.append(logits.argmax(1).cpu().eq(targets).numpy())
    flags = np.concatenate(parts)
    need(len(flags) == len(loader.dataset), "Partial validation")
    return flags


@torch.no_grad()
def calibrate(model, loader, device):
    """Simultaneous BN pass. Each layer sees activations normalized by upstream batch statistics."""
    immutable = tensor_hash(model, fixed_only=True)
    model.eval()
    bn = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    need(bn and all(m.track_running_stats for m in bn), "Missing BatchNorm buffers")
    for m in bn:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    need(all(isinstance(m, nn.BatchNorm2d) or not m.training for m in model.modules()), "Other modules in train mode")
    n = 0
    for images, _ in loader:
        need(len(images) == loader.batch_size, "Calibration requires full batches")
        outputs = model(images.to(device, non_blocking=True))
        need(torch.isfinite(outputs).all(), "Calibration logits are nonfinite")
        n += len(images)
    model.eval()
    need(n == len(loader.dataset) and n > 0, "Partial calibration")
    for m in bn:
        need(m.num_batches_tracked.item() == len(loader) and torch.isfinite(m.running_mean).all()
             and torch.isfinite(m.running_var).all() and (m.running_var >= 0).all(), "Invalid BN statistics")
    need(tensor_hash(model, fixed_only=True) == immutable, "Changed tensors outside BN statistics")


def accuracy_map(flags):
    return {r: {g: 100 * int(flags[r, g].sum()) / len(flags[r, g]) for g in GRIDS} for r in ROUTES}


def contrasts(acc):
    delta = {r: {g: round(acc[r][g] - acc["fp32"][g], 8) for g in GRIDS} for r in (T, C)}
    return {
        "accuracy_pct_by_trajectory_then_final_grid": acc,
        "delta_vs_fp32_trajectory_pp": delta,
        "interaction_channel_minus_tensor_pp": round(delta[C][C] - delta[T][T], 8),
        "same_trajectory_channel_minus_tensor_delta_pp": {r: round(delta[r][C]-delta[r][T], 8) for r in (T,C)},
        "same_grid_channel_minus_tensor_trajectory_pp": {g: round(acc[C][g]-acc[T][g], 8) for g in GRIDS},
        "final_channel_minus_tensor_pp": {r: round(acc[r][C]-acc[r][T], 8) for r in ROUTES},
    }


def evaluate_design(models, records, validation, calibration, device, check_only=False):
    states, zeros, before, after, changed = {}, {}, {}, {}, {}
    for r in ROUTES:
        zeros[r] = {}
        source = models[r].to(device)
        for g in GRIDS:
            model = make_final(source, g)
            ref = records[r]["evaluations"][g]
            need(tensor_hash(model) == ref["state_sha256"], f"Pre-eval tensor mismatch {r}/{g}")
            zeros[r][g] = zero_rows(source, model)
            states[r, g] = model.cpu()
        models[r].cpu()
    print("Verified all 12 final tensor hashes.", flush=True)
    if check_only:
        probe = copy.deepcopy(states["fp32", C]).to(device)
        images = next(iter(calibration))[0]
        with torch.no_grad():
            out = probe(images.to(device))
        need(torch.isfinite(out).all() and out.shape[0] == len(images), "Probe failed")
        print("READY: checkpoints, split, final tensors and inference verified. No scores or files written.")
        return
    for (r, g), model in states.items():
        flags = assess(model.to(device), validation, device)
        ref = records[r]["evaluations"][g]
        hits = int(flags.sum())
        need(hits == ref["correct"] and len(flags) == ref["total"] and
             100*hits/len(flags) == ref["accuracy_pct"], f"Frozen BN mismatch {r}/{g}: {hits} vs {ref['correct']}")
        need(tensor_hash(model) == ref["state_sha256"], "Frozen evaluation changed state")
        before[r, g] = flags
        model.cpu()
        print(f"Frozen match  {r:11s} {g:11s}  {hits}/{len(flags)}", flush=True)
    print("12/12 matched. Re-estimating BN statistics on the fixed training subset.", flush=True)
    for (r, g), model in states.items():
        model.to(device)
        calibrate(model, calibration, device)
        flags = assess(model, validation, device)
        after[r, g] = flags
        changed.setdefault(r, {})[g] = tensor_hash(model)
        model.cpu()
        print(f"Recalibrated  {r:11s} {g:11s}  {int(flags.sum())}/{len(flags)} = {100*flags.mean():.2f}%", flush=True)
    return before, after, zeros, changed


def csv_data(header, rows):
    f = io.StringIO(newline="")
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)
    return f.getvalue().encode("utf-8-sig")


def make_payload(protocol, before, after, zeros, changed, val_ids, cal_ids, script):
    states = list(before)
    counts = []
    gains = {}
    for r, g in states:
        a, b = before[r, g], after[r, g]
        need(len(a) == len(b) == len(val_ids), "Validation ID alignment")
        n, x, y = len(a), int(a.sum()), int(b.sum())
        gain = 100 * (y-x) / n
        gains.setdefault(r, {})[g] = gain
        counts.append([r, g, n, x, y, 100*x/n, 100*y/n, gain, int((~a & b).sum()), int((a & ~b).sum())])
    report = {"source_run": protocol["source_run"], "frozen_counts_matched": len(states),
              "frozen": contrasts(accuracy_map(before)), "recalibrated": contrasts(accuracy_map(after)),
              "recalibrated_minus_frozen_pp": gains, "recalibrated_state_sha256": changed}
    flags = [out[r,g] for out in (before,after) for r,g in states]
    columns = [f"{arm}__{r}__{g}" for arm in ("frozen","recalibrated") for r,g in states]
    payload = {
        "protocol.json": canonical(protocol), "summary.json": canonical(report),
        "calibration_indices.json": canonical(cal_ids), "zero_rows.json": canonical(zeros),
        "results.csv": csv_data(["trajectory","final_grid","total","frozen_correct","recalibrated_correct",
                                 "frozen_pct","recalibrated_pct","gain_pp","wrong_to_right","right_to_wrong"], counts),
        "correctness.csv": csv_data(["cifar100_train_index",*columns],
                                    zip(val_ids, *(a.astype(np.uint8) for a in flags))),
        "pq_cross_bn.py": script,
    }
    payload["sha256.json"] = canonical({k: digest(v) for k,v in payload.items()})
    return payload, report


def publish(root, payload):
    # Build and verify the complete archive in memory, then create a fresh unique file.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, raw in payload.items():
            z.writestr(name, raw)
    with zipfile.ZipFile(buf) as z:
        need(z.testzip() is None and all(z.read(k)==v for k,v in payload.items()), "Output CRC error")
    with tempfile.NamedTemporaryFile(mode="wb", prefix="PQ_BN_"+RUN+"_", suffix=".zip", dir=root, delete=False) as out:
        out.write(buf.getvalue())
        out.flush()
        os.fsync(out.fileno())
    path = Path(out.name)
    need(path.read_bytes() == buf.getvalue(), "Output verification failed")
    return path


def self_test():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    labels = torch.arange(32) % 4
    data = TensorDataset(torch.randn(32, 1, 4, 4), labels)
    split = {"training": list(range(24)), "validation": list(range(24, 32))}
    cal_ids = pick_calibration(labels, split, 4, 6, 2, 4)
    cal, val = data_loaders(data, split, cal_ids, 0, 4)
    models, records = {}, {}
    device = torch.device("cpu")
    for r in ROUTES:
        model = nn.Sequential(nn.Conv2d(1,4,3,padding=1), nn.BatchNorm2d(4), nn.ReLU(),
                              nn.Dropout(.5), nn.Flatten(), nn.Linear(64,4)).eval().requires_grad_(False)
        model[0].weight[0].fill_(1e-5)
        model[0].weight[1].zero_()
        models[r] = model
        refs = records[r] = {"evaluations": {}}
        for g in GRIDS:
            final = make_final(model,g)
            a = assess(final, val, device)
            refs["evaluations"][g] = dict(state_sha256=tensor_hash(final), correct=int(a.sum()),
                                           total=len(a), accuracy_pct=100*a.mean())
    original = [tensor_hash(m) for m in models.values()]
    evaluate_design(models, records, val, cal, device, True)
    result = evaluate_design(models, records, val, cal, device)
    before, after, zeros, changed = result
    need(zeros["fp32"][T]["0"]["new_all_zero"] == 1 and
         zeros["fp32"][C]["0"]["all_zero_final"] == 1, "Zero-row test")
    need(original == [tensor_hash(m) for m in models.values()], "Input models mutated")
    repeated = make_final(models["dense"], T)
    calibrate(repeated, cal, device)
    need(tensor_hash(repeated) == changed["dense"][T] and
         np.array_equal(assess(repeated, val, device), after["dense", T]), "Nondeterministic replay")
    payload, report = make_payload({"source_run":"toy"}, *result, split["validation"], cal_ids, Path(__file__).read_bytes())
    with tempfile.TemporaryDirectory() as d:
        path1 = publish(Path(d), payload)
        path2 = publish(Path(d), payload)
        need(path1 != path2 and path1.exists(), "Archive collision")
        with zipfile.ZipFile(path1) as z:
            rows = list(csv.reader(io.StringIO(z.read("correctness.csv").decode("utf-8-sig"))))
            need(len(rows)==9 and len(rows[0])==25 and json.loads(z.read("summary.json"))==report, "Export")
    print("PASS: CPU toy, 12 frozen and 12 recalibrated cells, BN-only updates, repeat, zero rows, paired CSV, fresh ZIP.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Default. Verify data, checkpoints and final states.")
    mode.add_argument("--run", action="store_true", help="Run all paired evaluations in the foreground.")
    mode.add_argument("--self-test", action="store_true", help="Synthetic CPU-only tests without torchvision.")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    need(args.workers >= 0, "Specify nonnegative --workers")
    import torchvision
    import torchvision.transforms as tf
    import PIL
    root = args.root.expanduser().resolve()
    folder = root / "pq_cross_runs" / RUN
    script = Path(__file__).read_bytes()
    print("Checking original run", folder, flush=True)
    cfg, split, old, records = load_records(folder)
    need(torch.cuda.is_available(), "CUDA unavailable. Use the tqm environment.")
    device = torch.device("cuda")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(CAL_SEED)
    env = dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(),
               python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__)
    print("Environment", env, flush=True)
    for name, value in env.items():
        if cfg[name] != value:
            print(f"Warning: original {name}={cfg[name]} differs. Exact state and count checks remain active.")
    ds = torchvision.datasets.CIFAR100
    directory = root / "data"
    for name, expected in cfg["dataset_sha256"].items():
        checked(directory / ds.base_folder / name, expected)
    transform = tf.Compose([tf.Resize(224), tf.ToTensor(), tf.Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))])
    need(str(transform)==cfg["validation_transform"], "Preprocessing mismatch. Use the original tqm environment.")
    # Do not even require the official test files for torchvision's integrity check.
    test_list = ds.test_list
    try:
        ds.test_list = []
        data = ds(str(directory), train=True, transform=transform, download=False)
    finally:
        ds.test_list = test_list
    cal_ids = pick_calibration(data.targets, split)
    val_ids = split["validation"]
    cal, val = data_loaders(data, split, cal_ids, args.workers, BATCH)
    need(len(cal_ids)==3200 and len(cal)==25 and len(val_ids)==5000, "Wrong split")
    print("CIFAR-100 calibration 3200 / validation 5000. Disjoint. Official test unused.", flush=True)
    models = {}
    for r in ROUTES:
        net = torchvision.models.mobilenet_v2(weights=None, num_classes=100)
        models[r] = load_model(folder, records[r]["fit"], net)
        print("Verified", r, flush=True)
    result = evaluate_design(models, records, val, cal, device, check_only=not args.run)
    if not args.run:
        return
    protocol = dict(
        source_run=RUN, source_hashes=PIN, script_sha256=digest(script), environment=env,
        source_files={r:records[r]["fit"]["local_file_sha256"] for r in ROUTES},
        validation_transform=str(transform), dataset_sha256=cfg["dataset_sha256"], split_sha256=cfg["split_sha256"],
        frozen_reference="Original split validation. Hash final model before every frozen assessment. Match all counts.",
        scope="Exploratory paired evaluation. One baseline and one fine-tuning seed. No fitting or official test.",
        calibration="CIFAR-100 training partition. Random permutation within each class, first 32 each, then global permutation. NumPy default_rng.",
        calibration_seed=CAL_SEED, calibration_sha256=digest(canonical(cal_ids)), calibration_size=len(cal_ids),
        validation_size=len(val_ids), validation_ids_sha256=digest(canonical(val_ids)),
        batch_size=BATCH, workers=args.workers, deterministic=True, tf32=False,
        method="Reset BN statistics per cell. BatchNorm2d only in train mode. Cumulative average of 25 full batches, momentum=None. Dropout disabled. Validation in eval mode.",
        quantization=cfg["weight_only_qdq"], zero_rows="Counts of all-zero Conv2d filters or Linear rows by weights only. Bias and BN not counted.",
        correctness="One row per original train index in validation. 1 means correct.",
        interaction="(C,C)-(fp32,C) minus (T,T)-(fp32,T), in pp. This changes both the starting route and final grid.")
    payload, report = make_payload(protocol, *result, val_ids, cal_ids, script)
    need(all(report["frozen"][k] == old[k] for k in old if k in report["frozen"]), "Summary mismatch")
    path = publish(root, payload)
    print("COMPLETE: 12 frozen matches / 12 BN recalibrations and validation evaluations")
    print("Gains (pp)", report["recalibrated_minus_frozen_pp"])
    print("SAVED", path)


if __name__ == "__main__":
    main()
