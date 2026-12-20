#!/usr/bin/env python3
"""Repeat the INT4 pruning and BN experiment on three new paired seeds.

Place beside the original pq_int4_cross.py and pq_cross_bn.py. Run from the
project directory with --check-only, then --start (Linux) or --run.
No downloads. A CPU smoke test uses --self-test. Checkpoints stay local.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PAIRS = ((3027, 3028), (4027, 4028), (5027, 5028))
SRC = {
    "pq_int4_cross.py": "d7fe34682b433eee6373bc9f892c3003c59ec11ad50bdb1c0df7c546fd0c1c18",
    "pq_cross_bn.py": "de45c094dc07278e5474e96287e0a493cb2e349e87c5586a2043d7f109b34c4e",
}
INPUTS = {
    "train": "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b",
    "meta": "a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9",
}
WEIGHTS = "mobilenet_v2-b0353104.pth"
WEIGHT_SHA = "b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889"
SPLIT_SHA = "d20fe4832170ac903596ec4eb4be731d65399bf1168b56abecd64b5cbfa1e6ac"
CAL_SHA = "8882702a236438e924ad04470332801dd30a98efb28621f2ea701f8752f2ca75"
T, C, P = "per_tensor", "per_channel", "fp32"
COMPARISONS = {
    "primary_T_minus_FP32_final_C_recalibrated": "T start minus FP32 start, final C, recalibrated BN",
    "secondary_T_minus_C_final_C_recalibrated": "T start minus C start, final C, recalibrated BN",
    "secondary_T_minus_dense_final_C_recalibrated": "T start minus dense, final C, recalibrated BN",
    "secondary_change_T_minus_FP32_final_C": "Primary contrast minus its frozen BN counterpart",
}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_sources():
    global cross, bn, np, torch, nn
    sources = {"pq_bn_repeat.py": Path(__file__).read_bytes()}
    for name, expected in SRC.items():
        path = HERE / name
        require(path.is_file(), f"Missing original script beside this file: {name}")
        sources[name] = path.read_bytes()
        require(sha(sources[name]) == expected, f"Original file differs: {name}. Use the exact archived file.")
    # Only load the two pinned sources. Avoid stale bytecode and archive imports.
    for name in SRC:
        path = HERE / name
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = mod
        exec(compile(sources[name], str(path), "exec"), mod.__dict__)
    cross, bn = sys.modules["pq_int4_cross"], sys.modules["pq_cross_bn"]
    np, torch, nn = cross.np, cross.torch, cross.nn
    return sources


def pack(files):
    """Stable member timestamps and order. Only allow listed non-weight files."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for key, payload in sorted(files.items()):
            require(key.endswith((".csv", ".py", ".json")), key)
            z.writestr(zipfile.ZipInfo(key), payload, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def archive(path, files):
    files = dict(files)
    files["manifest.json"] = cross.canonical({k: sha(v) for k,v in files.items()})
    if not path.exists():
        cross.save_new(path, pack(files))
    with zipfile.ZipFile(path) as z:
        require(sorted(z.namelist()) == sorted(files) and z.testzip() is None and
                all(z.read(k) == v for k,v in files.items()), f"Existing archive mismatch: {path}")


def signed_contrasts(summary):
    a = summary["recalibrated"]["accuracy_pct_by_trajectory_then_final_grid"]
    b = summary["frozen"]["accuracy_pct_by_trajectory_then_final_grid"]
    primary = a[T][C] - a[P][C]
    out = dict(zip(COMPARISONS, (primary, a[T][C]-a[C][C], a[T][C]-a["dense"][C],
                                   primary-(b[T][C]-b[P][C]))))
    for arm, acc in (("frozen", b), ("recalibrated", a)):
        for r in (T, C):
            for g in bn.GRIDS:
                out[f"{arm}_{r}_minus_fp32__final_{g}"] = acc[r][g]-acc[P][g]
        out[arm+"_matched_diagonal_gap"] = (acc[C][C]-acc[P][C])-(acc[T][T]-acc[P][T])
        for r in bn.ROUTES:
            out[f"{arm}_final_C_minus_T__{r}"] = acc[r][C]-acc[r][T]
    return {k:round(v, 8) for k,v in out.items()}


def average_csv(reports):
    rows = [signed_contrasts(x) for x in reports]
    require(len(rows) == len(PAIRS), "Incomplete seed panel")
    values = []
    for k in rows[0]:
        v = [s[k] for s in rows]
        values.append([k, *v, statistics.mean(v), statistics.stdev(v), sum(x>0 for x in v)])
    return bn.csv_data(["contrast", *[f"base_{u}_fine_{v}_pp" for u,v in PAIRS],
                        "mean_pp", "sample_sd_pp", "positive_pairs"], values)


def audit_payload(files, old, split, cal_ids, run):
    """Validate fresh and resumed results against all paired correctness flags."""
    require(json.loads(files["sha256.json"]) ==
            {k:sha(v) for k,v in files.items() if k != "sha256.json"}, "BN file digest")
    require(json.loads(files["calibration_indices.json"]) == cal_ids, "Calibration changed")
    summary = json.loads(files["summary.json"])
    require(summary["source_run"] == old["id"] == run and summary["frozen_counts_matched"] == 12,
            "Wrong source run")
    def read(name):
        return list(csv.DictReader(io.StringIO(files[name].decode("utf-8-sig"))))
    flags, cells = read("correctness.csv"), read("results.csv")
    require([int(x["cifar100_train_index"]) for x in flags] == split["validation"], "Misaligned IDs")
    pairs = [(r,g) for r in bn.ROUTES for g in bn.GRIDS]
    require([(row["trajectory"], row["final_grid"]) for row in cells] == pairs, "Grid mismatch")
    n = len(flags)
    for (r,g), row in zip(pairs,cells):
        vals = {}
        for arm in ("frozen","recalibrated"):
            v = [int(x[f"{arm}__{r}__{g}"]) for x in flags]
            require(set(v) <= {0,1} and sum(v) == int(row[arm+"_correct"]) and int(row["total"]) == n
                    and float(row[arm+"_pct"]) == 100*sum(v)/n
                    == summary[arm]["accuracy_pct_by_trajectory_then_final_grid"][r][g], "Incorrect count")
            vals[arm] = v
        f, a = vals.values()
        require(sum(x<y for x,y in zip(f,a)) == int(row["wrong_to_right"]) and
                sum(x>y for x,y in zip(f,a)) == int(row["right_to_wrong"]) and
                100*(sum(a)-sum(f))/n == float(row["gain_pp"]) ==
                summary["recalibrated_minus_frozen_pp"][r][g], "Incorrect transition")
        require(summary["frozen"]["accuracy_pct_by_trajectory_then_final_grid"][r][g] ==
                old["accuracy_pct_by_trajectory_then_final_grid"][r][g], "Frozen reference mismatch")
    return summary


def run_pair(folder, ctx, initial, plan, pair, sources):
    """Reuse original training and scoring primitives. All output is isolated by protocol."""
    u, v = pair
    cross.BASE_SEED, cross.FINE_SEED = u, v
    cfg = dict(plan, baseline_seed=u, fine_seed=v, initial_state_sha256=cross.tensor_digest(initial))
    path = cross.execute(folder, initial, ctx["train"], ctx["val"], ctx["split"], cfg)
    run = sha(cross.canonical(cfg))[:16]
    where = folder / "pq_cross_runs" / run
    bn.RUN = run  # load_model validates the exact per-seed ID, filename, byte digest and tensors.
    with zipfile.ZipFile(path) as z:
        ref = {k:z.read(k) for k in z.namelist()}
    old = json.loads(ref["summary.json"])
    records = {r:json.loads(ref[r+".json"]) for r in bn.ROUTES}
    require(ref["pq_int4_cross.py"] == sources["pq_int4_cross.py"] and
            ref["protocol.json"] == cross.canonical(cfg), "Source changed during experiment")
    protocol = dict(source_run=run, source_sha256={k:sha(content) for k,content in ref.items()},
                    design=cfg, calibration_size=len(ctx["cal"]), validation_size=len(ctx["split"]["validation"]),
                    controls="No final quantizer for each route and no pruning for the dense route.")
    name = f"PQ_BN_PAIR_{u}_{v}_{run}.zip"
    path = folder / name
    if path.exists():
        print("Restoring complete BN results", name, flush=True)
        with zipfile.ZipFile(path) as z:
            require(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), "Pair archive CRC")
            payload = {k[3:]:z.read(k) for k in z.namelist() if k.startswith("bn/")}
        require(payload["protocol.json"] == bn.canonical(protocol), "Wrong BN protocol")
    else:
        models = {r:bn.load_model(where, records[r]["fit"], copy.deepcopy(initial).cpu())
                  for r in bn.ROUTES}
        calibration, validation = bn.data_loaders(ctx["plain"], ctx["split"], ctx["cal"],
                                                 plan["workers"], plan["batch_size"])
        result = bn.evaluate_design(models, records, validation, calibration, torch.device(plan["device"]))
        payload, _ = bn.make_payload(protocol, *result, ctx["split"]["validation"], ctx["cal"],
                                     sources["pq_cross_bn.py"])
        del calibration, validation, models
    report = audit_payload(payload, old, ctx["split"], ctx["cal"], run)
    files = {"bn/"+k:v for k,v in payload.items()}
    files.update({"cross/"+k:ref[k] for k in ("protocol.json","masks.json","validation.csv","summary.json")})
    files["cross/fits.json"] = cross.canonical({r:records[r]["fit"] for r in bn.ROUTES})
    files["contrasts.json"] = cross.canonical(signed_contrasts(report))
    archive(path, {**files, **sources})
    print("PAIR SAVED", path, flush=True)
    return files, report


def run_panel(root, ctx, factory, plan, sources):
    series = sha(cross.canonical(plan))[:16]
    folder = root / "pq_bn_repeat_runs" / series
    folder.mkdir(exist_ok=True, parents=True)
    with cross.single_writer(folder):
        cross.keep_file(folder/"plan.json",cross.canonical(plan))
        files = {"plan.json":cross.canonical(plan), "split.json":cross.canonical(ctx["split"]), **sources}
        summaries, totals = [], []
        initial_hashes = set()
        for i, pair in enumerate(PAIRS,1):
            print(f"PAIR {i}/{len(PAIRS)}  baseline={pair[0]}  fine={pair[1]}", flush=True)
            initial = factory(pair[0])
            initial_hashes.add(cross.tensor_digest(initial))
            require(len(initial_hashes)==i, "Reused initial classifier")
            payload, summary = run_pair(folder,ctx,initial,plan,pair,sources)
            prefix = f"base_{pair[0]}_fine_{pair[1]}/"
            files.update({prefix+k:v for k,v in payload.items()})
            summaries.append(summary)
            totals.extend([[*pair,*line] for line in list(csv.reader(io.StringIO(
                payload["bn/results.csv"].decode("utf-8-sig"))))[1:]])
            del initial
        files["contrasts.csv"] = average_csv(summaries)
        fields = next(csv.reader(io.StringIO(payload["bn/results.csv"].decode("utf-8-sig"))))
        files["results.csv"] = bn.csv_data(["baseline_seed","fine_seed",*fields], totals)
        require(len(totals)==36, "Incomplete result matrix")
        dest = root / f"PQ_BN_REPEAT_{series}.zip"
        archive(dest, files)
        print("COMPLETE: 3 paired seeds / 12 fitted models / 36 frozen and 36 recalibrated cells")
        print("SAVED",dest,flush=True)
        return dest


def base_plan(sources, ctx, device, batch, workers, dense_epochs, fine_epochs):
    return dict(
        design="Matched INT4 order experiment with paired BN arms on three new baseline/fine seed pairs",
        pairs=[list(q) for q in PAIRS], contrasts=COMPARISONS,
        reporting="All seeds, mean and sample SD in pp. No pilot pooling, epoch selection or official test.",
        script_sha256=SRC["pq_int4_cross.py"], sources={k:sha(v) for k,v in sources.items()},
        split_sha256=sha(cross.canonical(ctx["split"])), calibration_sha256=sha(bn.canonical(ctx["cal"])),
        device=str(device), batch_size=batch, workers=workers, baseline_epochs=dense_epochs,
        epochs=fine_epochs, baseline_lr=cross.BASE_LR, lr=cross.LR, weight_decay=cross.WD,
        baseline_schedule="CosineAnnealingLR to 0", fine_schedule="constant", optimizer="Adam",
        bits=cross.BITS, pruning_ratio=cross.RATIO, mask="global L1 per starting state, fixed in fine-tuning",
        normalization="Frozen vs simultaneous BatchNorm2d running-stat reset and cumulative mean. Dropout off.",
        numerical="FP32 forward with weight-only QDQ at designated stages. No activation quantization.")


def self_test(sources):
    torch.set_num_threads(1)
    torch.manual_seed(77)
    labels = torch.arange(32)%4
    ds = torch.utils.data.TensorDataset(torch.randn(32,1,4,4),labels)
    split = cross.split_indices(labels,4,8,2)
    cal = bn.pick_calibration(labels,split,4,6,2,4)
    ctx = {"plain":ds, "train":torch.utils.data.Subset(ds,split["training"]),
           "val":torch.utils.data.Subset(ds,split["validation"]), "split":split,"cal":cal}
    def factory(seed):
        cross.seed_rng(seed)
        return nn.Sequential(nn.Conv2d(1,4,3,padding=1),nn.BatchNorm2d(4),nn.ReLU(),
                             nn.Flatten(),nn.Dropout(.2),nn.Linear(64,4)).eval()
    plan = dict(base_plan(sources, ctx, "cpu", 4, 0, 2, 2),model="toy")
    dummy = {r:{g:70 for g in bn.GRIDS} for r in bn.ROUTES}
    tuned = copy.deepcopy(dummy)
    tuned[T][C], tuned[C][C], tuned[P][C] = 79,74,72
    sample = signed_contrasts({"frozen":bn.contrasts(dummy),"recalibrated":bn.contrasts(tuned)})
    require(list(sample.values())[:4] == [7,5,9,7],"Bad contrast sign")
    with tempfile.TemporaryDirectory() as d:
        path = run_panel(Path(d),ctx,factory,plan,sources)
        old = cross.sha(path)
        with zipfile.ZipFile(path) as z:
            require(not any(k.endswith((".pt",".pth")) for k in z.namelist()),"Weights in archive")
            require(len(z.read("results.csv").splitlines())==37,"Incomplete table")
        def unexpected(*args, **kwargs):
            raise RuntimeError("Unexpected refit or rescoring of completed results")
        cross.train_fit = bn.evaluate_design = unexpected
        run_panel(Path(d),ctx,factory,plan,sources)
        require(old==cross.sha(path),"Resume changed archive")
    print("PASS: CPU toy, 3 seed pairs, 12 fits, 36 frozen matches, 36 recalibrations, archives, resume.")


def prepare(root, sources):
    import PIL
    import torchvision as tv
    import torchvision.transforms as tf
    require(torch.cuda.is_available(),"CUDA required. Use the original training environment.")
    device = torch.device("cuda")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    path = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS
    state = torch.load(io.BytesIO(bn.checked(path, WEIGHT_SHA)),map_location="cpu",weights_only=True)
    def factory(seed):
        cross.seed_rng(seed)
        net = tv.models.mobilenet_v2(weights=None)
        net.load_state_dict(state,strict=True)
        net.classifier[1] = nn.Linear(net.last_channel,100)
        return net.eval().to(device)
    ds = tv.datasets.CIFAR100
    data = root/"data"
    for name, expected in INPUTS.items():
        require(cross.sha(data/ds.base_folder/name) == expected,f"Changed input: {name}")
    shared = [tf.Resize(224),tf.ToTensor(),tf.Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))]
    train_tf = tf.Compose([tf.RandomCrop(32,padding=4),tf.RandomHorizontalFlip()] + shared)
    eval_tf = tf.Compose(shared)
    previous = ds.test_list
    try:
        ds.test_list = []
        raw = ds(str(data), train=True, transform=train_tf, download=False)
    finally:
        ds.test_list = previous
    plain = copy.copy(raw)
    plain.transform = eval_tf
    split = cross.split_indices(raw.targets)
    cal = bn.pick_calibration(raw.targets, split)
    ctx = dict(plain=plain, split=split, cal=cal, train=torch.utils.data.Subset(raw,split["training"]),
               val=torch.utils.data.Subset(plain,split["validation"]))
    plan = base_plan(sources,ctx,device,128,4,20,10)
    plan.update(model="mobilenetv2",dataset="CIFAR100 train only",dataset_sha256=INPUTS,
                checkpoint=WEIGHTS, checkpoint_sha256=WEIGHT_SHA, split_seed=cross.SPLIT_SEED,
                calibration_seed=bn.CAL_SEED, calibration_size=len(cal),calibration_per_class=32,
                train_transform=str(train_tf),validation_transform=str(eval_tf),python=platform.python_version(),
                torch=str(torch.__version__),torchvision=str(tv.__version__),numpy=np.__version__,
                pillow=PIL.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(),deterministic=True,tf32=False,
                reference_run="451c238fed3b53a0",pilot_excluded=True)
    require(plan["split_sha256"]==SPLIT_SHA and plan["calibration_sha256"]==CAL_SHA,
            "Reference split or calibration set mismatch")
    print("Checked V1 weights, CIFAR-100 and disjoint calibration/validation panels.",flush=True)
    print("New pairs:",PAIRS,"GPU:",plan["gpu"],"protocol:",sha(cross.canonical(plan))[:16],flush=True)
    net = factory(PAIRS[0][0])
    prepared = cross.build(net)
    cross.record_masks(prepared)
    require(all(v["masked_count"]==1622432 for v in prepared[2].values()),"Unexpected pruning counts")
    probe = cross.masked_copy(prepared[0][C],prepared[1][C]).train()
    x,y = next(iter(cross.DataLoader(ctx["train"],batch_size=128,num_workers=0)))
    logits = probe(x.to(device))
    loss = cross.classification_loss(logits,y.to(device))
    loss.backward()
    require(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all()
                                         for p in probe.parameters()),"Invalid GPU gradients")
    cross.remove_mask(probe,prepared[1][C])
    tiny = torch.utils.data.DataLoader(torch.utils.data.Subset(plain,cal[:128]),batch_size=128)
    sample = bn.make_final(net,C)
    bn.calibrate(sample,tiny,device)
    require(len(bn.assess(sample,tiny,device))==128,"BN probe failed")
    need_space = 512 * 1024**2
    require(shutil.disk_usage(root).free>need_space,"Please provide at least 512 MiB of free output space.")
    torch.cuda.synchronize()
    print("READY: CUDA backward and BN probe passed. No optimizer steps yet.",flush=True)
    return ctx, factory, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only",action="store_true",help="Default. GPU preflight only.")
    mode.add_argument("--run",action="store_true",help="Run sequentially in this terminal.")
    mode.add_argument("--start",action="store_true",help="Launch detached in Linux, with a fresh log.")
    mode.add_argument("--self-test",action="store_true",help="Tiny synthetic CPU exercise.")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    require(root.is_dir(),"Working directory not found")
    if args.start:
        require(os.name=="posix","--start requires Linux")
        cmd = [sys.executable,"-B","-u",str(Path(__file__).resolve()),"--run","--root",str(root)]
        with tempfile.NamedTemporaryFile(prefix="PQ_BN_REPEAT_",suffix=".log",dir=root,delete=False) as log:
            job = subprocess.Popen(cmd,cwd=root,stdin=subprocess.DEVNULL,stdout=log,
                                   stderr=subprocess.STDOUT,start_new_session=True)
            print("Launched preflight, training only after READY. PID",job.pid)
            print("tail -n 30 -f "+shlex.quote(log.name))
        return
    sources = load_sources()
    if args.self_test:
        return self_test(sources)
    ctx, factory, plan = prepare(root,sources)
    if not args.run:
        print("Check only. No training or output files.")
        return
    torch.cuda.empty_cache()
    run_panel(root,ctx,factory,plan,sources)


if __name__ == "__main__":
    main()
