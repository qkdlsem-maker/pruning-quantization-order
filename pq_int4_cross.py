#!/usr/bin/env python3
"""INT4 cross-evaluation. CIFAR-100 training split only, no downloads.
Default checks cached ImageNet V1 weights, a fixed 45k/5k split and GPU backward.
--run trains one dense model and three matched compressed trajectories. --start
runs it detached on Linux. Rerun to reuse finished fits. Checkpoints remain local.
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
import random
import re
import shutil
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from torch import nn
from torch.nn.utils import prune
from torch.utils.data import DataLoader, Dataset

SPLIT_SEED, BASE_SEED, FINE_SEED = 20261220, 2027, 2028
BASE_EPOCHS, BASE_LR = 20, 1e-3
BITS, RATIO = 4, 0.70
GRIDS = ("per_tensor", "per_channel")
STARTS = ("fp32", *GRIDS)
EPOCHS, BATCH_SIZE, LR, WD = 10, 128, 1e-4, 1e-4


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def canonical(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, sort_keys=True, indent=2).encode()


def save_new(path, payload):
    """Atomic publish on the same filesystem. Never replace an existing file."""
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".partial_", delete=False) as f:
        tmp = Path(f.name)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    try:
        if os.name == "nt":
            os.rename(tmp, path)  # Windows fails if the destination already exists.
        else:
            os.link(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def keep_file(path, payload):
    if path.exists():
        need(path.read_bytes()==payload, f"Existing file has changed: {path}")
    else:
        save_new(path, payload)


@contextmanager
def single_writer(folder):
    if os.name != "posix":
        yield
        return
    import fcntl
    with (folder / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as ex:
            raise RuntimeError("A copy is already running for this protocol.") from ex
        yield


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_init(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def layers(model):
    return {name: module for name, module in model.named_modules()
            if isinstance(module, (nn.Conv2d, nn.Linear))}


@torch.no_grad()
def quantize(model, bits):
    """Match the original symmetric per-tensor quantize/dequantize."""
    high = 2 ** (bits - 1) - 1
    scales = {}
    for name, layer in layers(model).items():
        w = layer.weight
        peak = w.abs().max()
        if not torch.isfinite(peak):
            raise ValueError(f"Nonfinite weight in {name}")
        scale = peak / high
        if peak > 0:
            w.copy_(torch.round(w / scale).clamp(-high - 1, high) * scale)
        scales[name] = scale.item()  # zero denotes a skipped all-zero tensor
    return scales


@torch.no_grad()
def make_mask(source, ratio=RATIO):
    # Keep the PyTorch global top-k tie rule of the original implementation.
    scratch = copy.deepcopy(source)
    modules = layers(scratch)
    prune.global_unstructured([(m, "weight") for m in modules.values()],
                              pruning_method=prune.L1Unstructured, amount=ratio)
    mask = {k: m.weight_mask.bool().clone() for k, m in modules.items()}
    flat = torch.cat([x.flatten() for x in mask.values()])
    count = flat.numel()
    removed = count - int(flat.sum().item())
    if removed != round(ratio * count):
        raise RuntimeError("Unexpected masked count")
    return mask, {"eligible_weights": count, "masked_count": removed,
                  "masked_pct": 100 * removed / count,
                  "mask_sha256": hashlib.sha256(flat.cpu().numpy().tobytes()).hexdigest()}


def masked_copy(start, mask):
    model = copy.deepcopy(start)
    for name, module in layers(model).items():
        prune.custom_from_mask(module, "weight", mask[name].to(module.weight.dtype))
    return model


@torch.no_grad()
def remove_mask(model, mask):
    for name, layer in layers(model).items():
        if not torch.equal(layer.weight_mask.bool(), mask[name]):
            raise RuntimeError(f"Changed mask in {name}")
        prune.remove(layer, "weight")


@torch.no_grad()
def zero_counts(model, mask):
    zeros = 0
    n = 0
    for name, layer in layers(model).items():
        weights = layer.weight
        if (weights.ne(0) & ~mask[name]).any():
            raise RuntimeError(f"Regrowth at masked weights in {name}")
        zeros += int(weights.eq(0).sum().item())
        n += weights.numel()
    return {"zero_count": zeros, "zero_pct": 100 * zeros / n}


@torch.no_grad()
def qdq(model, grid):
    if grid == "per_tensor":
        return quantize(model, BITS)
    if grid != "per_channel":
        raise ValueError(grid)
    # The archived experiment_perchannel.py floors the peak before dividing.
    scales = {}
    for name, mod in layers(model).items():
        w = mod.weight
        peak = w.abs().reshape(w.shape[0], -1).max(dim=1).values
        if not torch.isfinite(peak).all():
            raise ValueError(f"Nonfinite weight in {name}")
        s = peak.clamp(min=1e-8) / 7
        scale = s.view(w.shape[0], *([1] * (w.ndim - 1)))
        w.copy_(torch.round(w / scale).clamp(-8, 7) * scale)
        scales[name] = s.cpu().tolist()
    return scales


def tensor_digest(model):
    result = hashlib.sha256()
    # Removing pruning hooks can reorder weight/bias registrations. Compare
    # contents in a canonical order, including every BatchNorm buffer.
    for name, t in sorted(model.state_dict().items()):
        result.update(f"{name}:{t.dtype}:{tuple(t.shape)}".encode())
        result.update(t.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def build(base):
    sources = {"fp32": base}
    scales = {}
    for grid in GRIDS:
        sources[grid] = copy.deepcopy(base)
        scales[grid] = qdq(sources[grid], grid)
    masks = {}
    metadata = {}
    for key, source in sources.items():
        masks[key], metadata[key] = make_mask(source, ratio=RATIO)
    flat = {k: torch.cat([v.flatten() for v in m.values()]) for k, m in masks.items()}
    for grid in GRIDS:
        fm, qm = flat["fp32"], flat[grid]
        metadata[grid]["kept_jaccard_vs_fp32"] = (fm & qm).sum().item() / (fm | qm).sum().item()
        metadata[grid]["fraction_changed_all_weights"] = (fm ^ qm).sum().item() / fm.numel()
    return sources, masks, metadata, scales



def record_masks(prepared):
    """Full masks use np.unpackbits(bytes, bitorder='little', count=N) in layer order."""
    sources, masks, info, _ = prepared
    packed = {}
    layout = {k:[] for k in STARTS}
    for key in STARTS:
        flat = torch.cat([u.detach().flatten() for u in masks[key].values()]).cpu()
        for name,t in masks[key].items():
            layout[key].append([name,list(t.shape)])
        need(layout[key] == layout["fp32"], "Inconsistent mask layout")
        packed[key] = np.packbits(flat.numpy(), bitorder="little").tobytes()
        meta = info[key]
        meta["packed_file"] = "mask_" + key + ".bin"
        meta["packed_sha256"] = hashlib.sha256(packed[key]).hexdigest()
        magnitudes = torch.cat([m.weight.detach().abs().flatten() for m in layers(sources[key]).values()]).cpu()
        cutoff = magnitudes[~flat].max()
        need(magnitudes[flat].min() >= cutoff, "Mask violates magnitude threshold")
        meta["cutoff"] = float(cutoff)
        tied = magnitudes == cutoff
        meta["tied_total"] = int(tied.sum())
        meta["tied_pruned"] = int((tied & ~flat).sum())
        meta["kept_jaccard_vs_fp32"] = meta.get("kept_jaccard_vs_fp32", 1.0)
        meta["fraction_changed_all_weights"] = meta.get("fraction_changed_all_weights", 0.0)
    return packed, layout["fp32"]


class Indexed(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, j):
        x,y = self.base[j]
        return x,y,j


def classification_loss(logits, labels):
    # Integer labels, unit weights, no smoothing: ordinary cross-entropy.
    return -logits.log_softmax(dim=1).gather(1, labels[:,None]).mean()


def train_fit(model, data, seed, device, workers, epochs, batch_size, dense=False):
    seed_rng(seed)
    loader = DataLoader(Indexed(data), batch_size=batch_size, shuffle=True,
                        num_workers=workers, worker_init_fn=worker_init,
                        generator=torch.Generator().manual_seed(seed),
                        pin_memory=device.type=="cuda")
    opt = torch.optim.Adam(model.parameters(), lr=BASE_LR if dense else LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if dense else None
    losses, streams = [], []
    for ep in range(epochs):
        start = time.monotonic()
        model.train()
        total = 0
        running = torch.zeros((), device=device)
        order = hashlib.sha256()
        for images,labels,index in loader:
            # All indices plus the first transformed example in each batch.
            order.update(index.numpy().tobytes())
            order.update(images[0].contiguous().numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            logits = model(images.to(device,non_blocking=True))
            loss = classification_loss(logits, labels.to(device,non_blocking=True))
            loss.backward()
            opt.step()
            running += labels.numel()*loss.detach()
            total += labels.numel()
        need(total==len(data) and torch.isfinite(running), "Nonfinite loss or partial epoch")
        if scheduler is not None:
            scheduler.step()
        losses.append(running.item()/total)
        streams.append(order.hexdigest())
        print(f"  epoch {ep+1}/{epochs}  loss={losses[-1]:.5f}  {time.monotonic()-start:.1f}s",flush=True)
    return losses, streams


@torch.inference_mode()
def evaluate(model, data, device, workers, batch_size):
    model.eval()
    good = total = 0
    loader = DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=workers,
                        generator=torch.Generator().manual_seed(0), pin_memory=device.type=="cuda")
    for x,y in loader:
        logits = model(x.to(device,non_blocking=True))
        need(torch.isfinite(logits).all(), "Nonfinite logits")
        good += int((logits.argmax(1).cpu()==y).sum())
        total += y.numel()
    need(total==len(data), "Incomplete evaluation")
    return {"correct":good, "total":total, "accuracy_pct":100*good/total}


def split_indices(targets, classes=100, each=500, held=50):
    y=np.asarray(targets)
    rng=np.random.default_rng(SPLIT_SEED)
    tr, val=[], []
    for c in range(classes):
        ix=np.flatnonzero(y==c)
        need(len(ix)==each, "Unexpected per-class size")
        ix=rng.permutation(ix)
        tr.extend(ix[held:].tolist())
        val.extend(ix[:held].tolist())
    tr.sort()
    val.sort()
    need(sorted(tr+val)==list(range(len(y))), "Missing or overlapping rows")
    return {"training":tr,"validation":val}


def fit_or_restore(folder,run_id,key,source,mask,train,cfg):
    dense=key=="dense"
    epochs=cfg["baseline_epochs"] if dense else cfg["epochs"]
    seed=BASE_SEED if dense else FINE_SEED
    path=folder/(key+"_pre_final.pt")
    stream_id={"id":run_id,"trajectory":key,"seed":seed,"source_sha256":tensor_digest(source)}
    if path.exists():
        print("Restoring",key,flush=True)
        saved=torch.load(path,map_location="cpu",weights_only=True)
        meta=saved["meta"]
        need(all(meta[k]==v for k,v in stream_id.items()),"Checkpoint protocol mismatch")
        model=copy.deepcopy(source)
        model.load_state_dict(saved["state_dict"],strict=True)
        need(tensor_digest(model)==meta["state_sha256"],"Checkpoint content mismatch")
    else:
        print("Training",key,flush=True)
        model=copy.deepcopy(source) if dense else masked_copy(source,mask)
        losses, streams=train_fit(model,train,seed,torch.device(cfg["device"]),
                                  cfg["workers"],epochs,cfg["batch_size"],dense=dense)
        if not dense:
            remove_mask(model,mask)
            zero_counts(model,mask)
        meta=dict(stream_id, epochs_mean_loss=losses, sample_stream_sha256=streams,
                  state_sha256=tensor_digest(model))
        buf=io.BytesIO()
        torch.save({"meta":meta,"state_dict":{n:t.detach().cpu() for n,t in model.state_dict().items()}},buf)
        save_new(path,buf.getvalue())
    need(len(meta["epochs_mean_loss"])==len(meta["sample_stream_sha256"])==epochs,
         "Incomplete fit record")
    return model.eval(),dict(meta,local_file=path.name,local_file_sha256=sha(path))


def score_grid(model,mask,val,cfg):
    if mask is None:
        mask={n:torch.ones_like(m.weight,dtype=torch.bool) for n,m in layers(model).items()}
    out={}
    for grid in ("none",*GRIDS):
        final=copy.deepcopy(model)
        scales={} if grid=="none" else qdq(final,grid)
        result=evaluate(final,val,torch.device(cfg["device"]),cfg["workers"],cfg["batch_size"])
        out[grid]=dict(result,final_scales=scales,sparsity=zero_counts(final,mask),
                       state_sha256=tensor_digest(final))
        print("  validation",grid,result["accuracy_pct"],flush=True)
        del final
    return out


def summarize(records,run_id):
    acc={k:{g:e["accuracy_pct"] for g,e in r["evaluations"].items()} for k,r in records.items()}
    diff={k:{g:round(acc[k][g]-acc["fp32"][g],8) for g in ("none",*GRIDS)} for k in GRIDS}
    t,c=GRIDS
    return {"id":run_id,"completed_fits":4,"validation_evaluations":12,
            "scope":"Exploratory. One baseline, one fine-tuning seed. CIFAR-100 train split only.",
            "accuracy_pct_by_trajectory_then_final_grid":acc,"delta_vs_fp32_trajectory_pp":diff,
            "interaction_channel_minus_tensor_pp":round(diff[c][c]-diff[t][t],8),
            "same_trajectory_channel_minus_tensor_delta_pp":
                {k:round(diff[k][c]-diff[k][t],8) for k in GRIDS},
            "same_grid_channel_minus_tensor_trajectory_pp":
                {g:round(diff[c][g]-diff[t][g],8) for g in ("none",*GRIDS)}}


def execute(root,initial,train,val,split,cfg):
    run_id=hashlib.sha256(canonical(cfg)).hexdigest()[:16]
    folder=root/"pq_cross_runs"/run_id
    folder.mkdir(exist_ok=True,parents=True)
    archive=root/f"PQ_CROSS_{run_id}.zip"
    print("RUN DIRECTORY",folder,flush=True)
    with single_writer(folder):
        files=[]
        def keep(name,data):
            keep_file(folder/name,data)
            files.append(name)
        keep("protocol.json",canonical(cfg))
        keep("split.json",canonical(split))
        keep("pq_int4_cross.py",Path(__file__).read_bytes())
        records={}
        ref=None
        for key in ("dense",*STARTS):
            source=initial if key=="dense" else prepared[0][key]
            mask=None if key=="dense" else prepared[1][key]
            model,meta=fit_or_restore(folder,run_id,key,source,mask,train,cfg)
            if key=="dense":
                prepared=build(model)
                packed,layout=record_masks(prepared)
                keep("masks.json",canonical({"metadata":prepared[2],"layout":layout,
                     "encoding":"1 kept. Concatenate layers in listed order, little bit order, ignore tail padding."}))
                keep("initial_scales.json",canonical(prepared[3]))
                for g in STARTS:
                    keep(prepared[2][g]["packed_file"],packed[g])
                    if cfg.get("model")=="mobilenetv2":
                        need(prepared[2][g]["masked_count"]==1622432,"Incorrect mask count")
            else:
                if ref is None:
                    ref=meta["sample_stream_sha256"]
                need(meta["sample_stream_sha256"]==ref,"Unpaired fine-tuning batches")
                meta["mask_sha256"]=prepared[2][key]["mask_sha256"]
                zero_counts(model,mask)
            name=key+".json"
            if (folder/name).exists():
                prior=json.loads((folder/name).read_text(encoding="utf-8"))
                need(prior["fit"]==meta,"Metadata changed")
                scores=prior["evaluations"]
            else:
                scores=score_grid(model,mask,val,cfg)
            need(set(scores)=={"none",*GRIDS} and scores["none"]["state_sha256"]==meta["state_sha256"],
                 "Wrong evaluation states")
            for e in scores.values():
                need(e["total"]==len(val) and 0<=e["correct"]<=len(val)
                     and e["accuracy_pct"]==100*e["correct"]/len(val)
                     and e["sparsity"]["zero_count"]>=scores["none"]["sparsity"]["zero_count"],
                     "Invalid evaluation")
            records[key]={"fit":meta,"evaluations":scores}
            keep(name,canonical(records[key]))
            del model
        csv_out=io.StringIO(newline="")
        writer=csv.writer(csv_out)
        writer.writerow(["trajectory","final_grid","correct","total","accuracy_pct","zero_pct"])
        for k,r in records.items():
            for g in ("none",*GRIDS):
                e=r["evaluations"][g]
                writer.writerow([k,g,e["correct"],e["total"],e["accuracy_pct"],e["sparsity"]["zero_pct"]])
        keep("validation.csv",csv_out.getvalue().encode("utf-8-sig"))
        summary=summarize(records,run_id)
        keep("summary.json",canonical(summary))
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
            for name in files:
                z.write(folder/name,arcname=name)
        if not archive.exists():
            save_new(archive,buf.getvalue())
        with zipfile.ZipFile(archive) as z:
            need(z.testzip() is None and sorted(z.namelist())==sorted(files)
                 and all(z.read(n)==(folder/n).read_bytes() for n in files), "Archive verification failed")
        print("COMPLETE: 4 fits / 12 validation evaluations",summary,flush=True)
        print("SAVED",archive,flush=True)
        return archive


def self_test():
    torch.set_num_threads(1)
    seed_rng(3)
    model=nn.Sequential(nn.Conv2d(1,2,3,padding=1),nn.BatchNorm2d(2),nn.ReLU(),
                        nn.Flatten(),nn.Dropout(.2),nn.Linear(32,3))
    labels=torch.arange(18)%3
    data=torch.utils.data.TensorDataset(torch.randn(18,1,4,4),labels)
    split=split_indices(labels,classes=3,each=6,held=2)
    full=split_indices(np.repeat(np.arange(100),500))
    need(len(full["training"])==45000 and len(full["validation"])==5000,"Production split")
    train,val=[torch.utils.data.Subset(data,split[k]) for k in ("training","validation")]
    initial=tensor_digest(model)
    cfg=dict(device="cpu",workers=0,baseline_epochs=2,epochs=2,batch_size=4)
    fake={k:{"evaluations":{g:{"accuracy_pct":n} for g,n in zip(("none",*GRIDS),vals)}}
          for k,vals in zip(("dense",*STARTS),[(99,80,90),(72,20,40),(73,30,42),(74,22,37)])}
    check=summarize(fake,"toy")
    need(check["interaction_channel_minus_tensor_pp"]==-13 and
         check["same_trajectory_channel_minus_tensor_delta_pp"]["per_tensor"]==-8,
         "Contrast sign or indexing")
    with tempfile.TemporaryDirectory() as d:
        path=execute(Path(d),model,train,val,split,cfg)
        before=sha(path)
        with zipfile.ZipFile(path) as z:
            result=json.loads(z.read("summary.json"))
            need(not any(n.endswith(".pt") for n in z.namelist()),"Weights archived")
            masks=json.loads(z.read("masks.json"))["metadata"]
            for k,m in masks.items():
                raw=np.unpackbits(np.frombuffer(z.read(m["packed_file"]),dtype=np.uint8),
                                  bitorder="little")[:m["eligible_weights"]]
                need(hashlib.sha256(raw.tobytes()).hexdigest()==m["mask_sha256"],"Mask packing")
            acc=result["accuracy_pct_by_trajectory_then_final_grid"]
            t,c=GRIDS
            need(len(acc)==4 and abs(acc[c][c]-acc["fp32"][c]-acc[t][t]+acc["fp32"][t]
                    -result["interaction_channel_minus_tensor_pp"])<1e-6,"Interaction")
        execute(Path(d),model,train,val,split,cfg)
        need(before==sha(path) and tensor_digest(model)==initial,"Resume failure")
    print("SELF-TEST PASS: split, 4 fits, 12 evaluations, paired batches, masks, checkpoints and archive reuse.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--workers",type=int,default=4)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true",help="Default. Forward and backward on a disposable copy, no optimizer step.")
    mode.add_argument("--run", action="store_true",help="Run in foreground and resume any matching completed fits.")
    mode.add_argument("--start", action="store_true",help="Launch --run detached on Linux. Prints a log path.")
    mode.add_argument("--self-test",action="store_true",help="Tiny CPU toy example only.")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.workers<0:
        parser.error("Choose a nonnegative number of data workers.")
    if args.start:
        import subprocess
        import shlex
        target=args.root.expanduser().resolve()
        need(os.name=="posix" and target.is_dir(),"Use --start on Linux from qp_exp.")
        cmd=[sys.executable,*(["-I"] if sys.flags.isolated else []),"-B","-u",str(Path(__file__).resolve()),"--run",
             "--workers",str(args.workers),"--root",str(target)]
        with tempfile.NamedTemporaryFile(dir=target,prefix="PQ_CROSS_",suffix=".log",delete=False) as f:
            task=subprocess.Popen(cmd,cwd=target,stdin=subprocess.DEVNULL,stdout=f,
                                  stderr=subprocess.STDOUT,start_new_session=True)
        print("Launched preflight. Training starts only after READY. PID",task.pid)
        print("Log:",f.name)
        print("tail -f "+shlex.quote(f.name))
        return
    print("Checking inputs. No download.", flush=True)
    import torchvision
    import torchvision.transforms as tf
    import PIL
    root = args.root.expanduser().resolve()
    from urllib.parse import urlparse
    weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
    filename=Path(urlparse(weights.url).path).name
    match=re.search(r"-([0-9a-f]{8,64})\.pth$",filename)
    need(match is not None,"No hash in the official V1 filename")
    checkpoint=Path(torch.hub.get_dir())/"checkpoints"/filename
    need(checkpoint.is_file(),f"Cached ImageNet V1 weights required: {checkpoint}. No downloads attempted.")
    weight_bytes=checkpoint.read_bytes()
    digest=hashlib.sha256(weight_bytes).hexdigest()
    need(digest.startswith(match.group(1)),"ImageNet V1 weight hash prefix mismatch")
    print("Verified cached weights",checkpoint,digest,flush=True)
    need(torch.cuda.is_available(), "CUDA unavailable in this Python. No CPU training.")
    device = torch.device("cuda")
    print("GPU",torch.cuda.get_device_name(), "PyTorch",torch.__version__,"vision",torchvision.__version__,"CUDA",torch.version.cuda, flush=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_rng(BASE_SEED)
    base=torchvision.models.mobilenet_v2(weights=None)
    base.load_state_dict(torch.load(io.BytesIO(weight_bytes),map_location="cpu",weights_only=True),strict=True)
    del weight_bytes
    base.classifier[1]=nn.Linear(base.last_channel,100)
    base=base.eval().to(device)
    data = root / "data"
    ds = torchvision.datasets.CIFAR100
    # Preserve CIFAR-10 normalization used in both archived CIFAR-100 scripts.
    common = [tf.Resize(224), tf.ToTensor(), tf.Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))]
    train_tf = tf.Compose([tf.RandomCrop(32, padding=4), tf.RandomHorizontalFlip()] + common)
    val_tf = tf.Compose(common)
    # Restrict torchvision checksum checks to train + class metadata. Keep
    # the standard dataset class picklable for multiprocessing DataLoaders.
    old_test_list=ds.test_list
    try:
        ds.test_list=[]
        raw=ds(str(data),train=True,transform=train_tf,download=False)
    finally:
        ds.test_list=old_test_list
    validation=copy.copy(raw)
    validation.transform=val_tf
    split=split_indices(raw.targets)
    train=torch.utils.data.Subset(raw,split["training"])
    val=torch.utils.data.Subset(validation,split["validation"])
    protocol={
        "role":"Exploratory validation only. Official test unused. No epoch selection.",
        "model":"mobilenetv2","dataset":"CIFAR100 official train only",
        "imagenet_initialization":"MobileNet_V2_Weights.IMAGENET1K_V1",
        "checkpoint":filename,"checkpoint_sha256":digest,"script_sha256":sha(Path(__file__)),
        "initial_state_sha256":tensor_digest(base),"pillow":PIL.__version__,
        "split_seed":SPLIT_SEED,"split_sha256":hashlib.sha256(canonical(split)).hexdigest(),
        "split":"450 train + 50 validation per class, NumPy default_rng permutation by class, sorted indices",
        "baseline_seed":BASE_SEED,"baseline_epochs":BASE_EPOCHS,"baseline_lr":BASE_LR,
        "baseline_schedule":"CosineAnnealingLR T_max=20, eta_min=0 after each epoch. Final epoch only.",
        "fine_seed":FINE_SEED,"fine_schedule":"constant",
        "dataset_sha256":{n:sha(data/ds.base_folder/n) for n in ("train","meta")},
        "weight_only_qdq": {"bits": BITS, "range": [-8, 7], "targets": ["Conv2d", "Linear"],
                            "per_tensor": "absmax/7 or skip if zero", "per_channel": "per output max(absmax,1e-8)/7"},
        "mask": "torch global L1, fixed during fine-tuning", "pruning_ratio": RATIO,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "optimizer": "Adam",
        "lr": LR, "weight_decay": WD, "workers": args.workers,
        "train_transform": str(train_tf), "validation_transform": str(val_tf),
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "deterministic": True, "tf32": False, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]
    }
    protocol.update(
        loss="mean negative log-softmax at target class",
        sampling="Fresh generator per fit. All training subset indices and first transformed image per batch hashed.",
        trajectories={"dense":"No pruning or fine-tuning","fp32":"FP32 start, FP32 mask",
                      "per_tensor":"Tensor QDQ start and mask","per_channel":"Channel QDQ start and mask"},
        evaluation="No final QDQ or independent final QDQ on a copy. BN buffers frozen. No recalibration.",
        contrast="D(r,g) = accuracy(r,g) minus accuracy(fp32,g) in pp. Interaction = D(C,C) minus D(T,T).")
    print("CIFAR-100 split:",len(train),len(val),flush=True)
    need(val[0][0].shape==(3,224,224),"Unexpected validation preprocessing")
    prepared=build(base)
    record_masks(prepared)
    seed_rng(0)
    probe=masked_copy(prepared[0]["per_channel"],prepared[1]["per_channel"]).train()
    x,y=next(iter(DataLoader(train,batch_size=BATCH_SIZE,shuffle=False,num_workers=0)))
    logits=probe(x.to(device))
    need(tuple(logits.shape)==(BATCH_SIZE,100),"Unexpected output shape")
    loss=classification_loss(logits,y.to(device))
    loss.backward()
    need(torch.isfinite(loss) and all(t.grad is not None and torch.isfinite(t.grad).all()
                                     for t in probe.parameters()),"Bad GPU gradients")
    remove_mask(probe,prepared[1]["per_channel"])
    del x,y,probe,loss,logits,prepared
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print("READY: CUDA batch 128 forward/backward passed. No optimizer step yet.",flush=True)
    if not args.run:
        print("Check only. No training results written.")
        return
    need(shutil.disk_usage(root).free > 128*1024**2, "Less than 128 MiB available for weights and output")
    execute(root,base,train,val,split,protocol)


if __name__=="__main__":
    main()
