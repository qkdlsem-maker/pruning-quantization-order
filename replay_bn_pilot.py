#!/usr/bin/env python3
"""Rebuild the exploratory 2027/2028 pilot using local CUDA inputs and fresh fits.

Run beside pq_bn_repeat.py, pq_int4_cross.py and pq_cross_bn.py. The default
performs preflight checks. Use --run to train and evaluate one seed pair.
"""
import argparse
from pathlib import Path

import pq_bn_repeat as runner


PAIR = (2027, 2028)


def replay(root, sources, context, factory, plan):
    # Use the original split and calibration panel. Keep the pilot separate
    # from all repeat runs and never call the three-seed averaging routine.
    plan = dict(
        plan,
        pairs=[list(PAIR)],
        design="Exploratory single-pair BN pilot replay",
        reporting="One baseline and one fine-tuning seed. Descriptive only. No pooling.",
        pilot_excluded=False,
    )
    folder = root / "pq_bn_pilot_runs" / runner.sha(runner.cross.canonical(plan))[:16]
    folder.mkdir(parents=True, exist_ok=True)
    with runner.cross.single_writer(folder):
        runner.cross.keep_file(folder / "plan.json", runner.cross.canonical(plan))
        initial = factory(PAIR[0])
        files, report = runner.run_pair(folder, context, initial, plan, PAIR, sources)
        runner.cross.keep_file(folder / "pilot_results.csv", files["bn/results.csv"])
        runner.cross.keep_file(folder / "pilot_contrasts.json", files["contrasts.json"])
    print("PILOT COMPLETE", report["source_run"], flush=True)
    print("RESULTS", folder / "pilot_results.csv", flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Default. CUDA preflight only.")
    mode.add_argument("--run", action="store_true", help="Run the pilot in the foreground.")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error("Choose an existing root directory with the CIFAR-100 training data.")
    runner.PAIRS = (PAIR,)
    sources = runner.load_sources()
    sources["replay_bn_pilot.py"] = Path(__file__).read_bytes()
    context, factory, plan = runner.prepare(root, sources)
    if args.run:
        runner.torch.cuda.empty_cache()
        replay(root, sources, context, factory, plan)
    else:
        print("Pilot preflight complete. No fitting or output files.")


if __name__ == "__main__":
    main()
