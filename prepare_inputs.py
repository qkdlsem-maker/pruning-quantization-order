"""Check inputs for the MobileNetV2 cross-evaluation. Opt in to downloads."""

import argparse
import hashlib
from pathlib import Path
from urllib.parse import urlparse


# Full SHA-256 values recorded in the protocol of run 451c238fed3b53a0.
WEIGHTS = "mobilenet_v2-b0353104.pth"
EXPECTED = {
    "train": "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b",
    "meta": "a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9",
    WEIGHTS: "b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889",
}


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != EXPECTED[path.name]:
        raise SystemExit(f"SHA-256 mismatch for {path}. Check the file before retrying.")
    print(f"Verified {path.name}  {digest.hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="Same working directory as pq_int4_cross.py (default: current directory)")
    parser.add_argument("--download", action="store_true",
                        help="Allow TorchVision to download missing CIFAR-100 and ImageNet V1 inputs")
    args = parser.parse_args()

    import torch
    from torchvision.datasets import CIFAR100
    from torchvision.models import MobileNet_V2_Weights

    data = args.root.expanduser().resolve() / "data"
    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    if Path(urlparse(weights.url).path).name != WEIGHTS:
        raise SystemExit("Unexpected MobileNetV2 V1 checkpoint name. Check the TorchVision version.")
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS
    files = [data / CIFAR100.base_folder / name for name in ("train", "meta")]
    missing = []
    for path in [*files, checkpoint]:
        if path.is_file():
            verify(path)
        else:
            missing.append(path)
    if missing and not args.download:
        raise SystemExit("Missing inputs. Run with --download to fetch them.\n"
                         + "\n".join(map(str, missing)))
    if any(path in missing for path in files):
        # The upstream archive also contains the official test split.
        # The cross-evaluation only uses the official training split.
        CIFAR100(root=str(data), train=True, download=True)
        for path in files:
            verify(path)
    if checkpoint in missing:
        weights.get_state_dict(progress=True, check_hash=True, weights_only=True, map_location="cpu")
        verify(checkpoint)
    print("All three inputs match the reference protocol.")


if __name__ == "__main__":
    main()
