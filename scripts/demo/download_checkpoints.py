#!/usr/bin/env python3
"""Download GAE checkpoints from the Hugging Face Hub.

The official repository is selected by model size. ``scripts/demo/run_demo.sh``
calls this when ``ckpts/`` is empty.

Examples
--------
    python scripts/demo/download_checkpoints.py
    python scripts/demo/download_checkpoints.py --size 64 --out-dir ckpts
    python scripts/demo/download_checkpoints.py --list
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gae.hub import MODEL_REPOS, MANIFEST, download_weights, files_for, resolve_model_size  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Download GAE checkpoints from the Hugging Face Hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--repo",
        default=None,
        help="Hugging Face repo id (default: $GAE_HF_REPO or the official repo for --size).",
    )
    ap.add_argument(
        "--size",
        choices=("64", "128", "all"),
        default=None,
        help="Which GAE size to fetch (default: inferred from --repo, otherwise 64).",
    )
    ap.add_argument(
        "--subset",
        choices=("all", "codec", "flow"),
        default="all",
        help="Which group of files to fetch (default: all).",
    )
    ap.add_argument("--out-dir", default="ckpts", help="Destination directory.")
    ap.add_argument("--list", action="store_true", help="Print the manifest and exit.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.list:
        print(f"{'file':28s} {'subset':8s} {'size':6s} description")
        print("-" * 100)
        for name, (subset, size, desc) in MANIFEST.items():
            print(f"{name:28s} {subset:8s} {size:6s} {desc}")
        return 0

    try:
        size = resolve_model_size(args.repo, args.size)
        names = files_for(size, args.subset)
        repo = args.repo or os.environ.get("GAE_HF_REPO")
        print(f"repo   : {repo or MODEL_REPOS.get(size, ', '.join(MODEL_REPOS.values()))}")
        print(f"size   : {size}")
        print(f"subset : {args.subset} ({len(names)} file(s))")
        print(f"dest   : {Path(args.out_dir).resolve()}\n")
        paths = download_weights(
            args.repo, size=size, subset=args.subset, out_dir=args.out_dir
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    for name in names:
        print(f"  ok   {name:28s} -> {paths[name]}")
    print(f"\n[done] {len(names)} file(s) ready in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
