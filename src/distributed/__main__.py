"""Run from the repository root with python -m src.distributed."""
import argparse
from pathlib import Path

from .inference import pack
from .launch import launch
from .summary import summarize


def main():
    parser = argparse.ArgumentParser(description="SO-3 CPU inference, verification and paired performance")
    subs = parser.add_subparsers(dest="cmd", required=True)
    build = subs.add_parser("pack", help="Build the label-free validation job")
    build.add_argument("--data", required=True, type=Path)
    build.add_argument("--weights", required=True, type=Path)
    build.add_argument("--out", required=True, type=Path)
    for mode, desc in [("local", "Single host"), ("pair", "Loopback Gloo"),
                       ("cluster", "Two distinct Gloo hosts")]:
        p = subs.add_parser(mode, help=desc)
        p.add_argument("--job", required=True, type=Path)
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--full", action="store_true", help="Four workloads and eight repetitions")
    report = subs.add_parser("collect", help="Combine the two trial receipts")
    report.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.cmd == "pack":
        pack(args.data, args.weights, args.out)
        return
    if args.cmd != "collect":
        launch(args.job, args.out, args.cmd, args.full)
    if args.cmd != "cluster":
        summarize(args.out)


if __name__ == "__main__":
    main()
