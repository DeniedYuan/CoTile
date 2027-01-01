"""Command-line interface for CoTile (`cotile info`, `cotile calibrate`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .container import read_container_index
from .planner import calibrate_device_gap_threshold


def main() -> None:
    parser = argparse.ArgumentParser(prog="cotile", description="CoTile lossless multi-channel cutout engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Inspect a .ctile (or legacy .aco) container or archive directory")
    p_info.add_argument("path", type=Path)

    p_cal = sub.add_parser("calibrate", help="Run mixed-gap cold-read calibration on a storage mount or sample file")
    p_cal.add_argument("--probe-target", "--probe-dir", dest="probe_target", type=Path, required=True,
                       help="Existing sample file (>=8 MiB) or directory on target storage")
    p_cal.add_argument("--region-mib", "--file-size-mib", dest="region_mib", type=int, default=128)
    p_cal.add_argument("--read-size-kib", type=int, default=16)
    p_cal.add_argument("--qd", type=int, default=16)
    p_cal.add_argument("--repeats", type=int, default=3)
    p_cal.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "info":
        p: Path = args.path
        if p.is_dir():
            man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            print(json.dumps({k: v for k, v in man.items() if k != "containers"}, indent=2))
            print(f"containers: {len(man['containers'])}")
        else:
            idx = read_container_index(p)
            print(json.dumps({
                "path": str(idx.path),
                "magic": idx.magic.decode("ascii", errors="replace").rstrip("\x00"),
                "version": idx.version,
                "shape": list(idx.shape),
                "tile_px": idx.tile_px,
                "grid": [idx.nb_y, idx.nb_x],
                "n_channels": idx.n_channels,
                "layout": idx.layout_name,
                "codecs": sorted({b.codec_name for b in idx.bands}),
                "dtypes": sorted({str(b.dtype) for b in idx.bands}),
                "file_bytes": idx.path.stat().st_size,
            }, indent=2))
    elif args.cmd == "calibrate":
        report = calibrate_device_gap_threshold(
            args.probe_target,
            qd=args.qd,
            repeats=args.repeats,
            region_mib=args.region_mib,
            read_size_kib=args.read_size_kib,
            out_json=args.out,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
