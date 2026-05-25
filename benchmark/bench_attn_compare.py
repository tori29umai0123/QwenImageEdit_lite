from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str((Path(__file__).resolve().parents[1] / "src")))

from qwen_image_edit_lite.backend import scale_size_to_megapixels


DEFAULT_MODES = ("torch", "sdpa", "xformers", "flash")
SUMMARY_RE = re.compile(
    r"avg_encode=([\d.]+)s\s+avg_sample=([\d.]+)s\s+avg_decode=([\d.]+)s\s+avg_total=([\d.]+)s"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run bench_attn_inference for each attention mode and summarize results."
    )
    parser.add_argument("--image", required=True, help="Input image path used for the benchmark.")
    parser.add_argument("--preset", default="TextErase", help="Preset name from config.ini.")
    parser.add_argument("--runs", type=int, default=3, help="Measured runs per mode (averaged).")
    parser.add_argument("--warmup-runs", type=int, default=1, help="Warmup runs per mode (excluded).")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        choices=DEFAULT_MODES,
        help="Attention modes to benchmark.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--cfg", type=float, default=None)
    parser.add_argument("--width", type=int, default=None, help="Override latent width.")
    parser.add_argument("--height", type=int, default=None, help="Override latent height.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    image_path = Path(args.image).expanduser().resolve()
    if not image_path.exists():
        raise SystemExit(f"image not found: {image_path}")

    if args.width is not None and args.height is not None:
        width, height = args.width, args.height
        with Image.open(image_path) as image:
            w0, h0 = image.size
    else:
        with Image.open(image_path) as image:
            w0, h0 = image.size
        width, height = scale_size_to_megapixels(w0, h0)

    bench_script = Path(__file__).parent / "bench_attn_inference.py"

    print("=" * 72)
    print(f" Lite attention benchmark")
    print("=" * 72)
    print(f" image    : {image_path}  ({w0}x{h0} -> {width}x{height})")
    print(f" preset   : {args.preset}")
    print(f" warmup   : {args.warmup_runs}    runs(avg over): {args.runs}")
    print(f" modes    : {', '.join(args.modes)}")
    print()

    results: dict[str, dict[str, float] | str] = {}
    for mode in args.modes:
        print(f"--- mode={mode} ---")
        cmd = [
            sys.executable,
            str(bench_script),
            "--mode", mode,
            "--image", str(image_path),
            "--preset", args.preset,
            "--width", str(width),
            "--height", str(height),
            "--warmup-runs", str(args.warmup_runs),
            "--runs", str(args.runs),
            "--seed", str(args.seed),
        ]
        if args.steps is not None:
            cmd += ["--steps", str(args.steps)]
        if args.cfg is not None:
            cmd += ["--cfg", str(args.cfg)]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        except FileNotFoundError as exc:
            print(f"  failed to launch: {exc}")
            results[mode] = "launch error"
            print()
            continue

        out = proc.stdout or ""
        err = proc.stderr or ""
        for line in out.splitlines():
            print(f"  {line}")

        if proc.returncode != 0:
            print(f"  exit code {proc.returncode}")
            if err.strip():
                tail = "\n".join(err.strip().splitlines()[-12:])
                print(f"  stderr tail:\n{tail}")
            results[mode] = f"exit={proc.returncode}"
            print()
            continue

        match = None
        for line in out.splitlines()[::-1]:
            match = SUMMARY_RE.search(line)
            if match:
                break
        if match:
            results[mode] = {
                "encode": float(match.group(1)),
                "sample": float(match.group(2)),
                "decode": float(match.group(3)),
                "total": float(match.group(4)),
            }
        else:
            results[mode] = "no summary line"
        print()

    print("=" * 72)
    print(" Summary")
    print("=" * 72)
    header = f"{'mode':<10}{'encode (s)':>14}{'sample (s)':>14}{'decode (s)':>14}{'total (s)':>14}"
    print(header)
    print("-" * len(header))
    ranked = []
    for mode in args.modes:
        result = results.get(mode)
        if isinstance(result, dict):
            ranked.append((mode, result))
        else:
            print(f"{mode:<10}  {result}")
    ranked.sort(key=lambda item: item[1]["total"])
    for mode, result in ranked:
        print(
            f"{mode:<10}{result['encode']:>14.3f}{result['sample']:>14.3f}{result['decode']:>14.3f}{result['total']:>14.3f}"
        )

    if ranked:
        best_mode, best = ranked[0]
        print()
        print(f"Recommended attn_mode = {best_mode}  (avg_total={best['total']:.3f}s)")
        if len(ranked) > 1:
            second_mode, second = ranked[1]
            speedup = (second["total"] - best["total"]) / second["total"] * 100.0
            print(f"  ({speedup:.1f}% faster than next best '{second_mode}' @ {second['total']:.3f}s)")


if __name__ == "__main__":
    main()
