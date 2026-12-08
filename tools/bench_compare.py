#!/usr/bin/env python3
"""Summarize and compare criterion benchmark results (used by .github/workflows/bench-x86_64.yml).

  collect --baseline NAME --out FILE [--criterion-dir DIR] [--label TEXT]
      Read target/criterion/*/NAME/{benchmark,estimates}.json and write a compact JSON summary
      (median ns per benchmark, plus CPU model, rustc version and label).

  compare BASE.json HEAD.json [--threshold PCT]
      Print a Markdown table comparing medians. Changes beyond +/-threshold are flagged.
      Exits 0 regardless: CI runners are noisy, so the report is informational.
"""
import argparse
import glob
import json
import os
import platform
import subprocess
import sys


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or "unknown"


def cpu_flags():
    """Report the CPU features that select the x86_64 field backend path."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    return sorted(flags & {"bmi2", "adx"})
    except OSError:
        pass
    return []


def rustc_version():
    try:
        return subprocess.run(["rustc", "--version"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def collect(args):
    results = {}
    pattern = os.path.join(args.criterion_dir, "*", args.baseline, "benchmark.json")
    for bench_file in sorted(glob.glob(pattern)):
        with open(bench_file) as f:
            name = json.load(f)["full_id"]
        with open(os.path.join(os.path.dirname(bench_file), "estimates.json")) as f:
            est = json.load(f)
        results[name] = {
            "median_ns": est["median"]["point_estimate"],
            "mad_ns": est["median_abs_dev"]["point_estimate"],
        }
    if not results:
        sys.exit(f"no criterion results found for baseline {args.baseline!r} in {args.criterion_dir}")
    summary = {
        "label": args.label,
        "cpu": cpu_model(),
        "cpu_flags": cpu_flags(),
        "rustc": rustc_version(),
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    print(f"wrote {len(results)} results to {args.out}")


def fmt_time(ns):
    return f"{ns / 1000:.2f} µs" if ns >= 1000 else f"{ns:.0f} ns"


def compare(args):
    with open(args.base) as f:
        base = json.load(f)
    with open(args.head) as f:
        head = json.load(f)
    out = ["## x86_64 benchmark comparison", ""]
    out.append("| | base | head |")
    out.append("|---|---|---|")
    out.append(f"| build | {base.get('label', '')} | {head.get('label', '')} |")
    out.append(f"| CPU | {base['cpu']} | {head['cpu']} |")
    out.append(f"| BMI2/ADX | {', '.join(base.get('cpu_flags', [])) or 'no'} | "
               f"{', '.join(head.get('cpu_flags', [])) or 'no'} |")
    out.append(f"| rustc | {base['rustc']} | {head['rustc']} |")
    out.append("")
    if base["cpu"] != head["cpu"] or base.get("cpu_flags") != head.get("cpu_flags"):
        out.append("> [!WARNING]")
        out.append("> The base and head results came from different CPU models, so the comparison "
                   "below mostly reflects hardware differences, not code changes.")
        out.append("")
    out.append("| benchmark | base | head | change |")
    out.append("|---|---:|---:|---:|")
    regressions = improvements = 0
    names = sorted(set(base["results"]) | set(head["results"]))
    for name in names:
        b = base["results"].get(name)
        h = head["results"].get(name)
        if b is None or h is None:
            out.append(f"| {name} | {fmt_time(b['median_ns']) if b else '—'} | "
                       f"{fmt_time(h['median_ns']) if h else '—'} | new/removed |")
            continue
        pct = (h["median_ns"] / b["median_ns"] - 1.0) * 100.0
        mark = ""
        if pct > args.threshold:
            mark = " 🔴"
            regressions += 1
        elif pct < -args.threshold:
            mark = " 🟢"
            improvements += 1
        out.append(f"| {name} | {fmt_time(b['median_ns'])} | {fmt_time(h['median_ns'])} | "
                   f"{pct:+.1f}%{mark} |")
    out.append("")
    out.append(f"Median time per operation; 🔴/🟢 mark changes beyond ±{args.threshold:g}%. "
               f"{regressions} slower, {improvements} faster. Shared CI runners are noisy, so "
               "confirm regressions locally before acting on them.")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--baseline", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--criterion-dir", default="target/criterion")
    c.add_argument("--label", default="")
    c.set_defaults(func=collect)
    p = sub.add_parser("compare")
    p.add_argument("base")
    p.add_argument("head")
    p.add_argument("--threshold", type=float, default=5.0)
    p.set_defaults(func=compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
