# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Compare paired base/head sweeps of the same route capture."""

import argparse
import json
import math
import os
import runpy
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path)
comparison = parser.add_mutually_exclusive_group()
comparison.add_argument(
    "--baseline-commit", help="merge-base SHA used for the profiled baseline wheel"
)
comparison.add_argument(
    "--head-vs-deepep", action="store_true", help="compare two backends from the same wheel"
)
args = parser.parse_args()
out = args.out
compatibility = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / ".github/scripts/rtc_grouped_gemm_gate.py")
)
baseline = (
    compatibility["load_baseline_metadata"](out, args.baseline_commit)
    if args.baseline_commit
    else None
)
standard_arms = ["head", "deepep"] if args.head_vs_deepep else ["base", "head", "deepep"]
failed = False
charts = []
columns = ["Case", "EP", "Stage"]
titles = {"base": "MegaMoE baseline", "head": "MegaMoE PR", "deepep": "DeepEP + TE RTC GroupGEMM"}
if baseline and baseline["status"] == "patched":
    titles["base"] += " (patched base)"
columns.extend(titles[arm] + " (ms)" for arm in standard_arms)
if "base" in standard_arms:
    columns.append("Baseline / PR")
columns.append("DeepEP / PR")
summary = ["| " + " | ".join(columns) + " |", "|---|---:|---|" + "---:|" * (len(columns) - 3)]
situ_summary = []
k3_routes = None
for line in (out / "cases.txt").read_text().splitlines():
    name, world_text, tag, *mode = line.split()
    world = int(world_text)
    k3 = tag == "kimi-k3-ep8-random-8192-s73"
    if k3 != bool(mode) or (
        k3
        and (
            world != 8
            or mode not in (["swiglu", "base"], ["situglu", "base"], ["situglu", "arithmetic"])
        )
    ):
        raise ValueError(f"Unknown replay mode for {name}")
    reference = mode[1] if k3 else "base"
    arithmetic = reference == "arithmetic"
    arms = ["arithmetic", "head", "deepep"] if arithmetic else standard_arms
    labels_by_arm = (
        {**titles, "arithmetic": "SiTU arithmetic (PR)", "head": "SiTU lookup (PR)"}
        if arithmetic
        else titles
    )
    ratios = []
    runs = []
    for sweep in (0, 1):
        sweep_runs = {
            arm: json.loads((out / arm / f"{name}-{sweep}.json").read_text()) for arm in arms
        }
        head = sweep_runs["head"]
        for run in sweep_runs.values():
            if run["tag"] != tag or run["world"] != world or run["backward"] != head["backward"]:
                raise ValueError("incompatible performance reports")
            if not run["relative_l2"] < 0.012 or not all(
                math.isfinite(v) and v > 0
                for k, v in run["median_ms"].items()
                if k != "backward" or run["backward"]
            ):
                raise ValueError(f"invalid EP{world} replay result")
        for arm, run in sweep_runs.items():
            if run["backend"] != ("deepep" if arm == "deepep" else "megamoe"):
                raise ValueError(f"{name} {arm}: incompatible replay backend")
            if run.get("rows_per_global_expert") != head.get("rows_per_global_expert"):
                raise ValueError(f"{name} {arm}: different expert loads")
            if k3:
                loads = run["rows_per_global_expert"]
                routes = (run["route_sha256"], loads)
                if k3_routes is None:
                    k3_routes = routes
                if (
                    run["activation"] != mode[0]
                    or (arm != "base" and run["lut"] != (mode[0] == "situglu" and arm == "head"))
                    or (arm in ("head", "arithmetic") and run["autograd_node"] != "_TrainBackward")
                    or (arm == "deepep" and run["autograd_node"] != "DeepTrainingBackward")
                    or not run["backward"]
                    or len(loads) != 896
                    or sum(loads) != world * 8192 * 16
                    or routes != k3_routes
                ):
                    raise ValueError(f"{name} {arm}: inconsistent K3 EP8 replay")
        runs.append(sweep_runs)
        if reference in sweep_runs:
            ratios.append(head["median_ms"]["total"] / sweep_runs[reference]["median_ms"]["total"])
    if ratios:
        ratio = statistics.median(ratios)
        print(f"{name} (EP{world}) head/{reference} step latency: {ratio:.3f}x (sweeps: {ratios})")
        failed |= ratio > 1.05
    if arithmetic and not situ_summary:
        situ_summary = [
            "",
            "#### Kimi K3 · BF16 SiTU-GLU · EP8",
            "",
            (
                "8,192 tokens per rank, 896 experts, top-16, H=3,584, I=3,072, random seed 73. The"
                " main table compares both wheels and DeepEP on K3 with SwiGLU. SiTU uses the PR"
                " wheel for all three paths, with the same routes and weights. Arithmetic disables"
                " the FC1 lookup. All paths are checked against PyTorch autograd."
            ),
            "",
            (
                "| Case | EP | Stage | Arithmetic (ms) | MegaMoE PR lookup (ms) | "
                "DeepEP + TE RTC GroupGEMM (ms) | Arithmetic / PR | DeepEP / PR |"
            ),
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    for stage in ("forward", "backward", "total"):
        if stage == "backward" and not head["backward"]:
            continue
        times = {arm: statistics.median(s[arm]["median_ms"][stage] for s in runs) for arm in arms}
        values = " | ".join(f"{v:.3f}" for v in times.values())
        if reference in times:
            values += f" | {times[reference]/times['head']:.3f}×"
        table = situ_summary if arithmetic else summary
        table.append(
            f"| {name} | {world} | {stage} | {values} | {times['deepep']/times['head']:.3f}× |"
        )
    labels = ("Forward L1", "Forward L2", "Dgrad L2", "Dgrad L1", "Wgrad L2", "Wgrad L1")
    keys = ("fwd_l1", "fwd_l2", "dgrad_l2", "dgrad_l1", "wgrad_l2", "wgrad_l1")
    profiles = {
        arm: runs[0][arm]["kernel_profile"] for arm in arms if "kernel_profile" in runs[0][arm]
    }
    required = arms if args.baseline_commit or k3 else ("head", "deepep")
    if any(arm not in profiles for arm in required):
        raise ValueError(f"{name}: missing stage profile for a required arm")
    if any((p["layers_per_step"], p["steps"]) != (4, 3) for p in profiles.values()):
        raise ValueError("incompatible kernel profiles")
    deepep = runs[0]["deepep"]
    expert_rows = deepep.get("rows_per_global_expert")
    if expert_rows is None or any(expert_rows):
        for key in keys if deepep["backward"] else keys[:2]:
            names = profiles["deepep"]["kernels"][key]
            if any(n.startswith("nvte_mega_moe_") for n in names) or not any(
                n.startswith("nvte_grouped_gemm3_") for n in names
            ):
                raise ValueError(f"{name} DeepEP {key}: expected TE RTC GroupGEMM, got {names}")
    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    charts.extend(
        [
            "",
            f"#### {name} · EP{world}",
            "",
            "| Kernel stage | "
            + " | ".join(labels_by_arm[arm] + " (ms)" for arm in profiles)
            + " |",
            "|---|" + "---:|" * len(profiles),
        ]
    )
    stage_columns = []
    colors = {
        "base": "slategray",
        "head": "steelblue",
        "deepep": "darkorange",
        "arithmetic": "slategray",
    }
    spacing = 0.82 / len(profiles)
    for index, (arm, profile) in enumerate(profiles.items()):
        column = []
        joint_fc2 = "nvte_mega_moe_dgrad_wgrad_pull" in profile["kernels"]["dgrad_l2"]
        for row, key in enumerate(keys):
            names = profile["kernels"][key]
            has_gemm = any(
                n.startswith(("nvte_mega_moe_", "nvte_grouped_gemm")) and "bulk_" not in n
                for n in names
            )
            has_comm = (
                arm != "deepep"
                or row >= 4
                or any(("dispatch" if row in (0, 2) else "combine") in n for n in names)
            )
            value = profile["mean_ms"][key]
            y = row + (index - (len(profiles) - 1) / 2) * spacing
            if has_gemm and has_comm and math.isfinite(value) and value > 0:
                bar = ax.barh(
                    y,
                    value,
                    height=spacing * 0.92,
                    color=colors[arm],
                )
                ax.bar_label(bar, fmt="%.2f", padding=3, fontsize=8)
                column.append(f"{value:.3f}")
            elif joint_fc2 and key == "wgrad_l2":
                ax.text(0, y, "in Dgrad L2", va="center", fontsize=8)
                column.append("included in Dgrad L2")
            else:
                if k3 or (world == 16 and arm != "base"):
                    raise ValueError(
                        f"{name} {arm} {key}: missing measurable kernel stage: {names}"
                    )
                ax.text(0, y, "N/A", va="center", fontsize=8)
                column.append("N/A")
        stage_columns.append(column)
    for values in zip(labels, *stage_columns):
        charts.append("| " + " | ".join(values) + " |")
    axis_label = "Mean kernel time per step (ms, four replays of the same layer)"
    if world == 16 and args.baseline_commit:
        paths = runs[0]["base"]["rank_paths"]
        if sorted(p["rank"] for p in paths) != list(range(world)):
            raise ValueError(f"{name}: incomplete EP16 baseline path evidence")
        counts = [
            sum(bool(p[phase]["collectives"]) for p in paths) for phase in ("forward", "backward")
        ]
        charts += [
            "",
            (
                f"Baseline all-to-all observed on {counts[0]}/{world} forward ranks and "
                f"{counts[1]}/{world} backward ranks. Total latency includes these collectives."
            ),
        ]
        if any(counts):
            axis_label += (
                "\nBaseline all-to-all is measured in whole-layer latency and excluded from these"
                " bars."
            )
    deep_ops = (
        "dispatch + FC1",
        "FC2 + combine",
        "dispatch + FC2 dgrad",
        "FC1 dgrad + combine",
        "FC2 wgrad",
        "FC1 wgrad",
    )
    ax.set_yticks(range(len(labels)), [f"{label}\n{op}" for label, op in zip(labels, deep_ops)])
    ax.invert_yaxis()
    ax.margins(x=0.17)
    ax.set_xlabel(axis_label)
    fig.suptitle(f"{name}  ·  EP{world}")
    ax.legend(
        handles=[Patch(color=colors[arm], label=labels_by_arm[arm]) for arm in profiles],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=len(profiles),
        frameon=False,
    )
    fig.savefig(out / f"stages-{name}.png", dpi=150)
    plt.close(fig)
summary.extend(
    [
        "",
        (
            "Stage timings sum selected device kernels over four replays of the same "
            "captured layer, take the maximum rank per stage, then average three profiled steps. "
            "DeepEP uses TE RTC GroupGEMM for forward (TN), dgrad (NN) and wgrad (NT). "
            "Its times include dispatch with forward L1 / dgrad L2 and combine with forward L2 / "
            "dgrad L1. MegaMoE uses the executed GEMMs (pull/scatter when available) and any "
            "explicit bulk payload kernels. Separate layout, activation, recompute, collectives "
            "outside these kernels and local reductions are excluded. N/A indicates a missing "
            "kernel match. Whole-step timings above measure one unprofiled layer."
        ),
    ]
)
if args.baseline_commit:
    summary.extend(
        [
            "",
            (
                f"MegaMoE baseline uses merge-base `{args.baseline_commit}`. "
                "Ratios divide the named reference latency by the PR latency."
            ),
            compatibility["baseline_description"](baseline),
        ]
    )
report = "\n".join(summary + situ_summary + charts) + "\n"
print(report)
(out / "comparison.md").write_text(report)
sys.exit(int(failed and os.getenv("MEGA_MOE_CI_POLICY", "enforced") != "advisory"))
