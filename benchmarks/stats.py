"""
Statistical & Reproducibility Utilities for Paired Agent Harness Benchmarks (stdlib only).

Implements:
  - `compute_frozen_src_sha256`: deterministic SHA-256 digest over `src/adk_persistent_harness/**/*.py`
  - `wilson_interval`: 95% Wilson score confidence interval for binomial proportions
  - `mcnemar_exact_p`: exact two-sided McNemar test p-value on discordant paired outcomes
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
from math import comb, sqrt
from pathlib import Path
from typing import Sequence

Z_95 = 1.959963984540054


def compute_frozen_src_sha256(src_root: Path) -> dict[str, str | int]:
    hasher = hashlib.sha256()
    py_files = sorted(
        p
        for p in src_root.rglob("*.py")
        if "__pycache__" not in p.parts
        and ".SynologyWorkingDirectory" not in p.parts
        and "SynologyDrive" not in p.parts
    )
    for fp in py_files:
        rel = fp.relative_to(src_root).as_posix()
        normalized = fp.read_bytes().replace(b"\r\n", b"\n")
        hasher.update(f"{rel}:{len(normalized)}\n".encode("utf-8"))
        hasher.update(normalized)
    return {
        "sha256": hasher.hexdigest(),
        "file_count": len(py_files),
    }


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    if successes < 0 or successes > n:
        raise ValueError(f"successes={successes} must be within [0, n={n}]")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def mcnemar_exact_p(wins_x_over_y: int, wins_y_over_x: int) -> float:
    if wins_x_over_y < 0 or wins_y_over_x < 0:
        raise ValueError("Discordant counts must be non-negative.")
    n = wins_x_over_y + wins_y_over_x
    if n == 0:
        return 1.0
    k = min(wins_x_over_y, wins_y_over_x)
    tail = Fraction(sum(comb(n, i) for i in range(k + 1)), 2**n)
    return round(float(min(Fraction(1), 2 * tail)), 6)


def summarize_paired_arms(
    *,
    arm_a_name: str,
    arm_b_name: str,
    item_ids: Sequence[str],
    scores_a: Sequence[int],
    scores_b: Sequence[int],
) -> dict[str, object]:
    n = len(item_ids)
    if len(scores_a) != n or len(scores_b) != n:
        raise ValueError("Paired score arrays must have equal length.")
    succ_a = sum(1 for s in scores_a if s == 1)
    succ_b = sum(1 for s in scores_b if s == 1)
    ci_a = wilson_interval(succ_a, n)
    ci_b = wilson_interval(succ_b, n)

    b_wins: list[str] = []
    b_losses: list[str] = []
    both_pass = 0
    both_fail = 0
    for item_id, sa, sb in zip(item_ids, scores_a, scores_b):
        if sb == 1 and sa == 0:
            b_wins.append(item_id)
        elif sb == 0 and sa == 1:
            b_losses.append(item_id)
        elif sa == 1 and sb == 1:
            both_pass += 1
        else:
            both_fail += 1

    acc_a = round((succ_a / n) * 100.0, 2) if n else 0.0
    acc_b = round((succ_b / n) * 100.0, 2) if n else 0.0
    return {
        "n": n,
        arm_a_name: {
            "passed": succ_a,
            "accuracy_pct": acc_a,
            "wilson_95_ci_pct": [round(ci_a[0] * 100.0, 2), round(ci_a[1] * 100.0, 2)],
        },
        arm_b_name: {
            "passed": succ_b,
            "accuracy_pct": acc_b,
            "wilson_95_ci_pct": [round(ci_b[0] * 100.0, 2), round(ci_b[1] * 100.0, 2)],
        },
        "delta_accuracy_pp": round(acc_b - acc_a, 2),
        "mcnemar_exact_p": mcnemar_exact_p(len(b_wins), len(b_losses)),
        "harness_wins_count": len(b_wins),
        "harness_losses_count": len(b_losses),
        "both_pass_count": both_pass,
        "both_fail_count": both_fail,
        "harness_win_ids": b_wins,
        "harness_loss_ids": b_losses,
    }
