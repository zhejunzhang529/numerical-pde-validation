#!/usr/bin/env python3
"""Plot the saved V2 residual-gap diagnostic near the candidate exit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/sc1_residual_gap_diagnostic/failure_case/v2_diagnostic.json")
    parser.add_argument("--output-prefix", default="results/sc1_residual_gap_diagnostic/figures/residual_convergence_failure_case")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / args.input).read_text())
    result = data["solvers"]["cg"]["timed_results"][0]["result"]
    history = result["residual_history"]
    iterations = [item["iteration"] for item in history]
    recursive = [item["recursive_relative_residual"] for item in history]
    true_points = [(item["iteration"], item["true_relative_residual"])
                   for item in history if item["true_relative_residual"] is not None]
    threshold = history[0]["stopping_threshold_l2"] / (history[0]["recursive_norm"] / history[0]["recursive_relative_residual"])
    first = result["first_candidate_iteration"]
    accepted = result["accepted_iteration"]
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.semilogy(iterations, recursive, color="#315f8c", lw=1.25, label=r"recursive $\|r_k\|_2/\|b\|_2$")
    ax.semilogy([x for x, _ in true_points], [y for _, y in true_points], "o", ms=3.8,
                color="#c45b3c", label=r"recomputed true $\|b-Ax_k\|_2/\|b\|_2$")
    ax.axhline(1e-10, color="#555555", ls="--", lw=1.0, label=r"relative threshold $10^{-10}$")
    ax.axvline(first, color="#c45b3c", ls=":", lw=1.0)
    ax.axvline(accepted, color="#315f8c", ls=":", lw=1.0)
    ax.annotate(f"candidate {first}", (first, 1e-10), xytext=(-44, 18), textcoords="offset points", fontsize=8)
    ax.annotate(f"accepted {accepted}", (accepted, 1e-10), xytext=(5, 24), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Relative residual")
    ax.set_title(r"Residual-gap diagnostic: $n=512$, $\varepsilon=0.1$, CG")
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    output = root / args.output_prefix
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".svg"))
    fig.savefig(output.with_suffix(".png"), dpi=180)
    plt.close(fig)
    print(json.dumps({"output_svg": str(output.with_suffix('.svg').relative_to(root)),
                      "output_png": str(output.with_suffix('.png').relative_to(root)),
                      "threshold": 1e-10, "first_candidate": first, "accepted": accepted}, indent=2))


if __name__ == "__main__":
    main()
