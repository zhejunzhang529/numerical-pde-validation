#!/usr/bin/env python3
"""Derive SC1 spectral and parallel-efficiency evidence from saved results."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SOLVERS=["cg","jacobi_pcg","line_pcg"]
LABELS={"cg":"CG","jacobi_pcg":"Jacobi-PCG","line_pcg":"line-PCG"}
COLORS={"cg":"#4477AA","jacobi_pcg":"#CC6677","line_pcg":"#228833"}


def epsilon_math_label(epsilon: float) -> str:
    """Format the plotted anisotropy parameter as a LaTeX power of ten."""
    exponent = int(round(np.log10(epsilon)))
    return rf"$\varepsilon=10^{{{exponent}}}$"

def eigenvalues(n: int, epsilon: float) -> tuple[np.ndarray,np.ndarray]:
    """Return unpreconditioned and line-preconditioned spectra for row-major A."""
    h=1.0/(n+1); r=np.arange(1,n+1); mu=4/h**2*np.sin(r*np.pi/(2*(n+1)))**2
    lam=(mu[:,None]+epsilon*mu[None,:]).ravel()
    theta=(mu[:,None]+epsilon*mu[None,:])/(mu[:,None]+2*epsilon/h**2)
    return lam,theta.ravel()


def saved_relative_residuals(proto: dict, n: int, epsilon: float, rhs: str) -> list[dict]:
    """Recover relative residual histories from saved callback diagnostics.

    The prototype stores absolute callback norms and the stopping threshold.
    For the saved ``atol=0`` configuration, ``threshold / rtol`` is the
    corresponding right-hand-side norm.  This derives the relative history
    without rerunning a solver and checks the reconstructed final value.
    """
    cfg = proto["config"]
    if float(cfg["atol"]) != 0.0:
        raise ValueError("This reconstruction requires the saved atol=0 configuration")
    rtol = float(cfg["rtol"])
    selected = [
        row for row in proto["wide_frequency"]["diagnostics"]
        if row["n"] == n and abs(float(row["epsilon"]) - epsilon) < 1e-15
        and row["rhs"] == rhs
    ]
    by_solver = {row["preconditioner"]: row for row in selected}
    missing = {"none", "jacobi", "line_x"} - set(by_solver)
    if missing:
        raise ValueError(f"Missing saved residual diagnostics: {sorted(missing)}")
    output = []
    for solver in ["none", "jacobi", "line_x"]:
        row = by_solver[solver]
        b_norm = float(row["stopping_threshold_l2"]) / rtol
        history = [float(value) / b_norm for value in row["residual_history_l2"]]
        reconstructed_final = float(row["true_residual_l2"]) / b_norm
        if not np.isclose(reconstructed_final, row["true_relative_residual_l2"], rtol=1e-10, atol=1e-15):
            raise ValueError(f"Saved relative residual check failed for {solver}")
        label = {"none": "CG", "jacobi": "Jacobi-PCG", "line_x": "line-PCG"}[solver]
        output.append({
            "solver": solver,
            "label": label,
            "n": n,
            "epsilon": epsilon,
            "rhs": rhs,
            "mode_count": row["mode_count"],
            "iterations": row["cg_iterations"],
            "true_relative_residual_final": row["true_relative_residual_l2"],
            "residual_history_relative_l2": history,
            "normalisation": "stopping_threshold_l2 / rtol, because saved atol=0",
        })
    return output

def main() -> None:
    """Write spectra, speedup/efficiency tables, and one saved-evidence figure."""
    root=Path(__file__).resolve().parents[1]; results=root/"results"; out=results/"final_figures"
    bench=json.loads((results/"openmp_benchmark.json").read_text())
    proto=json.loads((results/"prototype_results.json").read_text())
    rows=[]; spectra=[]
    for case in bench["cases"]:
        serial=next(run for run in case["runs"] if run["implementation"]=="serial_cpp")
        openmp={run["threads"]:run for run in case["runs"] if run["implementation"]=="openmp_cpp"}
        t1=openmp[1]
        for threads,run in sorted(openmp.items()):
            for solver in SOLVERS:
                ts=serial["benchmark"]["solvers"][solver]["median_total_seconds"]
                t1s=t1["benchmark"]["solvers"][solver]["median_total_seconds"]; tp=run["benchmark"]["solvers"][solver]["median_total_seconds"]
                rows.append({"n":case["n"],"epsilon":case["epsilon"],"solver":solver,"threads":threads,"total_seconds":tp,
                    "timing_sd_seconds":run["benchmark"]["solvers"][solver]["std_solve_seconds"],"iterations":run["benchmark"]["solvers"][solver]["iterations"],
                    "true_relative_residual":run["benchmark"]["solvers"][solver]["true_relative_residual"],
                    "serial_over_openmp_p":ts/tp,"S_p_openmp1_over_p":t1s/tp,"E_p":(t1s/tp)/threads,
                    "composite_gap_seconds":tp-t1s/threads})
        lam,theta=eigenvalues(case["n"],case["epsilon"])
        spectra.append({"n":case["n"],"epsilon":case["epsilon"],"lambda_min":float(lam.min()),"lambda_max":float(lam.max()),
                        "kappa_A":float(lam.max()/lam.min()),"theta_min":float(theta.min()),"theta_max":float(theta.max()),
                        "kappa_line":float(theta.max()/theta.min())})
    pd.DataFrame(rows).to_csv(results/"sc1_parallel_efficiency.csv",index=False)
    (results/"sc1_spectral_diagnostics.json").write_text(json.dumps({"source":"results/prototype_results.json and analytic row-major formula","spectra":spectra,
        "interpretation":"theta is the exact shared-basis spectrum of M^{-1}A; no new solver run was used"},indent=2)+"\n")
    fig,axes=plt.subplots(1,3,figsize=(12.2,3.5),constrained_layout=True)
    for eps,color in [(1e-2,"#4477AA"),(1e-4,"#CC6677")]:
        lam,theta=eigenvalues(256,eps); eps_label=epsilon_math_label(eps); axes[0].plot(np.sort(lam),label=rf"$A$, {eps_label}",color=color); axes[0].plot(np.sort(theta),linestyle="--",label=rf"$M^{{-1}}A$, {eps_label}",color=color)
    axes[0].set_yscale("log"); axes[0].set_xlabel("sorted eigenvalue index"); axes[0].set_ylabel("eigenvalue"); axes[0].set_title(r"Spectrum and line-PCG clustering ($n=256$)"); axes[0].set_xticks(np.linspace(0, 256 * 256 - 1, 5, dtype=int)); axes[0].legend(fontsize=7); axes[0].grid(alpha=.25)
    residual_rows=saved_relative_residuals(proto, 16, .01, "wide_discrete_rhs")
    residual_payload={
        "source":"results/prototype_results.json",
        "purpose":"derived residual comparison; no solver rerun",
        "configuration":{"n":16,"epsilon":.01,"rhs":"wide_discrete_rhs","mode_count":144},
        "normalisation":"absolute callback history divided by stopping_threshold_l2 / rtol; saved atol=0",
        "rows":residual_rows,
    }
    (out/"sc1_residual_comparison_data.json").write_text(json.dumps(residual_payload,indent=2)+"\n")
    csv_rows=[]
    for row in residual_rows:
        for iteration,value in enumerate(row["residual_history_relative_l2"],start=1):
            csv_rows.append({"solver":row["label"],"n":row["n"],"epsilon":row["epsilon"],"rhs":row["rhs"],"iteration":iteration,"relative_residual_l2":value})
    pd.DataFrame(csv_rows).to_csv(out/"sc1_residual_comparison.csv",index=False)
    for row,color in zip(residual_rows,[COLORS["cg"],COLORS["jacobi_pcg"],COLORS["line_pcg"]]):
        axes[1].semilogy(np.arange(1,len(row["residual_history_relative_l2"])+1),row["residual_history_relative_l2"],label=row["label"],color=color)
    axes[1].set_xlabel("CG iteration"); axes[1].set_ylabel(r"$||b-Ax_k||_2/||b||_2$"); axes[1].set_title(r"Saved residuals: $n=16$, $\varepsilon=10^{-2}$"); axes[1].grid(alpha=.25); axes[1].legend(fontsize=7)
    n256=[r for r in rows if r["n"]==256 and abs(r["epsilon"]-.01)<1e-12]
    for solver in SOLVERS:
        q=[r for r in n256 if r["solver"]==solver]; q.sort(key=lambda x:x["threads"])
        axes[2].errorbar([r["threads"] for r in q],[r["total_seconds"] for r in q],yerr=[r["timing_sd_seconds"] for r in q],marker="o",label=LABELS[solver],color=COLORS[solver],capsize=2)
    axes[2].set_xlabel("OpenMP threads"); axes[2].set_ylabel("total time (s)"); axes[2].set_title(r"$n=256$, $\varepsilon=10^{-2}$"); axes[2].grid(alpha=.25); axes[2].legend(fontsize=8)
    fig.savefig(out/"sc1_closeout_spectrum_efficiency.svg",bbox_inches="tight"); fig.savefig(out/"sc1_closeout_spectrum_efficiency.png",dpi=180,bbox_inches="tight"); plt.close(fig)
    print(json.dumps({"efficiency_rows":len(rows),"spectrum_rows":len(spectra),"residual_rows":len(residual_rows),"figure":"results/final_figures/sc1_closeout_spectrum_efficiency.svg"},indent=2))
if __name__=="__main__":
    main()

