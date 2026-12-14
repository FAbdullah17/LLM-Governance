#!/usr/bin/env python3
"""Export LaTeX tables and standalone publication figures from analysis artifacts."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import polars as pl
from src.utils import configure_matplotlib
configure_matplotlib()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.utils import atomic_write_text


def latex_escape(value):
    mapping = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#",
               "$": r"\$", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(mapping.get(char, char) for char in str(value))


def write_latex(frame, columns, destination, synthetic):
    lines = ["% SYNTHETIC OFFLINE CHECK — not research results" if synthetic else "% Held-out experiment results",
             "\\begin{tabular}{" + "l" * len(columns) + "}", "\\hline",
             " & ".join(latex_escape(c) for c in columns) + r" \\", r"\hline"]
    for row in frame.select(columns).to_dicts():
        cells = []
        for value in row.values():
            cells.append("--" if value is None else f"{value:.3f}" if isinstance(value, float) else latex_escape(value))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    atomic_write_text(destination, "\n".join(lines) + "\n")


def generate(results_dir, figures_dir):
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    metrics = pl.read_csv(results_dir / "metrics_summary.csv")
    routing = pl.read_csv(results_dir / "routing_summary.csv", infer_schema_length=None)
    synthetic_flags = set(metrics["synthetic"].to_list()) | set(routing["synthetic"].to_list())
    if len(synthetic_flags) != 1:
        raise ValueError("Cannot combine synthetic and real artifacts")
    synthetic = next(iter(synthetic_flags))
    write_latex(metrics, ["model_id", "action_accuracy", "macro_f1", "semantic_invariance_rate", "robust_cluster_accuracy"],
                results_dir / "metrics_summary.tex", synthetic)
    primary = routing.filter(pl.col("strategy").is_in(["single_pass", "majority_vote", "confidence", "SDI_equal_weight_k5", "random_matched_coverage"]))
    write_latex(primary, ["model_id", "strategy", "coverage", "accepted_error_rate", "accepted_severe_error_rate"],
                results_dir / "routing_summary.tex", synthetic)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.bar(metrics["model_id"].to_list(), metrics["action_accuracy"].to_list())
    ax.set(ylabel="Test action accuracy", ylim=(0, 1), title="SYNTHETIC offline check" if synthetic else "Held-out governance accuracy")
    ax.tick_params(axis="x", labelrotation=25)
    for suffix in ("png", "pdf"):
        fig.savefig(figures_dir / f"action_accuracy.{suffix}", dpi=200)
    plt.close(fig)
    curve_path = results_dir / "risk_coverage.csv"
    if curve_path.exists():
        curves = pl.read_csv(curve_path, infer_schema_length=None)
        if set(curves["synthetic"].to_list()) != synthetic_flags:
            raise ValueError("Risk-coverage artifact provenance mismatch")
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        for part in curves.partition_by(["model_id", "strategy"]):
            valid = part.filter(pl.col("accepted_error_rate").is_not_null()).sort("coverage")
            if valid.height:
                ax.plot(valid["coverage"].to_list(), valid["accepted_error_rate"].to_list(), marker=".",
                        label=f"{valid['model_id'][0]} / {valid['strategy'][0]}")
        ax.set(xlabel="Accepted coverage", ylabel="Accepted error rate", xlim=(0, 1), ylim=(0, 1),
               title="SYNTHETIC descriptive curves" if synthetic else "Descriptive test risk–coverage curves")
        if ax.lines:
            ax.legend(fontsize=6)
        for suffix in ("png", "pdf"):
            fig.savefig(figures_dir / f"risk_coverage.{suffix}", dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/air_sdi_four_run_v4/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/air_sdi_four_run_v4/figures"))
    args = parser.parse_args()
    generate(args.results_dir, args.figures_dir)
    print(f"Tables: {args.results_dir}; figures: {args.figures_dir}")


if __name__ == "__main__":
    main()
