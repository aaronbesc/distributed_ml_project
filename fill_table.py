"""Fill the results table in report.tex from the aggregated summary CSVs.
Run after run_all.py finishes."""

import sys
import os
import re
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from pathlib import Path


def fmt(val, std=None):
    if pd.isna(val):
        return r"$\infty$"
    s = f"{val:.3f}"
    if std is not None and not pd.isna(std):
        s += rf" $\pm$ {std:.3f}"
    return s


def fmt_round(val, std=None):
    if pd.isna(val):
        return r"$\infty$"
    s = f"{int(round(val))}"
    if std is not None and not pd.isna(std):
        s += rf" $\pm$ {std:.1f}"
    return s


def build_rows(model_name):
    path = Path(f"results/processed/summary_{model_name}_aggregated.csv")
    if not path.exists():
        print(f"[WARN] {path} not found")
        return []
    df = pd.read_csv(path).sort_values("alpha")
    rows = []
    for _, r in df.iterrows():
        alpha_str = (
            f"{r['alpha']:.2f}".rstrip("0").rstrip(".") + "0"
            if r['alpha'] >= 1 else f"{r['alpha']}"
        )
        row = (
            alpha_str,
            fmt(r.get("final_accuracy_mean"), r.get("final_accuracy_std")),
            fmt_round(r.get("convergence_round_mean"), r.get("convergence_round_std")),
            fmt(r.get("accuracy_variance_mean"), r.get("accuracy_variance_std")),
            fmt(r.get("stability_index_mean"), r.get("stability_index_std")),
        )
        rows.append(" & ".join(row) + r" \\")
    return rows


def main():
    tex_path = Path("report.tex")
    content = tex_path.read_text(encoding="utf-8")

    for model_name, label in [("logreg", "Logistic Regression"), ("cnn", "Small CNN")]:
        rows = build_rows(model_name)
        if not rows:
            continue
        pattern = (
            r"(\\multicolumn\{5\}\{c\}\{\\textit\{" + re.escape(label) + r"\}\} \\\\)"
            r"\n\\midrule\n"
            r"((?:.*?\\\\\\n)+?)"
            r"(?=\\midrule|\\bottomrule)"
        )
        replacement = r"\1\n\\midrule\n" + "\n".join(rows) + "\n"
        content, n = re.subn(pattern, replacement, content, flags=re.DOTALL)
        print(f"  {model_name}: replaced {n} table section(s), {len(rows)} rows")

    tex_path.write_text(content, encoding="utf-8")
    print("report.tex updated.")


if __name__ == "__main__":
    main()
