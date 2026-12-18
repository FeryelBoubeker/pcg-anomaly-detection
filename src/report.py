"""Build every results table and figure used in the paper from the saved predictions.

All numbers in the paper come from this script (no manual copying):

    python -m src.report

Outputs:
    results/tables/*.csv     machine-readable tables
    paper/tables/*.tex       LaTeX tables included by paper/main.tex
    paper/figures/*.pdf      figures included by paper/main.tex
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from src.benchmark import (
    RESULTS_DIR,
    evaluate_test_by_group,
    load_predictions,
    paired_comparison,
    predictions_path,
    summarize_leave_one_database_out,
    summarize_shared_test,
)
from src.compression.experiments import COSTS_PATH, load_model
from src.compression.quantization import QUANTIZED_ENGINE
from src.dataset import PROJECT_ROOT, load_metadata
from src.models import measure_latency_ms, profile_model
from src.train import load_checkpoint

CV, LODO = "stratified_holdout_cv", "leave_one_database_out"
# chosen on validation MAcc: tied with QAT (same cost), and simpler (no retraining)
FINAL_MODEL = "dscnn_ptq_int8"
TABLES_DIR = RESULTS_DIR / "tables"
PAPER_DIR = PROJECT_ROOT / "paper"

# experiment -> label used in tables and figures
MODELS = {
    "baseline_logreg": "Features + logistic regression",
    "baseline_svm": "Features + RBF-SVM",
    "baseline_rf": "Features + random forest",
    "cnn_standard": "CNN, standard conv.",
    "dscnn_x2": "DS-CNN x2 (teacher)",
    "dscnn": "DS-CNN (ours)",
    "dscnn_freqnorm": "DS-CNN, per-frequency norm.",
    "dscnn_x0.5": "DS-CNN x0.5 (scratch)",
    "dscnn_x0.5_kd": "DS-CNN x0.5 (distilled)",
}
COMPRESSION = {
    "dscnn": "FP32 reference",
    "dscnn_finetune": "Fine-tuning only (control)",
    "dscnn_fp16": "FP16 weights",
    "dscnn_ptq_int8": "INT8 post-training quant.",
    "dscnn_qat_int8": "INT8 quant.-aware training",
    "dscnn_int4_weights": "INT4 weights (simulated)",
    "dscnn_prune_unstructured_50": "Unstructured pruning 50%",
    "dscnn_prune_unstructured_70": "Unstructured pruning 70%",
    "dscnn_prune_unstructured_90": "Unstructured pruning 90%",
    "dscnn_prune_channels_75": "Channel pruning, keep 75%",
    "dscnn_prune_channels_50": "Channel pruning, keep 50%",
    "dscnn_lowrank_50": "Low-rank pointwise, r=50%",
    "dscnn_lowrank_25": "Low-rank pointwise, r=25%",
    "dscnn_x0.5": "Half width, from scratch",
    "dscnn_x0.5_kd": "Half width, distilled",
    "dscnn_prune_channels_50_ptq_int8": "Channel pruning 50% + INT8",
    "dscnn_x0.5_kd_ptq_int8": "Distilled half width + INT8",
}


def _available(experiment: str, protocol: str) -> bool:
    return predictions_path(experiment, protocol).is_file()


def _latex(text: str) -> str:
    """Escape the characters of a table label that LaTeX would interpret (% starts a comment)."""
    return text.replace("%", r"\%").replace(" x2", r" $\times$2").replace(" x0.5", r" $\times$0.5")


def _signed(value: float) -> str:
    """Signed number for LaTeX: +0.012, $-$0.012, and 0.000 instead of -0.000."""
    text = f"{value:+.3f}"
    return "0.000" if text in ("+0.000", "-0.000") else text.replace("-", "$-$")


def _fmt(mean: float, sd: float) -> str:
    return f"{mean:.3f} $\\pm$ {sd:.3f}"


# --------------------------------------------------------------------------- #
# Costs of the floating-point models
# --------------------------------------------------------------------------- #


def float_model_costs() -> pd.DataFrame:
    """Profile the fold-0 model of every trained CNN experiment (FP32)."""
    rows = []
    for experiment in MODELS:
        if experiment.startswith("baseline") or not _available(experiment, CV):
            continue
        model = load_checkpoint(experiment, CV, "cv_fold_0")
        rows.append({"experiment": experiment, **profile_model(model)})
    return pd.DataFrame(rows).set_index("experiment")


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


def main_results(costs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for experiment, label in MODELS.items():
        if not _available(experiment, CV):
            continue
        s = summarize_shared_test(load_predictions(experiment, CV))
        row = {
            "experiment": experiment,
            "model": label,
            "val_macc": s["val_macc_mean"],
            "test_macc": s["test_macc_mean"],
            "test_macc_sd": s["test_macc_sd"],
            "ci_low": s["test_macc_ci_low"],
            "ci_high": s["test_macc_ci_high"],
            "sensitivity": s["test_sensitivity_mean"],
            "specificity": s["test_specificity_mean"],
            "roc_auc": s["test_roc_auc_mean"],
            "lodo_macc": np.nan,
        }
        if _available(experiment, LODO):
            row["lodo_macc"] = summarize_leave_one_database_out(load_predictions(experiment, LODO)).loc["mean", "macc"]
        if experiment in costs.index:
            row["parameters"] = costs.loc[experiment, "parameters"]
            row["macs"] = costs.loc[experiment, "macs"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("experiment")


# techniques whose models were fine-tuned: compare them with the fine-tuning-only control too
FINE_TUNED = ("qat", "prune", "lowrank")


def compression_results() -> pd.DataFrame:
    reference = load_predictions("dscnn", CV)
    control = load_predictions("dscnn_finetune", CV) if _available("dscnn_finetune", CV) else None
    costs = pd.read_csv(COSTS_PATH).set_index("experiment") if COSTS_PATH.is_file() else pd.DataFrame()
    float_costs = pd.read_csv(TABLES_DIR / "model_costs.csv").set_index("experiment")
    rows = []
    for experiment, label in COMPRESSION.items():
        if not _available(experiment, CV):
            continue
        predictions = load_predictions(experiment, CV)
        s = summarize_shared_test(predictions)
        row = {
            "experiment": experiment, "technique": label, "val_macc": s["val_macc_mean"],
            "test_macc": s["test_macc_mean"], "test_macc_sd": s["test_macc_sd"],
            "ci_low": s["test_macc_ci_low"], "ci_high": s["test_macc_ci_high"],
            "sensitivity": s["test_sensitivity_mean"], "specificity": s["test_specificity_mean"],
            "roc_auc": s["test_roc_auc_mean"],
        }
        if experiment == "dscnn":
            row.update(delta=0.0, delta_low=0.0, delta_high=0.0)
        else:
            d = paired_comparison(reference, predictions)
            row.update(delta=d["delta_macc_mean"], delta_low=d["delta_macc_ci_low"], delta_high=d["delta_macc_ci_high"])
        if control is not None and any(k in experiment for k in FINE_TUNED):
            d = paired_comparison(control, predictions)
            row.update(delta_ft=d["delta_macc_mean"], delta_ft_low=d["delta_macc_ci_low"], delta_ft_high=d["delta_macc_ci_high"])
        if experiment in costs.index:
            c = costs.loc[experiment]
            row.update(
                parameters=c["parameters"], nonzero=c["nonzero_parameters"], bits=c["bits_per_weight"],
                weights_kB=c["weights_kB"], payload_kB=c["payload_kB"], macs=c["macs"],
                activation_kB=c["peak_activation_kB"],
                # re-measured here, alone on the machine (the value logged during the
                # parallel compression runs is disturbed by the other jobs)
                latency_ms=measure_latency_ms(load_model(experiment, CV, "cv_fold_0")),
            )
        elif experiment in float_costs.index:
            c = float_costs.loc[experiment]
            row.update(
                parameters=c["parameters"], nonzero=c["nonzero_parameters"], bits=32,
                weights_kB=c["weights_kB"], payload_kB=c["payload_kB"], macs=c["macs"],
                activation_kB=c["peak_activation_kB"], latency_ms=c["latency_ms"],
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("experiment")


def lodo_results() -> pd.DataFrame:
    columns = {}
    for experiment in ("baseline_logreg", "baseline_rf", "cnn_standard", "dscnn", "dscnn_freqnorm", FINAL_MODEL):
        if _available(experiment, LODO):
            table = summarize_leave_one_database_out(load_predictions(experiment, LODO))
            columns[experiment] = table["macc"]
            columns[f"{experiment}__auc"] = table["roc_auc"]
    out = pd.DataFrame(columns)
    out.index = [i.replace("test_database_", "") for i in out.index]
    return out


def per_database_results(metadata: pd.DataFrame) -> pd.DataFrame:
    tables = {}
    for experiment in ("baseline_rf", "dscnn"):
        t = evaluate_test_by_group(load_predictions(experiment, CV), metadata, "database")
        tables[experiment] = t.groupby("group")[["n_recordings", "n_abnormal", "macc", "roc_auc"]].mean()
    out = pd.concat(tables, axis=1)
    out = out.loc[[g for g in out.index if g != "all"] + ["all"]]  # databases first, pooled row last
    quality = evaluate_test_by_group(load_predictions("dscnn", CV), metadata, "is_good_quality")
    return out, quality.groupby("group")[["n_recordings", "macc", "sensitivity", "specificity", "roc_auc"]].mean()


# --------------------------------------------------------------------------- #
# LaTeX writers
# --------------------------------------------------------------------------- #


def write_main_table(table: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrcccccc}",
        r"\toprule",
        r"Model & Params & MACs & Val. MAcc & Test MAcc (mean $\pm$ sd) & 95\% CI & Se & Sp & LODO MAcc \\",
        r"\midrule",
    ]
    for _, r in table.iterrows():
        params = f"{int(r['parameters']):,}" if pd.notna(r.get("parameters")) else "--"
        macs = f"{r['macs'] / 1e6:.2f}\\,M" if pd.notna(r.get("macs")) else "--"
        lodo = f"{r['lodo_macc']:.3f}" if pd.notna(r["lodo_macc"]) else "--"
        lines.append(
            f"{_latex(r['model'])} & {params} & {macs} & {r['val_macc']:.3f} & {_fmt(r['test_macc'], r['test_macc_sd'])} & "
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] & {r['sensitivity']:.3f} & {r['specificity']:.3f} & {lodo} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_compression_table(table: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{tabular}{lcccrrrrrr}",
        r"\toprule",
        r"Technique & Test MAcc & $\Delta$ MAcc [95\% CI] & $\Delta$ MAcc [95\% CI] & Non-zero & Bits & Weights & MACs & Act. & Latency \\",
        r" & (mean $\pm$ sd) & vs FP32 & vs fine-tuning control & weights & & (kB) & & (kB) & (ms) \\",
        r"\midrule",
    ]
    for _, r in table.iterrows():
        delta = "--" if r.name == "dscnn" else f"{_signed(r['delta'])} [{_signed(r['delta_low'])}, {_signed(r['delta_high'])}]"
        if pd.notna(r.get("delta_ft")):
            delta += f" & {_signed(r['delta_ft'])} [{_signed(r['delta_ft_low'])}, {_signed(r['delta_ft_high'])}]"
        else:
            delta += " & --"
        if pd.notna(r.get("parameters")):
            cost = (
                f"{int(r['nonzero']):,} & {int(r['bits'])} & {r['weights_kB']:.1f} & {r['macs'] / 1e6:.2f}\\,M & "
                f"{r['activation_kB']:.0f} & {r['latency_ms']:.2f}"
            )
        else:
            cost = "-- & -- & -- & -- & -- & --"
        lines.append(f"{_latex(r['technique'])} & {_fmt(r['test_macc'], r['test_macc_sd'])} & {delta} & {cost} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_lodo_table(table: pd.DataFrame, path: Path) -> None:
    names = {
        "baseline_logreg": "Feat.+LR", "baseline_rf": "Feat.+RF", "cnn_standard": "CNN std.",
        "dscnn": "DS-CNN", "dscnn_freqnorm": "DS-CNN freq.-norm.", FINAL_MODEL: "DS-CNN INT8",
    }
    experiments = [c for c in table.columns if not c.endswith("__auc")]
    lines = [
        r"\begin{tabular}{l" + "c" * len(experiments) + "}",
        r"\toprule",
        "Held-out database & " + " & ".join(names[e] for e in experiments) + r" \\",
        r"\midrule",
    ]
    for database, r in table.iterrows():
        if database == "mean":
            lines.append(r"\midrule")
        cells = " & ".join(f"{r[e]:.3f}" for e in experiments)
        lines.append(f"{database} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_per_database_table(table: pd.DataFrame, path: Path) -> None:
    patients = {"a": (121, 409), "b": (106, 490), "c": (31, 31), "d": (38, 55), "e": (356, 2054), "f": (112, 114)}
    lines = [
        r"\begin{tabular}{lrrrcccc}",
        r"\toprule",
        r" & & & Rec./ & \multicolumn{2}{c}{Feat.+RF} & \multicolumn{2}{c}{DS-CNN} \\",
        r"Database & Test rec. & Abnormal & patient & MAcc & AUC & MAcc & AUC \\",
        r"\midrule",
    ]
    for group, r in table.iterrows():
        rpp = f"{patients[group][1] / patients[group][0]:.1f}" if group in patients else "--"
        name = "all (pooled)" if group == "all" else group
        lines.append(
            f"{name} & {int(r[('dscnn', 'n_recordings')])} & {int(r[('dscnn', 'n_abnormal')])} & {rpp} & "
            f"{r[('baseline_rf', 'macc')]:.3f} & {r[('baseline_rf', 'roc_auc')]:.3f} & "
            f"{r[('dscnn', 'macc')]:.3f} & {r[('dscnn', 'roc_auc')]:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def tradeoff_figure(compression: pd.DataFrame, path: Path) -> None:
    data = compression.dropna(subset=["weights_kB"]).copy()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.errorbar(data["weights_kB"], data["test_macc"], yerr=data["test_macc_sd"], fmt="none", ecolor="grey", alpha=0.5, zorder=1)
    family = data.index.to_series().map(
        lambda e: "reference" if e in ("dscnn", "dscnn_finetune") else
        "quantisation" if any(k in e for k in ("int8", "fp16", "int4")) and "prune" not in e and "x0.5" not in e else
        "pruning" if "prune" in e and "int8" not in e else
        "low-rank" if "lowrank" in e else
        "distillation / width" if "x0.5" in e and "int8" not in e else "combined"
    )
    sns.scatterplot(x=data["weights_kB"], y=data["test_macc"], hue=family, style=family, s=70, ax=ax, zorder=2)
    labels = {"dscnn": "FP32", "dscnn_ptq_int8": "INT8 (final)", "dscnn_int4_weights": "INT4",
              "dscnn_x0.5_kd_ptq_int8": "half width KD + INT8", "dscnn_prune_channels_50_ptq_int8": "channels 50% + INT8",
              "dscnn_prune_unstructured_90": "unstructured 90%", "dscnn_lowrank_25": "low rank 25%"}
    for experiment, text in labels.items():
        ax.annotate(text, (data.loc[experiment, "weights_kB"], data.loc[experiment, "test_macc"]), fontsize=7,
                    xytext=(5, -10), textcoords="offset points")
    ax.set(xscale="log", xlabel="weight storage (kB, log scale)", ylabel="test MAcc (mean of 5 fold models)")
    plain = matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}")
    ax.xaxis.set_major_formatter(plain)
    ax.xaxis.set_minor_formatter(plain)
    ax.legend(fontsize=8, title=None, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def lodo_figure(table: pd.DataFrame, path: Path) -> None:
    names = {"baseline_logreg": "Features + LR", "baseline_rf": "Features + RF", "cnn_standard": "CNN (standard conv.)",
             "dscnn": "DS-CNN", "dscnn_freqnorm": "DS-CNN, per-frequency norm."}
    columns = [c for c in names if c in table.columns]
    data = table.drop(index="mean")[columns].rename(columns=names)
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    data.plot.bar(ax=ax, rot=0, width=0.8)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="held-out database", ylabel="test MAcc", ylim=(0.0, 1.0))
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Numbers quoted in the text
# --------------------------------------------------------------------------- #


def dataset_numbers(metadata: pd.DataFrame) -> dict[str, str]:
    from src.evaluate import confusion_counts, modified_accuracy
    from src.splits import SPLITS_DIR, load_folds

    test_ids = set(load_folds(SPLITS_DIR / f"{CV}.csv")[0].test_ids)
    test = metadata[metadata["record_id"].isin(test_ids)]
    dev = metadata[~metadata["record_id"].isin(test_ids)]
    # majority class of each database, learned on the development set only
    majority = (dev.groupby("database")["label"].mean() > 0.5).astype(int)
    counts = confusion_counts(test["label"].to_numpy(), test["database"].map(majority).to_numpy())
    return {
        "data.n": f"{len(metadata):,}".replace(",", "\\,"),
        "data.abnormal": str(int(metadata["label"].sum())),
        "data.pctabnormal": f"{100 * metadata['label'].mean():.1f}",
        "data.poor": str(int((~metadata["is_good_quality"]).sum())),
        "data.test": str(len(test)),
        "data.testabnormal": str(int(test["label"].sum())),
        "data.dev": f"{len(dev):,}".replace(",", "\\,"),
        "data.dbonly": f"{modified_accuracy(counts):.3f}",
    }


def result_numbers(main_table, per_database, quality, lodo, compression, costs) -> dict[str, str]:
    n: dict[str, str] = {}
    for experiment, r in main_table.iterrows():
        n[f"{experiment}.macc"] = f"{r['test_macc']:.3f}"
        n[f"{experiment}.sd"] = f"{r['test_macc_sd']:.3f}"
        n[f"{experiment}.ci"] = f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        n[f"{experiment}.se"] = f"{r['sensitivity']:.3f}"
        n[f"{experiment}.sp"] = f"{r['specificity']:.3f}"
        n[f"{experiment}.auc"] = f"{r['roc_auc']:.3f}"
        if pd.notna(r["lodo_macc"]):
            n[f"{experiment}.lodo"] = f"{r['lodo_macc']:.3f}"
    for experiment, r in costs.iterrows():
        n[f"{experiment}.params"] = f"{int(r['parameters']):,}".replace(",", "\\,")
        n[f"{experiment}.mmacs"] = f"{r['macs'] / 1e6:.2f}"
        n[f"{experiment}.actkb"] = f"{r['peak_activation_kB']:.0f}"
        n[f"{experiment}.weightskb"] = f"{r['weights_kB']:.1f}"
        n[f"{experiment}.latency"] = f"{r['latency_ms']:.2f}"
    pairs = {
        "dscnn-vs-rf": ("baseline_rf", "dscnn"),
        "dscnn-vs-std": ("cnn_standard", "dscnn"),
        "x2-vs-dscnn": ("dscnn", "dscnn_x2"),
        "half-vs-dscnn": ("dscnn", "dscnn_x0.5"),
        "kd-vs-half": ("dscnn_x0.5", "dscnn_x0.5_kd"),
        "freq-vs-dscnn": ("dscnn", "dscnn_freqnorm"),
        "qat-vs-ft": ("dscnn_finetune", "dscnn_qat_int8"),
        "ch75-vs-ft": ("dscnn_finetune", "dscnn_prune_channels_75"),
        "un50-vs-ft": ("dscnn_finetune", "dscnn_prune_unstructured_50"),
        "lr50-vs-ft": ("dscnn_finetune", "dscnn_lowrank_50"),
        "ch50-vs-half": ("dscnn_x0.5", "dscnn_prune_channels_50"),
        "final-vs-dscnn": ("dscnn", FINAL_MODEL),
    }
    for key, (a, b) in pairs.items():
        if _available(a, CV) and _available(b, CV):
            d = paired_comparison(load_predictions(a, CV), load_predictions(b, CV))
            n[f"{key}.delta"] = f"{_signed(d['delta_macc_mean'])}"
            n[f"{key}.ci"] = f"[{_signed(d['delta_macc_ci_low'])}, {_signed(d['delta_macc_ci_high'])}]"
            n[f"{key}.folds"] = f"{d['folds_b_better']}/{d['folds_b_better'] + d['folds_b_worse']}"
    for group, r in per_database.iterrows():
        for experiment in ("baseline_rf", "dscnn"):
            n[f"{experiment}.db{group}.macc"] = f"{r[(experiment, 'macc')]:.3f}"
            n[f"{experiment}.db{group}.auc"] = f"{r[(experiment, 'roc_auc')]:.3f}"
    for group, r in quality.iterrows():
        label = "good" if str(group) == "True" else "poor" if str(group) == "False" else "all"
        n[f"dscnn.quality{label}.macc"] = f"{r['macc']:.3f}"
    for column in lodo.columns:
        for database, value in lodo[column].items():
            kind = "auc" if column.endswith("__auc") else "macc"
            n[f"{column.replace('__auc', '')}.lodo{database}.{kind}"] = f"{value:.3f}"
    for experiment, r in compression.iterrows():
        n[f"{experiment}.macc"] = f"{r['test_macc']:.3f}"
        n[f"{experiment}.sd"] = f"{r['test_macc_sd']:.3f}"
        n[f"{experiment}.val"] = f"{r['val_macc']:.3f}"
        n[f"{experiment}.ci"] = f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        n[f"{experiment}.se"] = f"{r['sensitivity']:.3f}"
        n[f"{experiment}.sp"] = f"{r['specificity']:.3f}"
        n[f"{experiment}.auc"] = f"{r['roc_auc']:.3f}"
        n[f"{experiment}.delta"] = f"{_signed(r['delta'])}"
        n[f"{experiment}.deltaci"] = f"[{_signed(r['delta_low'])}, {_signed(r['delta_high'])}]"
        if pd.notna(r.get("weights_kB")):
            n[f"{experiment}.weightskb"] = f"{r['weights_kB']:.1f}"
            n[f"{experiment}.payloadkb"] = f"{r['payload_kB']:.1f}"
            n[f"{experiment}.nonzero"] = f"{int(r['nonzero']):,}".replace(",", "\\,")
            n[f"{experiment}.mmacs"] = f"{r['macs'] / 1e6:.2f}"
            n[f"{experiment}.actkb"] = f"{r['activation_kB']:.0f}"
            n[f"{experiment}.latency"] = f"{r['latency_ms']:.2f}"
    # the final model, under a stable name for the text
    n.update({key.replace(f"{FINAL_MODEL}.", "FINAL.", 1): value for key, value in list(n.items())
              if key.startswith(f"{FINAL_MODEL}.")})
    return n


def write_numbers(numbers: dict[str, str], path: Path) -> None:
    """LaTeX lookup table: ``\\num{dscnn.macc}`` prints the value, or a red ?? if the key is unknown."""
    lines = [
        "% Generated by `python -m src.report`. Do not edit by hand.",
        r"\newcommand{\num}[1]{\ifcsname num@#1\endcsname\csname num@#1\endcsname\else\textbf{\textcolor{red}{??}}\fi}",
    ]
    for key, value in sorted(numbers.items()):
        lines.append(rf"\expandafter\def\csname num@{key}\endcsname{{{value}}}")
    path.write_text("\n".join(lines) + "\n")


def copy_exploration_figures(figures_dir: Path) -> None:
    """Re-use the figures produced by the notebooks (PNG) in the paper."""
    source = RESULTS_DIR / "figures"
    for name in ("02_log_spectrograms.png", "03_features_by_database.png"):
        if (source / name).is_file():
            (figures_dir / name).write_bytes((source / name).read_bytes())


def main() -> None:
    matplotlib.use("Agg")  # files only; set here so importing this module keeps notebooks inline
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    torch.backends.quantized.engine = QUANTIZED_ENGINE  # needed to load the INT8 models
    sns.set_theme(style="whitegrid", context="paper", palette="colorblind")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "figures").mkdir(parents=True, exist_ok=True)
    metadata = load_metadata()

    costs = float_model_costs()
    costs.to_csv(TABLES_DIR / "model_costs.csv")
    main_table = main_results(costs)
    main_table.to_csv(TABLES_DIR / "main_results.csv")
    write_main_table(main_table, PAPER_DIR / "tables" / "main_results.tex")

    per_database, quality = per_database_results(metadata)
    per_database.to_csv(TABLES_DIR / "per_database.csv")
    quality.to_csv(TABLES_DIR / "per_quality.csv")
    write_per_database_table(per_database, PAPER_DIR / "tables" / "per_database.tex")

    lodo = lodo_results()
    lodo.to_csv(TABLES_DIR / "lodo.csv")
    write_lodo_table(lodo, PAPER_DIR / "tables" / "lodo.tex")
    lodo_figure(lodo, PAPER_DIR / "figures" / "lodo.pdf")

    compression = compression_results()
    compression.to_csv(TABLES_DIR / "compression.csv")
    write_compression_table(compression, PAPER_DIR / "tables" / "compression.tex")
    tradeoff_figure(compression, PAPER_DIR / "figures" / "tradeoff.pdf")
    copy_exploration_figures(PAPER_DIR / "figures")
    numbers = {**dataset_numbers(metadata), **result_numbers(main_table, per_database, quality, lodo, compression, costs)}
    write_numbers(numbers, PAPER_DIR / "numbers.tex")
    pd.Series(numbers).to_csv(TABLES_DIR / "numbers.csv", header=["value"])
    print("Tables in", TABLES_DIR, "and", PAPER_DIR / "tables")


if __name__ == "__main__":
    main()
