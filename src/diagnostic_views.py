"""
Diagnostic views for Bench-C robustness analysis.

The functions in this module turn per-sample clean/corrupted metrics into the
main analysis views used by the paper: aggregate response metrics,
correctness-state attribution, component summaries, severity trends, and
five-level trajectory classes.
"""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


STATE_ORDER = ["cc", "cw", "wc", "ww"]
TRAJECTORY_ORDER = [
    "always_correct",
    "reversible_collapse",
    "irreversible_collapse",
    "always_wrong",
    "unstable_recovery",
    "sustained_recovery",
]
METRIC_COLUMNS = [
    "dAcc",
    "RAS",
    "dS",
    "dC",
    "top1_consistency",
    "dConfidence",
    "dBrier",
    "dNLL",
    "JS",
    "absolute_robustness",
    "relative_robustness",
]


def _infer_model(path: str, explicit: Optional[str], index: int) -> str:
    if explicit:
        return explicit
    parent = Path(path).resolve().parent.parent.name
    if parent and parent != "per_sample":
        return parent
    fallback = Path(path).resolve().parent.name
    return fallback if fallback else f"model_{index}"


def _infer_distortion(path: str) -> str:
    name = Path(path).stem
    if "__sev" in name:
        return name.split("__sev", 1)[0]
    match = re.search(r"(.+?)(?:[_-]sev)?[_-]([0-5])$", name)
    if match:
        return match.group(1)
    return "unknown"


def _infer_severity(path: str) -> float:
    name = Path(path).stem
    match = re.search(r"(?:__sev|[_-]sev|[_-])([0-5])$", name)
    return float(match.group(1)) if match else np.nan


def _state_from_row(row: pd.Series) -> str:
    value = str(row.get("state", "")).strip().lower()
    if value in STATE_ORDER:
        return value

    change = str(row.get("pred_change_type", "")).strip().upper()
    mapping = {"RR": "cc", "RW": "cw", "WR": "wc", "WW": "ww"}
    if change in mapping:
        return mapping[change]

    if "acc_clean" in row and "acc_corrupt" in row:
        clean = "c" if float(row["acc_clean"]) > 0.5 else "w"
        corrupt = "c" if float(row["acc_corrupt"]) > 0.5 else "w"
        return clean + corrupt

    if "dAcc" in row:
        dacc = float(row["dAcc"])
        if dacc < 0:
            return "cw"
        if dacc > 0:
            return "wc"
    return "unknown"


def _weighted_mean(values: pd.Series, weights: Optional[pd.Series] = None) -> float:
    vals = pd.to_numeric(values, errors="coerce")
    if weights is None:
        return float(vals.mean()) if vals.notna().any() else np.nan
    w = pd.to_numeric(weights, errors="coerce")
    valid = vals.notna() & w.notna() & (w > 0)
    if valid.sum() == 0:
        return float(vals.mean()) if vals.notna().any() else np.nan
    return float(np.average(vals[valid], weights=w[valid]))


def load_per_sample_metrics(
    paths: Sequence[str],
    model_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load per-sample metric CSVs and add standard model/distortion columns."""
    frames: List[pd.DataFrame] = []
    model_names = model_names or []
    for idx, path in enumerate(paths):
        df = pd.read_csv(path)
        df = df.copy()
        if "Index" in df.columns and "index" not in df.columns:
            df = df.rename(columns={"Index": "index"})
        if "index" not in df.columns:
            df["index"] = np.arange(len(df)).astype(str)
        df["index"] = df["index"].astype(str)
        if "model" not in df.columns:
            df["model"] = _infer_model(path, model_names[idx] if idx < len(model_names) else None, idx)
        if "distortion" not in df.columns:
            df["distortion"] = _infer_distortion(path)
        if "severity" not in df.columns:
            df["severity"] = _infer_severity(path)
        df["severity"] = pd.to_numeric(df["severity"], errors="coerce")
        df["state"] = df.apply(_state_from_row, axis=1)
        df["clean_side"] = df["state"].str[0]
        df["corrupt_side"] = df["state"].str[1]
        frames.append(df)
    if not frames:
        raise ValueError("At least one per-sample CSV is required")
    return pd.concat(frames, ignore_index=True)


def aggregate_view(df: pd.DataFrame, weight_col: str = "gini") -> pd.DataFrame:
    """Summarize response and structural metrics by model."""
    rows = []
    metrics = [col for col in METRIC_COLUMNS if col in df.columns]
    weights = df[weight_col] if weight_col in df.columns else None
    for model, group in df.groupby("model"):
        row = {"model": model, "rows": int(len(group))}
        for metric in metrics:
            row[f"mean_{metric}"] = _weighted_mean(group[metric], weights.loc[group.index] if weights is not None else None)
        rows.append(row)
    out = pd.DataFrame(rows)
    if "mean_RAS" in out.columns:
        out = out.sort_values("mean_RAS", ascending=False)
    return out


def state_view(df: pd.DataFrame, weight_col: str = "gini") -> pd.DataFrame:
    """Summarize sample composition and structural metrics by correctness state."""
    rows = []
    metrics = [col for col in ["RAS", "dS", "dC", "dAcc", "top1_consistency"] if col in df.columns]
    for model, model_df in df.groupby("model"):
        total = max(len(model_df), 1)
        for state in STATE_ORDER:
            group = model_df[model_df["state"] == state]
            row = {
                "model": model,
                "state": state,
                "rows": int(len(group)),
                "ratio": float(len(group) / total),
            }
            weights = group[weight_col] if weight_col in group.columns else None
            for metric in metrics:
                row[f"mean_{metric}"] = _weighted_mean(group[metric], weights)
            rows.append(row)
    return pd.DataFrame(rows)


def component_view(df: pd.DataFrame, weight_col: str = "gini") -> pd.DataFrame:
    """Return the RAS component plane by model and correctness state."""
    cols = ["RAS", "dS", "dC", "overconfidence_penalty", "hesitation_penalty"]
    metrics = [col for col in cols if col in df.columns]
    rows = []
    for (model, state), group in df[df["state"].isin(STATE_ORDER)].groupby(["model", "state"]):
        weights = group[weight_col] if weight_col in group.columns else None
        row = {"model": model, "state": state, "rows": int(len(group))}
        for metric in metrics:
            row[f"mean_{metric}"] = _weighted_mean(group[metric], weights)
        rows.append(row)
    return pd.DataFrame(rows)


def classify_trajectory(states: Sequence[str]) -> str:
    """Classify a five-level correctness trajectory into diagnostic classes."""
    states = [state for state in states if state in STATE_ORDER]
    if not states:
        return "unknown"
    clean_side = states[0][0]
    corrupted = [state[1] for state in states]

    if clean_side == "c":
        if all(side == "c" for side in corrupted):
            return "always_correct"
        first_failure = corrupted.index("w")
        if "c" in corrupted[first_failure + 1:]:
            return "reversible_collapse"
        return "irreversible_collapse"

    if all(side == "w" for side in corrupted):
        return "always_wrong"
    first_recovery = corrupted.index("c")
    if all(side == "c" for side in corrupted[first_recovery:]):
        return "sustained_recovery"
    return "unstable_recovery"


def trajectory_view(df: pd.DataFrame, weight_col: str = "gini") -> pd.DataFrame:
    """Build model-level five-severity trajectory composition and RAS support."""
    required = {"model", "index", "distortion", "severity", "state"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"trajectory_view missing columns: {sorted(missing)}")

    rows = []
    group_cols = ["model", "index", "distortion"]
    for (model, index, distortion), group in df.dropna(subset=["severity"]).groupby(group_cols):
        ordered = group.sort_values("severity")
        states = ordered["state"].tolist()
        label = classify_trajectory(states)
        row = {
            "model": model,
            "index": index,
            "distortion": distortion,
            "trajectory_class": label,
            "num_severities": int(ordered["severity"].nunique()),
            "severity_path": ",".join(str(int(v)) for v in ordered["severity"].tolist() if not pd.isna(v)),
            "state_path": "-".join(states),
        }
        weights = ordered[weight_col] if weight_col in ordered.columns else None
        for metric in [c for c in ["RAS", "dS", "dC", "dAcc"] if c in ordered.columns]:
            row[f"mean_{metric}"] = _weighted_mean(ordered[metric], weights)
        rows.append(row)
    traj = pd.DataFrame(rows)
    if traj.empty:
        return traj

    summary_rows = []
    for model, group in traj.groupby("model"):
        total = max(len(group), 1)
        for label in TRAJECTORY_ORDER:
            subgroup = group[group["trajectory_class"] == label]
            summary_rows.append({
                "model": model,
                "trajectory_class": label,
                "trajectories": int(len(subgroup)),
                "ratio": float(len(subgroup) / total),
                "mean_RAS": float(subgroup["mean_RAS"].mean()) if "mean_RAS" in subgroup else np.nan,
                "mean_dS": float(subgroup["mean_dS"].mean()) if "mean_dS" in subgroup else np.nan,
                "mean_dC": float(subgroup["mean_dC"].mean()) if "mean_dC" in subgroup else np.nan,
            })
    return pd.DataFrame(summary_rows)


def severity_view(df: pd.DataFrame, weight_col: str = "gini") -> pd.DataFrame:
    """Summarize clean-correct and clean-wrong structural effects by severity."""
    rows = []
    metrics = [col for col in ["RAS", "dS", "dC", "dAcc"] if col in df.columns]
    group_cols = ["model", "distortion", "severity", "clean_side"]
    for keys, group in df.dropna(subset=["severity"]).groupby(group_cols):
        model, distortion, severity, clean_side = keys
        weights = group[weight_col] if weight_col in group.columns else None
        row = {
            "model": model,
            "distortion": distortion,
            "severity": int(severity) if float(severity).is_integer() else severity,
            "clean_side": clean_side,
            "rows": int(len(group)),
        }
        for metric in metrics:
            row[f"mean_{metric}"] = _weighted_mean(group[metric], weights)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "distortion", "clean_side", "severity"])


def _set_plot_style():
    os.environ.setdefault(
        "XDG_CACHE_HOME",
        os.path.join(tempfile.gettempdir(), "benchc_cache"),
    )
    os.environ.setdefault(
        "MPLCONFIGDIR",
        os.path.join(tempfile.gettempdir(), "benchc_matplotlib"),
    )
    os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def _write_plot_aggregate(aggregate: pd.DataFrame, path: str) -> None:
    plt = _set_plot_style()
    if aggregate.empty or "mean_RAS" not in aggregate.columns:
        return

    data = aggregate.sort_values("mean_RAS", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(6.2, max(2.6, 0.35 * len(data) + 1.2)))
    colors = ["#4C78A8" if val >= 0 else "#C44E52" for val in data["mean_RAS"]]
    ax.barh(data["model"], data["mean_RAS"], color=colors, edgecolor="#333333", linewidth=0.3)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Mean RAS")
    ax.set_ylabel("")
    ax.set_title("Aggregate structural robustness")
    if "mean_dAcc" in data.columns:
        for y, (_, row) in enumerate(data.iterrows()):
            ax.text(
                row["mean_RAS"],
                y,
                f"  dAcc={row['mean_dAcc']:.2f}",
                va="center",
                ha="left" if row["mean_RAS"] >= 0 else "right",
                color="#333333",
                fontsize=6.5,
            )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _write_plot_state_ratio(state_df: pd.DataFrame, path: str) -> None:
    plt = _set_plot_style()
    if state_df.empty:
        return
    pivot = state_df.pivot(index="model", columns="state", values="ratio").fillna(0.0)
    pivot = pivot[[state for state in STATE_ORDER if state in pivot.columns]]
    ax = pivot.plot(
        kind="bar",
        stacked=True,
        figsize=(7.0, max(2.8, 0.28 * len(pivot) + 1.4)),
        color=["#4C78A8", "#C44E52", "#59A14F", "#8C8C8C"],
        edgecolor="#FFFFFF",
        linewidth=0.2,
    )
    ax.set_ylabel("State ratio")
    ax.set_xlabel("")
    ax.set_title("Correctness-state composition")
    ax.legend(title="", ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def _write_plot_component_plane(component_df: pd.DataFrame, path: str) -> None:
    plt = _set_plot_style()
    needed = {"mean_dS", "mean_dC", "mean_RAS", "state"}
    if component_df.empty or not needed.issubset(component_df.columns):
        return

    colors = {"cc": "#4C78A8", "cw": "#C44E52", "wc": "#59A14F", "ww": "#8C8C8C"}
    fig, ax = plt.subplots(figsize=(4.8, 4.1))
    ax.axhline(0, color="#BDBDBD", linewidth=0.8)
    ax.axvline(0, color="#BDBDBD", linewidth=0.8)
    for state, group in component_df.groupby("state"):
        size = np.clip(group.get("rows", pd.Series([20] * len(group))).astype(float), 20, None)
        size = 25 + 120 * size / max(float(size.max()), 1.0)
        ax.scatter(
            group["mean_dS"],
            group["mean_dC"],
            s=size,
            color=colors.get(state, "#6B6B6B"),
            alpha=0.78,
            edgecolor="#222222",
            linewidth=0.35,
            label=state,
        )
        for _, row in group.iterrows():
            ax.text(row["mean_dS"], row["mean_dC"], str(row["model"]), fontsize=5.8, ha="center", va="center")
    ax.set_xlabel("Mean uncertainty shift (dS)")
    ax.set_ylabel("Mean alignment shift (dC)")
    ax.set_title("RAS component plane")
    ax.legend(title="State", ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _write_plot_trajectory(trajectory_df: pd.DataFrame, path: str) -> None:
    plt = _set_plot_style()
    if trajectory_df.empty:
        return
    pivot = trajectory_df.pivot(index="model", columns="trajectory_class", values="ratio").fillna(0.0)
    columns = [col for col in TRAJECTORY_ORDER if col in pivot.columns]
    pivot = pivot[columns]
    palette = {
        "always_correct": "#4C78A8",
        "reversible_collapse": "#9DB7D5",
        "irreversible_collapse": "#C44E52",
        "always_wrong": "#8C8C8C",
        "unstable_recovery": "#B8D8B8",
        "sustained_recovery": "#59A14F",
    }
    ax = pivot.plot(
        kind="barh",
        stacked=True,
        figsize=(7.3, max(2.8, 0.32 * len(pivot) + 1.4)),
        color=[palette[col] for col in columns],
        edgecolor="#FFFFFF",
        linewidth=0.2,
    )
    ax.set_xlabel("Trajectory ratio")
    ax.set_ylabel("")
    ax.set_title("Five-severity trajectory composition")
    ax.legend(
        title="",
        ncol=2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
    )
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _write_plot_severity_ras(severity_df: pd.DataFrame, path: str) -> None:
    plt = _set_plot_style()
    if severity_df.empty or "mean_RAS" not in severity_df.columns:
        return
    data = severity_df.groupby(["severity", "clean_side"], as_index=False).agg(
        mean_RAS=("mean_RAS", "mean"),
        q25=("mean_RAS", lambda x: float(np.nanquantile(x, 0.25))),
        q75=("mean_RAS", lambda x: float(np.nanquantile(x, 0.75))),
    )
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    colors = {"c": "#4C78A8", "w": "#C44E52"}
    labels = {"c": "Originally correct", "w": "Originally wrong"}
    for side, group in data.groupby("clean_side"):
        group = group.sort_values("severity")
        color = colors.get(side, "#6B6B6B")
        x = group["severity"].astype(float).to_numpy()
        y = group["mean_RAS"].astype(float).to_numpy()
        q25 = group["q25"].astype(float).to_numpy()
        q75 = group["q75"].astype(float).to_numpy()
        ax.plot(x, y, marker="o", linewidth=1.8, color=color, label=labels.get(side, side))
        ax.fill_between(x, q25, q75, color=color, alpha=0.16, linewidth=0)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Severity")
    ax.set_ylabel("Mean RAS")
    ax.set_title("Severity-conditioned structural effect")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def render_markdown(outputs: Dict[str, str], aggregate: pd.DataFrame, state_df: pd.DataFrame) -> str:
    """Render a compact report describing the generated diagnostic views."""
    def markdown_table(df: pd.DataFrame, columns: Sequence[str]) -> List[str]:
        cols = [col for col in columns if col in df.columns]
        if not cols:
            return ["No compatible columns were generated."]
        rows = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, item in df[cols].iterrows():
            vals = []
            for col in cols:
                value = item[col]
                if isinstance(value, float):
                    vals.append(f"{value:.3f}" if not pd.isna(value) else "nan")
                else:
                    vals.append(str(value))
            rows.append("| " + " | ".join(vals) + " |")
        return rows

    lines = [
        "# Bench-C Diagnostic Views",
        "",
        "This report summarizes the public analysis and visualization views derived from per-sample clean/corrupted metrics.",
        "",
        "## Generated Files",
        "",
    ]
    for name, path in outputs.items():
        lines.append(f"- `{name}`: `{path}`")
    lines.extend(["", "## Aggregate Snapshot", ""])
    if aggregate.empty:
        lines.append("No aggregate rows were generated.")
    else:
        lines.extend(markdown_table(aggregate, ["model", "rows", "mean_dAcc", "mean_RAS", "mean_top1_consistency"]))
    lines.extend(["", "## Correctness-State Composition", ""])
    if state_df.empty:
        lines.append("No state rows were generated.")
    else:
        lines.extend(markdown_table(state_df, ["model", "state", "ratio", "mean_RAS"]))
    lines.extend([
        "",
        "## Use",
        "",
        "Use the aggregate view for response-level comparisons, the state/component views for source attribution, "
        "the trajectory view for persistence patterns across severity, and the severity view for condition-level trends.",
    ])
    return "\n".join(lines)


def run_diagnostic_views(
    per_sample_paths: Sequence[str],
    output_dir: str,
    model_names: Optional[Sequence[str]] = None,
    make_plots: bool = False,
) -> Dict[str, str]:
    """Generate CSV/Markdown artifacts for all public diagnostic views."""
    os.makedirs(output_dir, exist_ok=True)
    df = load_per_sample_metrics(per_sample_paths, model_names)
    df.to_csv(os.path.join(output_dir, "combined_per_sample_metrics.csv"), index=False)

    aggregate = aggregate_view(df)
    state_df = state_view(df)
    component = component_view(df)
    trajectory = trajectory_view(df)
    severity = severity_view(df)

    outputs = {
        "combined_per_sample": os.path.join(output_dir, "combined_per_sample_metrics.csv"),
        "aggregate_view": os.path.join(output_dir, "aggregate_view.csv"),
        "state_view": os.path.join(output_dir, "state_view.csv"),
        "component_view": os.path.join(output_dir, "component_view.csv"),
        "trajectory_view": os.path.join(output_dir, "trajectory_view.csv"),
        "severity_view": os.path.join(output_dir, "severity_view.csv"),
        "report": os.path.join(output_dir, "diagnostic_views.md"),
        "metadata": os.path.join(output_dir, "metadata.json"),
    }
    aggregate.to_csv(outputs["aggregate_view"], index=False)
    state_df.to_csv(outputs["state_view"], index=False)
    component.to_csv(outputs["component_view"], index=False)
    trajectory.to_csv(outputs["trajectory_view"], index=False)
    severity.to_csv(outputs["severity_view"], index=False)

    if make_plots:
        outputs["aggregate_ras_plot"] = os.path.join(output_dir, "aggregate_ras_plot.pdf")
        outputs["state_ratio_plot"] = os.path.join(output_dir, "state_ratio_plot.pdf")
        outputs["component_plane_plot"] = os.path.join(output_dir, "component_plane_plot.pdf")
        outputs["trajectory_composition_plot"] = os.path.join(output_dir, "trajectory_composition_plot.pdf")
        outputs["severity_ras_plot"] = os.path.join(output_dir, "severity_ras_plot.pdf")
        _write_plot_aggregate(aggregate, outputs["aggregate_ras_plot"])
        _write_plot_state_ratio(state_df, outputs["state_ratio_plot"])
        _write_plot_component_plane(component, outputs["component_plane_plot"])
        _write_plot_trajectory(trajectory, outputs["trajectory_composition_plot"])
        _write_plot_severity_ras(severity, outputs["severity_ras_plot"])

    with open(outputs["report"], "w", encoding="utf-8") as f:
        f.write(render_markdown(outputs, aggregate, state_df))
    with open(outputs["metadata"], "w", encoding="utf-8") as f:
        json.dump({
            "per_sample_paths": list(per_sample_paths),
            "model_names": list(model_names or []),
            "rows": int(len(df)),
            "views": [key for key in outputs if key.endswith("_view")],
        }, f, indent=2)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Bench-C diagnostic analysis views")
    parser.add_argument("--per-sample", nargs="+", required=True, help="Per-sample metric CSV files produced by src.summary")
    parser.add_argument("--output-dir", required=True, help="Directory for view CSVs and report")
    parser.add_argument("--model-names", nargs="+", default=None, help="Optional model labels matching --per-sample")
    parser.add_argument("--plots", action="store_true", help="Also render compact diagnostic plots")
    args = parser.parse_args()
    print(json.dumps(run_diagnostic_views(args.per_sample, args.output_dir, args.model_names, args.plots), indent=2))


if __name__ == "__main__":
    main()
