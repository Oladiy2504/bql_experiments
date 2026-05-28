from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_METRIC_LABELS = {
    "train_return": "Train return",
    "train_return_ma100": "Train return MA100",
    "eval_return_mean": "Evaluation return",
    "eval_success_rate": "Evaluation success rate",
    "eval_steps_mean": "Evaluation steps",
    "qe_gap": "Mean |Qe - Q|",
}

X_AXIS_LABELS = {
    "episode": "Episode",
    "env_steps": "Environment timesteps",
    "env_steps_inferred": "Environment timesteps",
    "timesteps": "Environment timesteps",
    "timestep": "Environment timesteps",
}


def available_metrics(logs):
    skip = {"algorithm", "seed", "episode", "epsilon", "env_steps", "timesteps", "timestep", "steps"}
    return [
        col for col in logs.columns
        if col not in skip and pd.api.types.is_numeric_dtype(logs[col])
    ]


def filter_logs(logs, algorithms=None):
    if algorithms is None:
        return logs.copy()
    selected = [algorithms] if isinstance(algorithms, str) else list(algorithms)
    return logs[logs["algorithm"].isin(selected)].copy()


def _infer_env_steps(logs):
    if "episode" not in logs.columns or "steps" not in logs.columns:
        raise KeyError("logs must contain either env_steps or both episode and steps")

    data = logs.copy()
    if "algorithm" in data.columns and "seed" in data.columns:
        typical_steps = (
            data
            .groupby(["algorithm", "seed"])["steps"]
            .transform("median")
            .fillna(data["steps"].median())
        )
    else:
        typical_steps = data["steps"].median()

    data["env_steps_inferred"] = (data["episode"].astype(float) + 1.0) * typical_steps
    return data, "env_steps_inferred"


def _resolve_x_axis(logs, x_axis):
    if x_axis is None:
        x_axis = "env_steps"

    if x_axis in logs.columns:
        return logs.copy(), x_axis

    if x_axis in {"env_steps", "timesteps", "timestep"}:
        for candidate in ("env_steps", "timesteps", "timestep"):
            if candidate in logs.columns:
                return logs.copy(), candidate
        return _infer_env_steps(logs)

    raise KeyError(f"x_axis {x_axis!r} is not present in logs")


def final_summary(logs, final_episode=None):
    if final_episode is None:
        final_episode = logs["episode"].max()
    final = logs[logs["episode"] == final_episode].copy()

    return (
        final
        .groupby("algorithm")
        .agg(
            mean_return=("eval_return_mean", "mean"),
            std_return=("eval_return_mean", "std"),
            mean_success=("eval_success_rate", "mean"),
            std_success=("eval_success_rate", "std"),
            train_return_ma100=("train_return_ma100", "mean"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
        .sort_values("mean_return", ascending=False)
    )


def _save_or_show(fig, save_path=None, show=True, close=False):
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print("Saved figure to:", save_path)
    if show:
        plt.show()
    if close:
        plt.close(fig)


def plot_metric(
    logs,
    metric,
    algorithms=None,
    x_axis="env_steps",
    title=None,
    ylabel=None,
    xlabel=None,
    save_path=None,
    show=True,
    close=False,
    figsize=(9, 5),
):
    if metric not in logs.columns:
        raise KeyError(f"metric {metric!r} is not present in logs")

    data, x_col = _resolve_x_axis(logs, x_axis)
    data = filter_logs(data, algorithms)
    fig, ax = plt.subplots(figsize=figsize)

    for alg_name, df_alg in data.groupby("algorithm"):
        grouped = df_alg.groupby(x_col)[metric]
        mean = grouped.mean()
        std = grouped.std().fillna(0.0)

        x = mean.index.to_numpy()
        y = mean.to_numpy(dtype=float)
        s = std.to_numpy(dtype=float)

        ax.plot(x, y, label=alg_name, linewidth=2)
        ax.fill_between(x, y - s, y + s, alpha=0.15)

    ax.set_xlabel(xlabel or X_AXIS_LABELS.get(x_col, x_col))
    ax.set_ylabel(ylabel or DEFAULT_METRIC_LABELS.get(metric, metric))
    ax.set_title(title or DEFAULT_METRIC_LABELS.get(metric, metric))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    _save_or_show(fig, save_path=save_path, show=show, close=close)
    return fig, ax


def plot_final_return_bar(
    summary,
    title="Final evaluation return",
    save_path=None,
    show=True,
    close=False,
    figsize=(9, 5),
):
    table = summary.sort_values("mean_return", ascending=False)
    errors = table["std_return"].fillna(0.0).to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(table))
    ax.bar(x, table["mean_return"], yerr=errors, capsize=5, alpha=0.85)
    ax.set_xticks(x, table["algorithm"], rotation=30, ha="right")
    ax.set_ylabel("Final eval return")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    _save_or_show(fig, save_path=save_path, show=show, close=close)
    return fig, ax


def plot_all_metrics(
    logs,
    metrics=None,
    algorithms=None,
    x_axis="env_steps",
    output_dir=None,
    prefix="",
    show=True,
    close=False,
):
    if metrics is None:
        metrics = available_metrics(logs)

    figures = {}
    for metric in metrics:
        save_path = None
        if output_dir is not None:
            filename = f"{prefix}{metric}.png"
            save_path = Path(output_dir) / filename
        figures[metric] = plot_metric(
            logs,
            metric=metric,
            algorithms=algorithms,
            x_axis=x_axis,
            save_path=save_path,
            show=show,
            close=close,
        )
    return figures
