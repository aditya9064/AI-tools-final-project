"""Plot a training-reference diagnostic, clearly separate from CNN driving results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from calibrate_city_speed import legacy_targets, predict, samples  # noqa: E402


def main():
    base = Path("results/city-learning/generalization-v1")
    evidence = json.loads((base / "longitudinal-forecast-calibration-v2.json").read_text())
    paths = [Path(p) / "samples.jsonl" for p in evidence["validation_episodes"]]
    values = samples(paths)
    targets = legacy_targets(paths)
    selected = (values[:, 1] < -0.1) & np.isfinite(targets)
    values, targets = values[selected], targets[selected]
    v, action, next_v = values.T
    actual = next_v - v
    old = np.maximum(0, v + np.clip(1.5 * (targets - v), -8, 2.5) * 0.1) - v
    params = evidence["parameters_fitted_on_training_only"]
    new = predict(values, *params.values()) - v
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#091320")
    ax.set_facecolor("#102034")
    ax.scatter(actual, old, color="#e7bc76", label="Earlier training forecast", alpha=0.8, s=42)
    ax.scatter(actual, new, color="#55e0bd", label="Measured-response forecast", alpha=0.85, s=42)
    ax.plot(
        [-1.7, 0], [-1.7, 0], color="#b7c7dc", linewidth=1, linestyle="--", label="Exact prediction"
    )
    ax.set(
        xlabel="Recorded speed change over 0.1 s (m/s)",
        ylabel="Forecast speed change (m/s)",
        xlim=(-1.7, 0.05),
        ylim=(-1.7, 0.05),
    )
    ax.tick_params(colors="#b7c7dc")
    for spine in ax.spines.values():
        spine.set_color("#40536b")
    ax.xaxis.label.set_color("#e7eef8")
    ax.yaxis.label.set_color("#e7eef8")
    ax.grid(alpha=0.12, color="#b7c7dc")
    legend = ax.legend(facecolor="#102034", edgecolor="#40536b", loc="lower right")
    for text in legend.get_texts():
        text.set_color("#e7eef8")
    fig.suptitle(
        "Training reference: measured braking response", color="#e7eef8", fontsize=20, y=0.98
    )
    ax.set_title(
        f"{len(values)} validation braking transitions • parameters fitted on training only"
        " • not CNN performance",
        color="#b7c7dc",
        fontsize=10,
        pad=15,
    )
    fig.tight_layout()
    fig.savefig(base / "training-dynamics-validation.png", dpi=180, facecolor=fig.get_facecolor())
    fig.savefig(base / "training-dynamics-validation.svg", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
