import argparse
import pickle
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def find_project_root() -> Path:
    return Path(__file__).resolve().parent


def save_metrics(
    output_path: Path,
    class_names: Sequence[str],
    precision: Sequence[float],
    recall: Sequence[float],
    f1_scores: Sequence[float],
    average_f1: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("Class\tPrecision\tRecall\tF1-score\n")
        for class_name, p_value, r_value, f1_value in zip(class_names, precision, recall, f1_scores):
            handle.write(f"{class_name}\t{p_value:.4f}\t{r_value:.4f}\t{f1_value:.4f}\n")
        handle.write(f"\nAverage F1-score\t{average_f1:.4f}\n")


def save_confusion_matrix_image(confusion: np.ndarray, class_names: Sequence[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(confusion, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    threshold = confusion.max() / 2.0 if confusion.size else 0.0
    for row in range(confusion.shape[0]):
        for col in range(confusion.shape[1]):
            ax.text(
                col,
                row,
                format(confusion[row, col], "d"),
                ha="center",
                va="center",
                color="white" if confusion[row, col] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def analyze_results(
    control_pickle: Path,
    results_pickle: Path,
    confusion_matrix_output: Path,
    metrics_output: Path,
) -> float:
    with control_pickle.open("rb") as control_handle:
        true_labels = pickle.load(control_handle)
    with results_pickle.open("rb") as results_handle:
        predicted_labels = pickle.load(results_handle)

    if len(true_labels) != len(predicted_labels):
        raise ValueError("Control and result pickle lengths do not match.")

    class_names = sorted(set(true_labels) | set(predicted_labels))
    precision, recall, f1_scores, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=list(class_names),
        zero_division=0,
    )
    average_f1 = float(np.mean(f1_scores))
    confusion = confusion_matrix(true_labels, predicted_labels, labels=list(class_names))

    save_metrics(metrics_output, class_names, precision, recall, f1_scores, average_f1)
    save_confusion_matrix_image(confusion, class_names, confusion_matrix_output)

    print(f"Average F1-score: {average_f1:.4f}")
    print(f"Saved metrics to: {metrics_output}")
    print(f"Saved confusion matrix to: {confusion_matrix_output}")
    return average_f1


def build_arg_parser() -> argparse.ArgumentParser:
    project_root = find_project_root()
    parser = argparse.ArgumentParser(description="Analyze cnn_tester outputs and generate confusion matrix plus metrics.")
    parser.add_argument("--control-pickle", type=Path, default=project_root / "results" / "cnn_tester_control.niku")
    parser.add_argument("--results-pickle", type=Path, default=project_root / "results" / "cnn_tester_results.niku")
    parser.add_argument("--confusion-matrix-output", type=Path, default=project_root / "results" / "confusion_matrix.png")
    parser.add_argument("--metrics-output", type=Path, default=project_root / "results" / "metrics.txt")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    analyze_results(
        control_pickle=args.control_pickle,
        results_pickle=args.results_pickle,
        confusion_matrix_output=args.confusion_matrix_output,
        metrics_output=args.metrics_output,
    )


if __name__ == "__main__":
    main()
