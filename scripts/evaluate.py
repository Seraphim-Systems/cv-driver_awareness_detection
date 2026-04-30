"""
Offline evaluation script.
Runs the classical and DL pipelines over labelled video clips and
outputs quantitative metrics.

Directory structure expected:
    data/raw/
        alert/         ← video files (.mp4 / .avi) for alert (non-fatigued) clips
        drowsy/        ← video files for drowsy / fatigued clips

Usage
-----
    python scripts/evaluate.py
    python scripts/evaluate.py --classical-only
    python scripts/evaluate.py --save-plots results/
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import pandas as pd

import config
from src.fatigue.landmarks import FaceMeshDetector
from src.fatigue.classical_pipeline import ClassicalPipeline
from src.fatigue.dl_pipeline import DLPipeline
from src.evaluation.metrics import compute_metrics, print_report


VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def _load_videos(split_dir: str) -> list[str]:
    paths = []
    for fname in os.listdir(split_dir):
        if os.path.splitext(fname)[1].lower() in VIDEO_EXT:
            paths.append(os.path.join(split_dir, fname))
    return sorted(paths)


def evaluate_video(
    video_path: str,
    true_label: int,
    face_detector: FaceMeshDetector,
    classical: ClassicalPipeline,
    dl: DLPipeline | None,
) -> list[tuple[int, int, float]]:
    """
    Returns list of (true_label, pred_label, fused_score) per frame.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    classical.reset()
    results = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        face = face_detector.process(frame)
        if face is None:
            continue

        cl_result = classical.process(face, w, h)
        cl_score  = cl_result["fatigue_score"]

        dl_score = 0.0
        if dl is not None and dl.models_ready():
            dl_result = dl.process(frame, face)
            if dl_result is not None:
                dl_score = dl_result["fatigue_score"]

        if dl is not None and dl.models_ready():
            fused = (config.FUSION_WEIGHT_CLASSICAL * cl_score
                     + config.FUSION_WEIGHT_DL       * dl_score)
        else:
            fused = cl_score

        pred = 1 if fused >= config.FATIGUE_ALERT_THRESHOLD else 0
        results.append((true_label, pred, fused))

    cap.release()
    return results


def run_evaluation(classical_only: bool, save_dir: str | None) -> None:
    alert_dir  = os.path.join(config.RAW_DATA_DIR, "alert")
    drowsy_dir = os.path.join(config.RAW_DATA_DIR, "drowsy")

    if not os.path.isdir(alert_dir) or not os.path.isdir(drowsy_dir):
        print("[Evaluate] ERROR: Expected directories:")
        print(f"  {alert_dir}")
        print(f"  {drowsy_dir}")
        sys.exit(1)

    face_detector = FaceMeshDetector()
    classical     = ClassicalPipeline()
    dl            = None if classical_only else DLPipeline()

    all_true, all_pred, all_prob = [], [], []

    for label, folder in [(0, alert_dir), (1, drowsy_dir)]:
        videos = _load_videos(folder)
        cls_name = "alert" if label == 0 else "drowsy"
        print(f"\n[Evaluate] {cls_name}: {len(videos)} videos")
        for vp in videos:
            print(f"  Processing: {os.path.basename(vp)} ...", end=" ", flush=True)
            frames = evaluate_video(vp, label, face_detector, classical, dl)
            print(f"{len(frames)} frames")
            for t, p, s in frames:
                all_true.append(t)
                all_pred.append(p)
                all_prob.append(s)

    face_detector.close()

    if not all_true:
        print("[Evaluate] No frames processed. Check video directories.")
        return

    metrics = compute_metrics(all_true, all_pred, all_prob)
    print_report(metrics, label="Full Evaluation")

    if save_dir:
        import matplotlib.pyplot as plt
        import seaborn as sns
        os.makedirs(save_dir, exist_ok=True)

        # Save metrics JSON
        saveable = {k: v for k, v in metrics.items() if k != "confusion_matrix"}
        saveable["confusion_matrix"] = metrics["confusion_matrix"]
        with open(os.path.join(save_dir, "metrics.json"), "w") as f:
            json.dump(saveable, f, indent=2)

        # Save per-frame scores for ROC analysis in notebooks
        scores_df = pd.DataFrame({"true": all_true, "pred": all_pred, "score": all_prob})
        scores_df.to_csv(os.path.join(save_dir, "frame_scores.csv"), index=False)

        # Confusion matrix heatmap
        cm = np.array(metrics["confusion_matrix"])
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Pred Alert", "Pred Drowsy"],
                    yticklabels=["True Alert", "True Drowsy"], ax=ax)
        ax.set_title("Confusion Matrix")
        fig.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
        plt.close(fig)

        # Score distribution
        df = pd.DataFrame({"score": all_prob, "true": all_true})
        fig, ax = plt.subplots()
        for lbl, name in [(0, "Alert"), (1, "Drowsy")]:
            subset = df[df["true"] == lbl]["score"]
            ax.hist(subset, bins=30, alpha=0.6, label=name)
        ax.axvline(config.FATIGUE_ALERT_THRESHOLD, color="red", linestyle="--",
                   label=f"Threshold ({config.FATIGUE_ALERT_THRESHOLD})")
        ax.set_xlabel("Fused Fatigue Score")
        ax.set_ylabel("Frame Count")
        ax.set_title("Score Distribution")
        ax.legend()
        fig.savefig(os.path.join(save_dir, "score_distribution.png"), dpi=150)
        plt.close(fig)

        print(f"\n[Evaluate] Results saved to {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--classical-only", action="store_true",
                        help="Skip DL pipeline (useful before DL training)")
    parser.add_argument("--save-plots", type=str, default=None,
                        metavar="DIR", help="Directory to save plots and metrics JSON")
    args = parser.parse_args()
    run_evaluation(args.classical_only, args.save_plots)
