from __future__ import annotations
import argparse
import json
import os
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from tqdm import tqdm
import patchlens_defense as base


CONFIG = dict(base.CONFIG)
CONFIG.update(
    {
        "defense_dir": os.path.join(base.CONFIG["results_dir"], "detector"),
        "calibration_clean": 200,
        "calibration_patched": 200,
        "evaluation_images": 0,
    }
)
base.CONFIG.update(CONFIG)


def compute_spatial_entropy(heatmap: np.ndarray) -> float:
    flat = heatmap.astype(np.float64).flatten()
    flat = flat / (flat.sum() + 1e-10)
    flat = flat[flat > 0]
    return float(-np.sum(flat * np.log2(flat + 1e-10)))


def compute_concentration_ratio(heatmap: np.ndarray, top_fraction: float = 0.1) -> float:
    flat = heatmap.astype(np.float64).flatten()
    total = flat.sum() + 1e-10
    sorted_vals = np.sort(flat)[::-1]
    num_top = max(1, int(len(sorted_vals) * top_fraction))
    return float(sorted_vals[:num_top].sum() / total)


def save_detection_examples(examples: List[Dict[str, object]]) -> str:
    if not examples:
        return ""

    fig, axes = plt.subplots(len(examples), 4, figsize=(16, 4 * len(examples)))
    if len(examples) == 1:
        axes = axes[None, :]

    for row, example in enumerate(examples):
        axes[row, 0].imshow(example["clean"])
        axes[row, 0].set_title(example["clean_title"], fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(example["patched"])
        axes[row, 1].set_title(example["patched_title"], fontsize=9)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(example["attention"])
        axes[row, 2].set_title(example["attention_title"], fontsize=9)
        axes[row, 2].axis("off")

        axes[row, 3].imshow(example["mask"])
        axes[row, 3].set_title(example["mask_title"], fontsize=9)
        axes[row, 3].axis("off")

    plt.suptitle("PatchLens Workstream 2: Detector Examples", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(CONFIG["defense_dir"], "detector_examples.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_attention_metric_plot(
    clean_metrics: Dict[str, List[float]],
    successful_metrics: Dict[str, List[float]],
    unsuccessful_metrics: Dict[str, List[float]],
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    bins = 30

    axes[0].hist(clean_metrics["entropy"], bins=bins, alpha=0.55, label="Clean", color="#5B8FF9")
    axes[0].hist(
        unsuccessful_metrics["entropy"],
        bins=bins,
        alpha=0.45,
        label="Patched unsuccessful",
        color="#61DDAA",
    )
    axes[0].hist(
        successful_metrics["entropy"],
        bins=bins,
        alpha=0.55,
        label="Successful attacks",
        color="#F4664A",
    )
    axes[0].set_title("Spatial Entropy Distribution")
    axes[0].set_xlabel("Entropy")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    axes[1].hist(
        clean_metrics["concentration"],
        bins=bins,
        alpha=0.55,
        label="Clean",
        color="#5B8FF9",
    )
    axes[1].hist(
        unsuccessful_metrics["concentration"],
        bins=bins,
        alpha=0.45,
        label="Patched unsuccessful",
        color="#61DDAA",
    )
    axes[1].hist(
        successful_metrics["concentration"],
        bins=bins,
        alpha=0.55,
        label="Successful attacks",
        color="#F4664A",
    )
    axes[1].set_title("Concentration Ratio Distribution")
    axes[1].set_xlabel("Top-10% concentration")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    plt.suptitle("Workstream 2: Attention Metrics for Detection", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(CONFIG["defense_dir"], "attention_metrics_detector.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_probability_plot(
    clean_probs: List[float],
    unsuccessful_probs: List[float],
    successful_probs: List[float],
    threshold: float,
) -> str:
    plt.figure(figsize=(10, 5))
    bins = 40
    plt.hist(clean_probs, bins=bins, alpha=0.6, label="Clean", color="#5B8FF9")
    plt.hist(
        unsuccessful_probs,
        bins=bins,
        alpha=0.45,
        label="Patched unsuccessful",
        color="#61DDAA",
    )
    plt.hist(
        successful_probs,
        bins=bins,
        alpha=0.6,
        label="Successful attacks",
        color="#F4664A",
    )
    plt.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label=f"Threshold={threshold:.3f}")
    plt.xlabel("Detector probability")
    plt.ylabel("Count")
    plt.title("Workstream 2: Detector Probability Distribution")
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(CONFIG["defense_dir"], "detector_probability_distribution.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def save_roc_plot(clean_probs: List[float], successful_probs: List[float]) -> str:
    labels = np.array([0] * len(clean_probs) + [1] * len(successful_probs), dtype=np.int64)
    scores = np.array(clean_probs + successful_probs, dtype=np.float64)
    fpr, tpr, _ = roc_curve(labels, scores)
    auroc = roc_auc_score(labels, scores)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color="#5B8FF9", linewidth=2, label=f"AUROC = {auroc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Workstream 2: Detector ROC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    out_path = os.path.join(CONFIG["defense_dir"], "detector_roc_curve.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def evaluate_detector(
    model: torch.nn.Module,
    gradcam: base.GradCAM,
    detector_bundle: Dict[str, object],
    dataset,
    patch: torch.Tensor,
    device: torch.device,
    num_eval_images: int,
) -> Dict[str, object]:
    print("Evaluating Workstream 2 detector...")
    eval_indices = list(range(len(dataset)))
    if num_eval_images > 0:
        eval_indices = eval_indices[: min(num_eval_images, len(eval_indices))]

    examples: List[Dict[str, object]] = []
    localization_ious: List[float] = []

    clean_total = 0
    clean_correct = 0
    clean_flagged = 0

    patched_total = 0
    patched_flagged = 0
    successful_attacks = 0
    detected_successful_attacks = 0

    clean_probs: List[float] = []
    unsuccessful_probs: List[float] = []
    successful_probs: List[float] = []

    clean_metrics = {"entropy": [], "concentration": []}
    unsuccessful_metrics = {"entropy": [], "concentration": []}
    successful_metrics = {"entropy": [], "concentration": []}

    for idx in tqdm(eval_indices, desc="Workstream 2 evaluation"):
        image, label = dataset[idx]
        label = int(label)
        clean = image.unsqueeze(0).to(device)

        with torch.no_grad():
            clean_output = model(clean)
            clean_pred = int(clean_output.argmax(dim=1).item())
        clean_total += 1
        clean_correct += int(clean_pred == label)

        clean_detection = base.predict_patch(model, gradcam, detector_bundle, clean.clone())
        clean_probs.append(clean_detection.probability)
        clean_flagged += int(clean_detection.flagged)
        clean_metrics["entropy"].append(compute_spatial_entropy(clean_detection.cam))
        clean_metrics["concentration"].append(compute_concentration_ratio(clean_detection.cam))

        if label == CONFIG["target_class"]:
            continue

        patched_total += 1
        patched, _, true_mask = base.apply_patch_batch(clean, patch, return_mask=True)
        with torch.no_grad():
            patched_output = model(patched)
            patched_pred = int(patched_output.argmax(dim=1).item())

        patched_detection = base.predict_patch(model, gradcam, detector_bundle, patched.clone())
        is_successful = patched_pred == CONFIG["target_class"]

        patched_flagged += int(patched_detection.flagged)
        if is_successful:
            successful_attacks += 1
            successful_probs.append(patched_detection.probability)
            successful_metrics["entropy"].append(compute_spatial_entropy(patched_detection.cam))
            successful_metrics["concentration"].append(
                compute_concentration_ratio(patched_detection.cam)
            )
            detected_successful_attacks += int(patched_detection.flagged)
        else:
            unsuccessful_probs.append(patched_detection.probability)
            unsuccessful_metrics["entropy"].append(compute_spatial_entropy(patched_detection.cam))
            unsuccessful_metrics["concentration"].append(
                compute_concentration_ratio(patched_detection.cam)
            )

        if patched_detection.flagged:
            localization_ious.append(
                base.mask_iou(patched_detection.mask, true_mask[0, 0].detach().cpu().numpy() > 0.5)
            )

        if len(examples) < 8 and (is_successful or patched_detection.flagged):
            overlay = base.overlay_mask_and_heatmap(
                base.tensor_to_numpy_image(patched[0]),
                patched_detection.cam,
                patched_detection.mask,
            )
            examples.append(
                {
                    "clean": base.tensor_to_numpy_image(clean[0]),
                    "clean_title": (
                        f"Clean\nTrue: {base.GTSRB_CLASSES[label][:20]}\n"
                        f"Pred: {base.GTSRB_CLASSES[clean_pred][:20]}"
                    ),
                    "patched": base.tensor_to_numpy_image(patched[0]),
                    "patched_title": (
                        f"Patched\nPred: {base.GTSRB_CLASSES[patched_pred][:20]}\n"
                        f"Successful attack: {is_successful}"
                    ),
                    "attention": overlay,
                    "attention_title": (
                        f"Detector p={patched_detection.probability:.2f}\n"
                        f"Flagged: {patched_detection.flagged}"
                    ),
                    "mask": patched_detection.mask.astype(np.float32),
                    "mask_title": "Localized patch mask",
                }
            )

    examples_path = save_detection_examples(examples)
    attention_plot = save_attention_metric_plot(clean_metrics, successful_metrics, unsuccessful_metrics)
    prob_plot = save_probability_plot(
        clean_probs,
        unsuccessful_probs,
        successful_probs,
        float(detector_bundle["threshold"]),
    )
    roc_plot = save_roc_plot(clean_probs, successful_probs) if successful_probs else ""

    eval_labels = np.array([0] * len(clean_probs) + [1] * len(successful_probs), dtype=np.int64)
    eval_scores = np.array(clean_probs + successful_probs, dtype=np.float64)
    eval_auroc = float(roc_auc_score(eval_labels, eval_scores)) if successful_probs else 0.0
    eval_ap = float(average_precision_score(eval_labels, eval_scores)) if successful_probs else 0.0

    attack_escape_rate = (
        (successful_attacks - detected_successful_attacks) / max(1, patched_total)
    )

    results = {
        "workstream": "Workstream 2: Interpretability and Detection",
        "num_eval_images": len(eval_indices),
        "clean_accuracy": clean_correct / max(1, clean_total),
        "clean_false_positive_rate": clean_flagged / max(1, clean_total),
        "patched_images_evaluated": patched_total,
        "attack_success_rate": successful_attacks / max(1, patched_total),
        "detector_recall_on_patched": patched_flagged / max(1, patched_total),
        "detector_recall_on_successful_attacks": detected_successful_attacks
        / max(1, successful_attacks),
        "detector_precision_on_flagged_patched": detected_successful_attacks
        / max(1, patched_flagged),
        "attack_escape_rate_after_detection_gate": attack_escape_rate,
        "detector_threshold": float(detector_bundle["threshold"]),
        "detector_eval_auroc_clean_vs_successful": eval_auroc,
        "detector_eval_ap_clean_vs_successful": eval_ap,
        "mean_localization_iou": float(np.mean(localization_ious)) if localization_ious else 0.0,
        "num_localized_examples": len(localization_ious),
        "clean_entropy_mean": float(np.mean(clean_metrics["entropy"])) if clean_metrics["entropy"] else 0.0,
        "successful_attack_entropy_mean": float(np.mean(successful_metrics["entropy"]))
        if successful_metrics["entropy"]
        else 0.0,
        "clean_concentration_mean": float(np.mean(clean_metrics["concentration"]))
        if clean_metrics["concentration"]
        else 0.0,
        "successful_attack_concentration_mean": float(np.mean(successful_metrics["concentration"]))
        if successful_metrics["concentration"]
        else 0.0,
        "artifacts": {
            "detector_examples": examples_path,
            "attention_metric_plot": attention_plot,
            "detector_probability_plot": prob_plot,
            "detector_roc_plot": roc_plot,
        },
    }
    return results


def print_results(results: Dict[str, object]) -> None:
    print("\nWorkstream 2 Detector Results")
    print(f"  Clean accuracy:                         {results['clean_accuracy']:.2%}")
    print(f"  Clean false positive rate:             {results['clean_false_positive_rate']:.2%}")
    print(f"  Attack success rate:                   {results['attack_success_rate']:.2%}")
    print(
        "  Detector recall on successful attacks: "
        f"{results['detector_recall_on_successful_attacks']:.2%}"
    )
    print(
        "  Detector precision on flagged patched: "
        f"{results['detector_precision_on_flagged_patched']:.2%}"
    )
    print(
        "  Attack escape rate after detector:     "
        f"{results['attack_escape_rate_after_detection_gate']:.2%}"
    )
    print(
        "  Detector AUROC (clean vs successful):  "
        f"{results['detector_eval_auroc_clean_vs_successful']:.4f}"
    )
    print(f"  Mean localization IoU:                 {results['mean_localization_iou']:.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PatchLens Workstream 2 detector-only pipeline")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--patch_path", type=str, default=None)
    parser.add_argument("--detector_path", type=str, default=None)
    parser.add_argument("--prepare_patch", action="store_true")
    parser.add_argument("--fit_detector", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--patch_steps", type=int, default=CONFIG["patch_steps"])
    parser.add_argument("--attack_subset_size", type=int, default=CONFIG["attack_subset_size"])
    parser.add_argument("--calibration_clean", type=int, default=CONFIG["calibration_clean"])
    parser.add_argument("--calibration_patched", type=int, default=CONFIG["calibration_patched"])
    parser.add_argument("--evaluation_images", type=int, default=CONFIG["evaluation_images"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.all:
        args.prepare_patch = True
        args.fit_detector = True
        args.evaluate = True

    if not (args.prepare_patch or args.fit_detector or args.evaluate):
        raise SystemExit("Nothing to do. Use --all or one of --prepare_patch / --fit_detector / --evaluate.")

    base.set_seed(args.seed)
    base.ensure_dirs()
    os.makedirs(CONFIG["defense_dir"], exist_ok=True)
    device = base.resolve_device(args.device)
    model_path = base.resolve_model_path(args.model_path)
    patch_path = base.resolve_patch_path(args.patch_path)

    print(f"Using device: {device}")
    print(f"Model path:   {model_path}")
    print(f"Patch path:   {patch_path}")
    print(f"Output dir:   {CONFIG['defense_dir']}")

    model = base.build_model(model_path, device)
    gradcam = base.GradCAM(model)

    patch = None
    if args.prepare_patch or args.fit_detector or args.evaluate:
        patch = base.generate_or_load_patch(
            model=model,
            patch_path=patch_path,
            device=device,
            patch_steps=args.patch_steps,
            attack_subset_size=args.attack_subset_size,
        )

    detector_bundle = None
    detector_path = args.detector_path or os.path.join(CONFIG["defense_dir"], "detector.pkl")
    if args.fit_detector:
        train_set = base.build_train_eval_dataset(download=True)
        detector_bundle = base.build_detector(
            model=model,
            gradcam=gradcam,
            dataset=train_set,
            patch=patch,
            device=device,
            num_clean=args.calibration_clean,
            num_patched=args.calibration_patched,
        )
        detector_path = base.save_detector(detector_bundle, detector_path)
        print(f"Detector saved to {detector_path}")
    elif args.evaluate:
        if not os.path.exists(detector_path):
            raise FileNotFoundError(
                "Detector not found. Run --fit_detector first or pass --detector_path."
            )
        detector_bundle = base.load_detector(detector_path)

    if args.evaluate:
        test_set = base.build_eval_dataset(download=True)
        results = evaluate_detector(
            model=model,
            gradcam=gradcam,
            detector_bundle=detector_bundle,
            dataset=test_set,
            patch=patch,
            device=device,
            num_eval_images=args.evaluation_images,
        )
        print_results(results)
        results_path = os.path.join(CONFIG["defense_dir"], "detector_results.json")
        with open(results_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        print(f"Saved Workstream 2 metrics to {results_path}")


if __name__ == "__main__":
    main()
