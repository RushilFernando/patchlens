"""
so i made a huge change here this script basically
restores patched images by inpainting the patch region using classical
computer vision methods(cv2.inpaint with Telea or Navier Stokes algorithms).

Unlike diffusion based inpainting, these do not new content at least so far 
They propagate surrounding color and texture into the
masked region. The restored image may not look like the original sign,
but it removes the adversarial signal so the classifier is no longer
fooled by the patch.

ive added some versions here for u guys to try out, here are the args:
    python restoration.py                                      # Default: Telea inpainting
    python restoration.py --method telea                       # Fast marching method
    python restoration.py --method ns                          # Navier-Stokes method
    python restoration.py --method mean_fill                   # Simple mean color fill
    python restoration.py --mask_dilation 5                    # Expand mask by 5 pixels
    python restoration.py --mask_source ground_truth           # Use known patch location
    python restoration.py --mask_source detector               # Use saved detector masks

reqs:
    pip install torch torchvision opencv-python matplotlib tqdm
    Requires: ./models/best_model.pth, ./patches/patch_target14.pt, lmk if yall dont have it i can send it to yall
"""

import os
import argparse
import json
import random
import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

CONFIG = {
    "data_dir": "./data",
    "model_dir": "./models",
    "patch_dir": "./patches",
    "results_dir": "./results",
    "restoration_dir": "./results/restoration",
    "masks_dir": "./results/detector_masks",
    "img_size": 224,
    "num_classes": 43,
    "batch_size": 1,
    "target_class": 14,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "mask_dilation": 5,         
    "inpaint_radius": 3,      
}

GTSRB_CLASSES = {
    0: "Speed limit (20km/h)", 1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)", 3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)", 5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)", 7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)", 9: "No passing",
    10: "No passing (>3.5t)", 11: "Right-of-way at intersection",
    12: "Priority road", 13: "Yield", 14: "Stop",
    15: "No vehicles", 16: "No trucks (>3.5t)",
    17: "No entry", 18: "General caution",
    19: "Dangerous curve left", 20: "Dangerous curve right",
    21: "Double curve", 22: "Bumpy road",
    23: "Slippery road", 24: "Road narrows on right",
    25: "Road work", 26: "Traffic signals",
    27: "Pedestrians", 28: "Children crossing",
    29: "Bicycles crossing", 30: "Beware of ice/snow",
    31: "Wild animals crossing", 32: "End all limits",
    33: "Turn right ahead", 34: "Turn left ahead",
    35: "Ahead only", 36: "Go straight or right",
    37: "Go straight or left", 38: "Keep right",
    39: "Keep left", 40: "Roundabout mandatory",
    41: "End of no passing", 42: "End of no passing (>3.5t)",
}

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])

def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, CONFIG["num_classes"])
    model.load_state_dict(
        torch.load(
            os.path.join(CONFIG["model_dir"], "best_model.pth"),
            map_location=CONFIG["device"],
        )
    )
    model = model.to(CONFIG["device"])
    model.eval()
    return model

def tensor_to_uint8_image(tensor):
    mean = IMAGENET_MEAN.view(3, 1, 1)
    std = IMAGENET_STD.view(3, 1, 1)
    img = tensor.detach().cpu() * std + mean  
    img = img.clamp(0, 1).permute(1, 2, 0).numpy() 
    img = (img * 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img_bgr


def uint8_image_to_tensor(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)  # C, H, W
    tensor = (tensor - IMAGENET_MEAN.view(3, 1, 1)) / IMAGENET_STD.view(3, 1, 1)
    return tensor

def apply_patch_with_mask(image, patch):
    """
    this one will apply the adversarial patch at a random position and return both
    the patched image and the binary mask of where it was placed.

    for ground truths
    """
    _, C, H, W = image.shape
    patch_h, patch_w = patch.shape[1], patch.shape[2]
    margin_y = int(0.2 * H)
    margin_x = int(0.2 * W)
    max_y = max(margin_y, H - patch_h - margin_y)
    max_x = max(margin_x, W - patch_w - margin_x)
    y = random.randint(margin_y, max_y)
    x = random.randint(margin_x, max_x)

    patched = image.clone()
    patched[0, :, y:y+patch_h, x:x+patch_w] = patch

    mask = np.zeros((H, W), dtype=np.uint8)
    mask[y:y+patch_h, x:x+patch_w] = 255
    return patched, mask, (y, x, patch_h, patch_w)

def restore_telea(image_bgr, mask, radius=None):
    """
    Telea's Fast Marching inpainting. Propagates color inward from
    the mask boundary, weighted by distance.
    Good for: preserving smooth gradients.
    """
    if radius is None:
        radius = CONFIG["inpaint_radius"]
    return cv2.inpaint(image_bgr, mask, radius, cv2.INPAINT_TELEA)

def restore_navier_stokes(image_bgr, mask, radius=None):
    """
    Navier-Stokes inpainting. Treats the image as a fluid flow
    problem. Tends to preserve edges better than Telea.
    Good for: images with strong directional features.
    """
    if radius is None:
        radius = CONFIG["inpaint_radius"]
    return cv2.inpaint(image_bgr, mask, radius, cv2.INPAINT_NS)

def restore_mean_fill(image_bgr, mask):
    """
    baseline
    """
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(mask, kernel, iterations=2)
    boundary = dilated & ~mask

    if boundary.sum() > 0:
        boundary_pixels = image_bgr[boundary > 0]
        fill_color = boundary_pixels.mean(axis=0).astype(np.uint8)
    else:
        fill_color = image_bgr.mean(axis=(0, 1)).astype(np.uint8)

    result = image_bgr.copy()
    result[mask > 0] = fill_color
    return result


RESTORATION_METHODS = {
    "telea": restore_telea,
    "ns": restore_navier_stokes,
    "mean_fill": restore_mean_fill,
}

def prepare_mask(raw_mask, dilation_pixels=None):
    if dilation_pixels is None:
        dilation_pixels = CONFIG["mask_dilation"]

    if dilation_pixels > 0:
        kernel_size = 2 * dilation_pixels + 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.dilate(raw_mask, kernel, iterations=1)
    return raw_mask

#whole thing
def restore_image(patched_tensor, mask_np, method="telea"):
    patched_bgr = tensor_to_uint8_image(patched_tensor[0])
    mask_prepared = prepare_mask(mask_np)
    restore_fn = RESTORATION_METHODS[method]
    restored_bgr = restore_fn(patched_bgr, mask_prepared)
    restored_tensor = uint8_image_to_tensor(restored_bgr).unsqueeze(0)
    return restored_tensor, restored_bgr, patched_bgr, mask_prepared

def evaluate_restoration(model, test_loader, patch, method, num_images=None):
    model.eval()
    clean_correct = 0
    patched_correct = 0
    restored_correct = 0
    attack_success_before = 0
    attack_success_after = 0
    recovered = 0               
    still_fooled = 0             
    new_error = 0               
    total = 0
    target_class = CONFIG["target_class"]
    examples_to_save = []

    with torch.no_grad():
        for batch_idx, (image, label) in enumerate(tqdm(test_loader, desc=f"Method: {method}")):
            if num_images and batch_idx >= num_images:
                break

            label = int(label.item())
            image = image.to(CONFIG["device"])

            if label == target_class:
                continue
            clean_pred = int(model(image).argmax(dim=1).item())
            clean_correct += int(clean_pred == label)
            patched, mask, patch_pos = apply_patch_with_mask(image, patch)
            patched_pred = int(model(patched).argmax(dim=1).item())
            patched_correct += int(patched_pred == label)
            is_successful_attack = (patched_pred == target_class)
            attack_success_before += int(is_successful_attack)
            restored_tensor, restored_bgr, patched_bgr, mask_dilated = restore_image(
                patched, mask, method=method
            )
            restored_tensor = restored_tensor.to(CONFIG["device"])
            restored_pred = int(model(restored_tensor).argmax(dim=1).item())
            restored_correct += int(restored_pred == label)
            attack_success_after += int(restored_pred == target_class)
            if is_successful_attack:
                if restored_pred == label:
                    recovered += 1
                elif restored_pred == target_class:
                    still_fooled += 1
                else:
                    new_error += 1

            total += 1

            if len(examples_to_save) < 8 and is_successful_attack:
                examples_to_save.append({
                    "clean_bgr": tensor_to_uint8_image(image[0]),
                    "patched_bgr": patched_bgr,
                    "restored_bgr": restored_bgr,
                    "mask": mask_dilated,
                    "true_label": label,
                    "clean_pred": clean_pred,
                    "patched_pred": patched_pred,
                    "restored_pred": restored_pred,
                })

    results = {
        "method": method,
        "total_images": total,
        "clean_accuracy": clean_correct / total if total > 0 else 0,
        "patched_accuracy": patched_correct / total if total > 0 else 0,
        "restored_accuracy": restored_correct / total if total > 0 else 0,
        "attack_success_before": attack_success_before / total if total > 0 else 0,
        "attack_success_after": attack_success_after / total if total > 0 else 0,
        "successful_attacks": attack_success_before,
        "recovered_from_attack": recovered,
        "still_fooled": still_fooled,
        "new_error_after_restoration": new_error,
    }
    if attack_success_before > 0:
        results["recovery_rate"] = recovered / attack_success_before
        results["still_fooled_rate"] = still_fooled / attack_success_before
        results["new_error_rate"] = new_error / attack_success_before

    return results, examples_to_save

def visualize_examples(examples, method, save_path):
    """show clean | patched | mask | restored for several examples"""
    if not examples:
        print("no examples to visualize")
        return

    n = len(examples)
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.5 * n))
    if n == 1:
        axes = axes[None, :]

    for i, ex in enumerate(examples):
        clean_rgb = cv2.cvtColor(ex["clean_bgr"], cv2.COLOR_BGR2RGB)
        patched_rgb = cv2.cvtColor(ex["patched_bgr"], cv2.COLOR_BGR2RGB)
        restored_rgb = cv2.cvtColor(ex["restored_bgr"], cv2.COLOR_BGR2RGB)

        axes[i, 0].imshow(clean_rgb)
        axes[i, 0].set_title(
            f"Clean\nTrue: {GTSRB_CLASSES.get(ex['true_label'], '?')[:18]}\n"
            f"Pred: {GTSRB_CLASSES.get(ex['clean_pred'], '?')[:18]}",
            fontsize=8
        )
        axes[i, 0].axis("off")

        axes[i, 1].imshow(patched_rgb)
        color = "red" if ex["patched_pred"] == CONFIG["target_class"] else "orange"
        axes[i, 1].set_title(
            f"Patched\nPred: {GTSRB_CLASSES.get(ex['patched_pred'], '?')[:18]}",
            fontsize=8, color=color
        )
        axes[i, 1].axis("off")

        axes[i, 2].imshow(ex["mask"], cmap="gray")
        axes[i, 2].set_title("Dilated Mask", fontsize=8)
        axes[i, 2].axis("off")

        axes[i, 3].imshow(restored_rgb)
        if ex["restored_pred"] == ex["true_label"]:
            status = "RECOVERED"
            color = "green"
        elif ex["restored_pred"] == CONFIG["target_class"]:
            status = "still fooled"
            color = "red"
        else:
            status = "new error"
            color = "orange"
        axes[i, 3].set_title(
            f"Restored ({status})\nPred: {GTSRB_CLASSES.get(ex['restored_pred'], '?')[:18]}",
            fontsize=8, color=color
        )
        axes[i, 3].axis("off")

    plt.suptitle(f"Restoration via {method}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Examples saved to {save_path}")


def plot_comparison(all_results, save_path):
    methods = [r["method"] for r in all_results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    asr_before = all_results[0]["attack_success_before"] * 100
    asr_after = [r["attack_success_after"] * 100 for r in all_results]
    axes[0].bar(["No defense"] + methods, [asr_before] + asr_after,
                color=["gray"] + ["steelblue"] * len(methods))
    axes[0].set_ylabel("Attack Success Rate (%)")
    axes[0].set_title("Attack Success Rate")
    for tick in axes[0].get_xticklabels():
        tick.set_rotation(30)
        tick.set_ha("right")

    clean_acc = all_results[0]["clean_accuracy"] * 100
    restored_accs = [r["restored_accuracy"] * 100 for r in all_results]
    axes[1].bar(["Clean (ceiling)"] + methods, [clean_acc] + restored_accs,
                color=["green"] + ["steelblue"] * len(methods))
    axes[1].set_ylabel("Classification Accuracy (%)")
    axes[1].set_title("Accuracy After Restoration")
    for tick in axes[1].get_xticklabels():
        tick.set_rotation(30)
        tick.set_ha("right")

    width = 0.25
    x = np.arange(len(methods))
    rec = [r.get("recovery_rate", 0) * 100 for r in all_results]
    fooled = [r.get("still_fooled_rate", 0) * 100 for r in all_results]
    new_err = [r.get("new_error_rate", 0) * 100 for r in all_results]

    axes[2].bar(x - width, rec, width, label="Recovered", color="green")
    axes[2].bar(x, fooled, width, label="Still fooled", color="red")
    axes[2].bar(x + width, new_err, width, label="New error", color="orange")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(methods, rotation=30, ha="right")
    axes[2].set_ylabel("% of successful attacks")
    axes[2].set_title("What happens to attacked images after restoration")
    axes[2].legend(fontsize=9)

    plt.suptitle("Restoration Method Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Comparison plot saved to {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method", type=str, default="all",
        choices=["telea", "ns", "mean_fill", "all"],
        help="Restoration method to run (default: all three)"
    )
    parser.add_argument(
        "--patch", type=str, default="./patches/patch_target14.pt",
        help="Path to adversarial patch"
    )
    parser.add_argument(
        "--mask_dilation", type=int, default=None,
        help="Pixels to dilate the mask before inpainting (default: 5)"
    )
    parser.add_argument(
        "--num_images", type=int, default=None,
        help="Limit number of test images (useful for quick runs)"
    )
    args = parser.parse_args()

    if args.mask_dilation is not None:
        CONFIG["mask_dilation"] = args.mask_dilation

    os.makedirs(CONFIG["restoration_dir"], exist_ok=True)
    model = load_model()
    print(f"Device: {CONFIG['device']}")

    patch = torch.load(args.patch, map_location=CONFIG["device"])
    print(f"Patch loaded: {patch.shape}")
    transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_set = datasets.GTSRB(
        root=CONFIG["data_dir"], split="test",
        download=False, transform=transform,
    )
    test_loader = DataLoader(
        test_set, batch_size=1, shuffle=False, num_workers=0
    )

    if args.method == "all":
        methods = ["telea", "ns", "mean_fill"]
    else:
        methods = [args.method]

    all_results = []
    for method in methods:
        print(f"\n{'='*60}")
        print(f"Evaluating method: {method}")
        print(f"Mask dilation: {CONFIG['mask_dilation']} pixels")
        print(f"{'='*60}")

        results, examples = evaluate_restoration(
            model, test_loader, patch, method, args.num_images
        )
        all_results.append(results)

        print(f"\nResults for {method}:")
        print(f"  Clean accuracy:             {results['clean_accuracy']:.2%}")
        print(f"  Patched accuracy (no def):  {results['patched_accuracy']:.2%}")
        print(f"  Restored accuracy:          {results['restored_accuracy']:.2%}")
        print(f"  Attack success before:      {results['attack_success_before']:.2%}")
        print(f"  Attack success after:       {results['attack_success_after']:.2%}")
        print(f"  Successful attacks:         {results['successful_attacks']}")
        if results["successful_attacks"] > 0:
            print(f"    Recovered:                {results['recovery_rate']:.2%}")
            print(f"    Still fooled:             {results['still_fooled_rate']:.2%}")
            print(f"    New error:                {results['new_error_rate']:.2%}")

        viz_path = os.path.join(
            CONFIG["restoration_dir"], f"examples_{method}.png"
        )
        visualize_examples(examples, method, viz_path)

    results_path = os.path.join(CONFIG["restoration_dir"], "restoration_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to {results_path}")

    if len(methods) > 1:
        compare_path = os.path.join(CONFIG["restoration_dir"], "comparison.png")
        plot_comparison(all_results, compare_path)


if __name__ == "__main__":
    main()
