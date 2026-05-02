import os
import io
import argparse
import json
import random
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np


CONFIG = {
    "data_dir": "./data",
    "model_dir": "./models",
    "results_dir": "./results",
    "img_size": 224,
    "num_classes": 43,
    "batch_size": 16,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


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


def apply_patch(images, patch):
    B, C, H, W = images.shape
    patch_h, patch_w = patch.shape[1], patch.shape[2]
    margin_y = int(0.2 * H)
    margin_x = int(0.2 * W)
    max_y = max(margin_y, H - patch_h - margin_y)
    max_x = max(margin_x, W - patch_w - margin_x)
    patched = images.clone()
    for i in range(B):
        y = random.randint(margin_y, max_y)
        x = random.randint(margin_x, max_x)
        patched[i, :, y:y+patch_h, x:x+patch_w] = patch
    return patched


def defense_none(images):
    return images


def defense_gaussian_blur(images, kernel_size=7):
    return TF.gaussian_blur(images, kernel_size=kernel_size)


def defense_jpeg_compress(images, quality=25):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(images.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(images.device)

    compressed = []
    for img in images:
        img_denorm = (img.cpu() * std.cpu().squeeze(0) + mean.cpu().squeeze(0)).clamp(0, 1)
        pil_img = TF.to_pil_image(img_denorm)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        pil_compressed = Image.open(buffer).convert("RGB")
        tensor_img = TF.to_tensor(pil_compressed)
        tensor_img = TF.normalize(tensor_img, mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])
        compressed.append(tensor_img)

    return torch.stack(compressed).to(images.device)


def evaluate_defense(model, test_loader, patch, target_class, defense_fn, defense_name):
    model.eval()
    patch_total = 0
    attack_success = 0
    clean_total = 0
    clean_correct = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"  {defense_name}", leave=False):
            images = images.to(CONFIG["device"])
            labels = labels.to(CONFIG["device"])

            clean_defended = defense_fn(images)
            clean_preds = model(clean_defended).argmax(dim=1)
            clean_correct += (clean_preds == labels).sum().item()
            clean_total += labels.size(0)

            mask = labels != target_class
            if mask.sum() == 0:
                continue

            patch_images = images[mask]
            patched = apply_patch(patch_images, patch)
            patched_defended = defense_fn(patched)
            patched_preds = model(patched_defended).argmax(dim=1)
            attack_success += (patched_preds == target_class).sum().item()
            patch_total += patch_images.size(0)

    asr = attack_success / patch_total if patch_total > 0 else 0
    clean_acc = clean_correct / clean_total if clean_total > 0 else 0

    return {
        "defense": defense_name,
        "attack_success_rate": asr,
        "clean_accuracy": clean_acc,
        "patched_images_tested": patch_total,
        "clean_images_tested": clean_total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch", type=str, default="./patches/patch_target14.pt")
    args = parser.parse_args()

    model = load_model()
    print(f"Device: {CONFIG['device']}")

    patch = torch.load(args.patch, map_location=CONFIG["device"])
    print(f"Patch loaded: {patch.shape}")
    target_class = 14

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
        test_set, batch_size=CONFIG["batch_size"],
        shuffle=False, num_workers=0, pin_memory=True,
    )

    defenses = [
        ("No defense", defense_none),
        ("Gaussian blur (k=5)", lambda x: defense_gaussian_blur(x, kernel_size=5)),
        ("Gaussian blur (k=7)", lambda x: defense_gaussian_blur(x, kernel_size=7)),
        ("Gaussian blur (k=11)", lambda x: defense_gaussian_blur(x, kernel_size=11)),
        ("JPEG compression (q=50)", lambda x: defense_jpeg_compress(x, quality=50)),
        ("JPEG compression (q=25)", lambda x: defense_jpeg_compress(x, quality=25)),
        ("JPEG compression (q=10)", lambda x: defense_jpeg_compress(x, quality=10)),
    ]

    print(f"\nEvaluating {len(defenses)} defenses...\n")
    all_results = []

    for name, fn in defenses:
        result = evaluate_defense(model, test_loader, patch, target_class, fn, name)
        all_results.append(result)
        print(f"  {name:<30} ASR: {result['attack_success_rate']:.2%}  "
              f"Clean Acc: {result['clean_accuracy']:.2%}")

    print(f"\n{'='*65}")
    print(f"  {'Defense':<30} {'Attack Success':>15} {'Clean Acc':>12}")
    print(f"  {'-'*60}")
    for r in all_results:
        print(f"  {r['defense']:<30} {r['attack_success_rate']:>14.2%} "
              f"{r['clean_accuracy']:>12.2%}")
    print(f"{'='*65}")

    results_path = os.path.join(CONFIG["results_dir"], "baseline_defenses.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    names = [r["defense"] for r in all_results]
    asrs = [r["attack_success_rate"] for r in all_results]
    accs = [r["clean_accuracy"] for r in all_results]

    x = range(len(names))
    ax1.bar(x, [a * 100 for a in asrs], color=["gray"] + ["steelblue"] * 6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("Attack Success Rate (%)")
    ax1.set_title("Attack Success Rate (lower = better defense)")

    ax2.bar(x, [a * 100 for a in accs], color=["gray"] + ["steelblue"] * 6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("Clean Accuracy (%)")
    ax2.set_title("Clean Accuracy (higher = less degradation)")

    plt.suptitle("Baseline Defense Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plot_path = os.path.join(CONFIG["results_dir"], "baseline_defenses.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {plot_path}")


if __name__ == "__main__":
    main()
