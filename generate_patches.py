import os
import argparse
import json
import random
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import matplotlib.pyplot as plt

CONFIG = {
    "data_dir": "./data",
    "model_dir": "./models",
    "results_dir": "./results",
    "patch_dir": "./patches",
    "img_size": 224,
    "num_classes": 43,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "patch_size_ratio": 0.3,    
    "num_steps": 1000,          
    "batch_size": 16,          
    "lr": 0.02,                
    "eot_samples": 3,           
    "eot_rotation": 20,        
    "eot_scale_min": 0.85,    
    "eot_scale_max": 1.15,     
    "eot_brightness": 0.2,     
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

def load_model():
    """Load the trained GTSRB classifier."""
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

def batch_rotate(images, max_angle):
    B = images.size(0)
    angles = torch.empty(B, device=images.device).uniform_(-max_angle, max_angle)
    angles_rad = angles * (math.pi / 180.0)
    cos_a = torch.cos(angles_rad)
    sin_a = torch.sin(angles_rad)
    theta = torch.zeros(B, 2, 3, device=images.device)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    grid = F.affine_grid(theta, images.size(), align_corners=False)
    return F.grid_sample(images, grid, align_corners=False, padding_mode="zeros")


def batch_brightness(images, max_shift):
    B = images.size(0)
    factors = torch.empty(B, 1, 1, 1, device=images.device).uniform_(
        1.0 - max_shift, 1.0 + max_shift
    )
    return images * factors


def batch_scale(images, scale_min, scale_max, target_size):
    scale = random.uniform(scale_min, scale_max)
    new_size = int(target_size * scale)

    scaled = F.interpolate(images, size=(new_size, new_size), mode="bilinear",
                           align_corners=False)

    if new_size >= target_size:
        offset = (new_size - target_size) // 2
        return scaled[:, :, offset:offset+target_size, offset:offset+target_size]
    else:
        pad = (target_size - new_size) // 2
        return F.pad(scaled, [pad, target_size - new_size - pad,
                              pad, target_size - new_size - pad])


def apply_eot_transform(images):
    images = batch_rotate(images, CONFIG["eot_rotation"])
    images = batch_brightness(images, CONFIG["eot_brightness"])
    images = batch_scale(images, CONFIG["eot_scale_min"], CONFIG["eot_scale_max"],
                         CONFIG["img_size"])
    return images

def apply_patch(images, patch, locations=None):
    B, C, H, W = images.shape
    patch_h, patch_w = patch.shape[1], patch.shape[2]
    patched = images.clone()

    if locations is None:
        locations = []
        margin_y = int(0.2 * H)
        margin_x = int(0.2 * W)
        max_y = max(margin_y, H - patch_h - margin_y)
        max_x = max(margin_x, W - patch_w - margin_x)
        for _ in range(B):
            y = random.randint(margin_y, max_y)
            x = random.randint(margin_x, max_x)
            locations.append((y, x))

    for i, (y, x) in enumerate(locations):
        patched[i, :, y:y+patch_h, x:x+patch_w] = patch

    return patched, locations

def generate_patch(model, train_loader, target_class, patch_size_ratio=None):
    if patch_size_ratio is None:
        patch_size_ratio = CONFIG["patch_size_ratio"]

    patch_size = int(CONFIG["img_size"] * patch_size_ratio)
    print(f"\nGenerating patch:")
    print(f"  Target class: {target_class} ({GTSRB_CLASSES.get(target_class, '?')})")
    print(f"  Patch size: {patch_size}x{patch_size} pixels ({patch_size_ratio*100:.0f}% of image)")
    print(f"  EoT samples per step: {CONFIG['eot_samples']}")
    print(f"  Optimization steps: {CONFIG['num_steps']}")
    print(f"  Device: {CONFIG['device']}")
    patch = torch.randn(3, patch_size, patch_size, device=CONFIG["device"]) * 0.1
    patch.requires_grad_(True)
    optimizer = optim.Adam([patch], lr=CONFIG["lr"])
    criterion = nn.CrossEntropyLoss()
    history = {"loss": [], "success_rate": []}
    data_iter = iter(train_loader)

    for step in tqdm(range(CONFIG["num_steps"]), desc="Optimizing patch"):
        try:
            images, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            images, labels = next(data_iter)
        images = images.to(CONFIG["device"])
        target_labels = torch.full(
            (images.size(0),), target_class,
            dtype=torch.long, device=CONFIG["device"]
        )
        total_loss = 0
        total_correct = 0
        total_count = 0

        for _ in range(CONFIG["eot_samples"]):
            patched_images, _ = apply_patch(images, patch)
            patched_images = apply_eot_transform(patched_images)
            outputs = model(patched_images)
            loss = criterion(outputs, target_labels)
            total_loss += loss

            with torch.no_grad():
                _, predicted = outputs.max(1)
                total_correct += (predicted == target_class).sum().item()
                total_count += images.size(0)
        avg_loss = total_loss / CONFIG["eot_samples"]
        optimizer.zero_grad()
        avg_loss.backward()
        optimizer.step()

        with torch.no_grad():
            patch.clamp_(-2.5, 2.5)
        success_rate = total_correct / total_count
        history["loss"].append(avg_loss.item())
        history["success_rate"].append(success_rate)

        if (step + 1) % 100 == 0:
            tqdm.write(
                f"  Step {step+1}/{CONFIG['num_steps']}  "
                f"Loss: {avg_loss.item():.4f}  "
                f"Success rate: {success_rate:.2%}"
            )

    return patch.detach(), history

def evaluate_attack(model, test_loader, patch, target_class):
    """Evaluate the adversarial patch on the test set."""
    model.eval()
    total = 0
    attack_success = 0
    original_correct = 0
    class_success = {}

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating attack"):
            images = images.to(CONFIG["device"])
            labels = labels.to(CONFIG["device"])
            mask = labels != target_class
            if mask.sum() == 0:
                continue

            images = images[mask]
            labels = labels[mask]
            orig_outputs = model(images)
            _, orig_preds = orig_outputs.max(1)
            original_correct += (orig_preds == labels).sum().item()
            patched_images, _ = apply_patch(images, patch)
            outputs = model(patched_images)
            _, predicted = outputs.max(1)

            attack_success += (predicted == target_class).sum().item()
            total += images.size(0)

            for i in range(labels.size(0)):
                src = labels[i].item()
                hit = (predicted[i] == target_class)
                if src not in class_success:
                    class_success[src] = {"total": 0, "success": 0}
                class_success[src]["total"] += 1
                if hit:
                    class_success[src]["success"] += 1

    asr = attack_success / total if total > 0 else 0
    clean_acc = original_correct / total if total > 0 else 0

    print(f"\nAttack Results:")
    print(f"  Target class: {target_class} ({GTSRB_CLASSES.get(target_class, '?')})")
    print(f"  Images tested: {total}")
    print(f"  Clean accuracy (no patch): {clean_acc:.2%}")
    print(f"  Attack success rate: {asr:.2%}")

    per_class_asr = {
        cls: d["success"] / d["total"]
        for cls, d in class_success.items()
        if d["total"] >= 10
    }
    sorted_classes = sorted(per_class_asr.items(), key=lambda x: x[1], reverse=True)

    print(f"\n  Most vulnerable classes:")
    for cls, rate in sorted_classes[:5]:
        name = GTSRB_CLASSES.get(cls, f"Class {cls}")
        print(f"    {name}: {rate:.2%}")

    print(f"\n  Most resistant classes:")
    for cls, rate in sorted_classes[-5:]:
        name = GTSRB_CLASSES.get(cls, f"Class {cls}")
        print(f"    {name}: {rate:.2%}")

    results = {
        "target_class": target_class,
        "target_name": GTSRB_CLASSES.get(target_class, "?"),
        "total_images": total,
        "clean_accuracy": clean_acc,
        "attack_success_rate": asr,
        "per_class_asr": {str(k): v for k, v in per_class_asr.items()},
    }
    return results

def visualize_patch(patch, target_class, history):
    """Save the patch image and training curves."""
    os.makedirs(CONFIG["patch_dir"], exist_ok=True)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(patch.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(patch.device)
    patch_vis = (patch * std + mean).clamp(0, 1).cpu().permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(patch_vis)
    axes[0].set_title(f"Adversarial Patch\nTarget: {GTSRB_CLASSES.get(target_class, '?')}")
    axes[0].axis("off")

    axes[1].plot(history["loss"])
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Optimization Loss")

    axes[2].plot(history["success_rate"])
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Success Rate")
    axes[2].set_title("Attack Success Rate (Training)")

    plt.tight_layout()
    save_path = os.path.join(
        CONFIG["patch_dir"], f"patch_target{target_class}_training.png"
    )
    plt.savefig(save_path, dpi=150)
    print(f"Training visualization saved to {save_path}")


def visualize_examples(model, test_loader, patch, target_class, num_examples=8):
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    examples = []
    seen_classes = set()

    with torch.no_grad():
        for images, labels in test_loader:
            for i in range(images.size(0)):
                label = labels[i].item()
                if label != target_class and label not in seen_classes:
                    img = images[i:i+1].to(CONFIG["device"])
                    patched, _ = apply_patch(img, patch)

                    orig_pred = model(img).argmax(1).item()
                    patch_pred = model(patched).argmax(1).item()

                    img_vis = (images[i] * std.view(3,1,1) + mean.view(3,1,1)
                               ).clamp(0, 1).permute(1, 2, 0).numpy()
                    patch_vis = (patched[0].cpu() * std.view(3,1,1) + mean.view(3,1,1)
                                 ).clamp(0, 1).permute(1, 2, 0).numpy()

                    examples.append({
                        "clean": img_vis,
                        "patched": patch_vis,
                        "true_label": label,
                        "orig_pred": orig_pred,
                        "patch_pred": patch_pred,
                    })
                    seen_classes.add(label)

                if len(examples) >= num_examples:
                    break
            if len(examples) >= num_examples:
                break

    fig, axes = plt.subplots(2, num_examples, figsize=(3 * num_examples, 6))
    for i, ex in enumerate(examples):
        axes[0, i].imshow(ex["clean"])
        true_name = GTSRB_CLASSES.get(ex["true_label"], "?")[:20]
        pred_name = GTSRB_CLASSES.get(ex["orig_pred"], "?")[:20]
        axes[0, i].set_title(f"True: {true_name}\nPred: {pred_name}", fontsize=7)
        axes[0, i].axis("off")

        axes[1, i].imshow(ex["patched"])
        patch_pred_name = GTSRB_CLASSES.get(ex["patch_pred"], "?")[:20]
        color = "red" if ex["patch_pred"] == target_class else "orange"
        axes[1, i].set_title(f"Pred: {patch_pred_name}", fontsize=7, color=color)
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Clean", fontsize=12)
    axes[1, 0].set_ylabel("Patched", fontsize=12)

    plt.suptitle(
        f"Attack Examples (Target: {GTSRB_CLASSES.get(target_class, '?')})",
        fontsize=12
    )
    plt.tight_layout()
    save_path = os.path.join(
        CONFIG["patch_dir"], f"patch_target{target_class}_examples.png"
    )
    plt.savefig(save_path, dpi=150)
    print(f"Example visualization saved to {save_path}")

def main():
    parser = argparse.ArgumentParser(description="PatchLens Patch Generation")
    parser.add_argument(
        "--target_class", type=int, default=14,
        help="Target class (0-42). Default: 14 (Stop)"
    )
    parser.add_argument(
        "--patch_size", type=float, default=None,
        help="Patch size as fraction of image (default: 0.3)"
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help="Number of optimization steps (default: 1000)"
    )
    args = parser.parse_args()

    if args.patch_size is not None:
        CONFIG["patch_size_ratio"] = args.patch_size
    if args.steps is not None:
        CONFIG["num_steps"] = args.steps

    os.makedirs(CONFIG["patch_dir"], exist_ok=True)
    os.makedirs(CONFIG["results_dir"], exist_ok=True)
    model = load_model()
    print(f"Device: {CONFIG['device']}")
    if CONFIG["device"] == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    print("Loading GTSRB dataset...")
    train_set = datasets.GTSRB(
        root=CONFIG["data_dir"], split="train",
        download=False, transform=transform,
    )
    test_set = datasets.GTSRB(
        root=CONFIG["data_dir"], split="test",
        download=False, transform=transform,
    )

    subset_size = min(5000, len(train_set))
    indices = random.sample(range(len(train_set)), subset_size)
    train_subset = Subset(train_set, indices)
    train_loader = DataLoader(
        train_subset, batch_size=CONFIG["batch_size"],
        shuffle=True, num_workers=0, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=CONFIG["batch_size"],
        shuffle=False, num_workers=0, pin_memory=True,
    )

    patch, history = generate_patch(
        model, train_loader, args.target_class, CONFIG["patch_size_ratio"]
    )

    patch_path = os.path.join(
        CONFIG["patch_dir"], f"patch_target{args.target_class}.pt"
    )
    torch.save(patch.cpu(), patch_path)
    print(f"\nPatch saved to {patch_path}")
    visualize_patch(patch, args.target_class, history)
    results = evaluate_attack(model, test_loader, patch, args.target_class)
    visualize_examples(model, test_loader, patch, args.target_class)
    results_path = os.path.join(
        CONFIG["results_dir"], f"attack_results_target{args.target_class}.json"
    )
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")

if __name__ == "__main__":
    main()
