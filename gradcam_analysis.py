import os
import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

CONFIG = {
    "data_dir": "./data",
    "model_dir": "./models",
    "patch_dir": "./patches",
    "results_dir": "./results",
    "gradcam_dir": "./results/gradcam",
    "img_size": 224,
    "num_classes": 43,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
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
    """Load trained GTSRB classifier."""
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

class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model
        self.gradients = None
        self.activations = None

        if target_layer is None:
            target_layer = model.layer4[-1].conv2

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image, target_class=None):

        self.model.eval()
        image = image.to(CONFIG["device"])
        image.requires_grad_(True)
        output = self.model(image)
        probs = F.softmax(output, dim=1)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        confidence = probs[0, target_class].item()
        self.model.zero_grad()
        score = output[0, target_class]
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True) 
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(CONFIG["img_size"], CONFIG["img_size"]),
                            mode="bilinear", align_corners=False)
      
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam, target_class, confidence

def compute_spatial_entropy(heatmap):
    flat = heatmap.flatten()
    flat = flat / (flat.sum() + 1e-10)
    flat = flat[flat > 0]  

    entropy = -np.sum(flat * np.log2(flat + 1e-10))
    return entropy

def compute_concentration_ratio(heatmap, top_fraction=0.1):
    flat = heatmap.flatten()
    total = flat.sum() + 1e-10 
    sorted_vals = np.sort(flat)[::-1]
    num_top = max(1, int(len(sorted_vals) * top_fraction))
    top_sum = sorted_vals[:num_top].sum()
    return top_sum / total

def apply_patch(image, patch):
    _, C, H, W = image.shape
    patch_h, patch_w = patch.shape[1], patch.shape[2]
    y = (H - patch_h) // 2
    x = (W - patch_w) // 2
    patched = image.clone()
    patched[0, :, y:y+patch_h, x:x+patch_w] = patch
    return patched, (y, x)

def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = tensor.cpu() * std + mean
    return img.detach().clamp(0, 1).permute(1, 2, 0).numpy()


def overlay_heatmap(image_np, heatmap, alpha=0.4):
    colormap = matplotlib.colormaps["jet"]
    heatmap_colored = colormap(heatmap)[:, :, :3]  
    overlay = (1 - alpha) * image_np + alpha * heatmap_colored
    return np.clip(overlay, 0, 1)


def visualize_comparison(examples, save_path):
    n = len(examples)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))

    if n == 1:
        axes = axes.reshape(1, -1)

    for i, ex in enumerate(examples):    
        axes[i, 0].imshow(ex["clean_img"])
        axes[i, 0].set_title(
            f"Clean\nPred: {GTSRB_CLASSES.get(ex['clean_pred'], '?')[:25]}\n"
            f"Conf: {ex['clean_conf']:.1%}",
            fontsize=8
        )
        axes[i, 0].axis("off")     
        axes[i, 1].imshow(ex["clean_overlay"])
        axes[i, 1].set_title(
            f"Clean Attention\n"
            f"Entropy: {ex['clean_entropy']:.2f}  "
            f"Conc: {ex['clean_concentration']:.2f}",
            fontsize=8
        )
        axes[i, 1].axis("off")  
        axes[i, 2].imshow(ex["patched_img"])
        pred_name = GTSRB_CLASSES.get(ex["patched_pred"], "?")[:25]
        color = "red" if ex["patched_pred"] != ex["true_label"] else "green"
        axes[i, 2].set_title(
            f"Patched\nPred: {pred_name}\n"
            f"Conf: {ex['patched_conf']:.1%}",
            fontsize=8, color=color
        )
        axes[i, 2].axis("off")    
        axes[i, 3].imshow(ex["patched_overlay"])
        axes[i, 3].set_title(
            f"Patched Attention\n"
            f"Entropy: {ex['patched_entropy']:.2f}  "
            f"Conc: {ex['patched_concentration']:.2f}",
            fontsize=8
        )
        axes[i, 3].axis("off")  
        axes[i, 0].set_ylabel(
            GTSRB_CLASSES.get(ex["true_label"], "?")[:20],
            fontsize=9, rotation=90, labelpad=10
        )

    plt.suptitle(
        "Grad-CAM Analysis: Clean vs Patched Attention Maps",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Comparison saved to {save_path}")


def visualize_metrics_distribution(all_clean_metrics, all_patched_metrics, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))  
    axes[0].hist(all_clean_metrics["entropy"], bins=30, alpha=0.6,
                 label="Clean", color="blue")
    axes[0].hist(all_patched_metrics["entropy"], bins=30, alpha=0.6,
                 label="Patched", color="red")
    axes[0].set_xlabel("Spatial Entropy")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Attention Entropy Distribution")
    axes[0].legend()  
    axes[1].hist(all_clean_metrics["concentration"], bins=30, alpha=0.6,
                 label="Clean", color="blue")
    axes[1].hist(all_patched_metrics["concentration"], bins=30, alpha=0.6,
                 label="Patched", color="red")
    axes[1].set_xlabel("Concentration Ratio (top 10%)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Attention Concentration Distribution")
    axes[1].legend()
    plt.suptitle(
        "Clean vs Patched: Attention Metric Distributions",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Metrics distribution saved to {save_path}")

def main():
    parser = argparse.ArgumentParser(description="PatchLens Grad-CAM Analysis")
    parser.add_argument(
        "--patch", type=str, default="./patches/patch_target14.pt",
        help="Path to adversarial patch tensor"
    )
    parser.add_argument(
        "--num_examples", type=int, default=8,
        help="Number of example comparisons to visualize"
    )
    parser.add_argument(
        "--num_metrics", type=int, default=200,
        help="Number of images for metrics distribution"
    )
    args = parser.parse_args()
    os.makedirs(CONFIG["gradcam_dir"], exist_ok=True) 
    model = load_model()
    print(f"Device: {CONFIG['device']}")
    patch = torch.load(args.patch, map_location=CONFIG["device"])
    print(f"Patch loaded: {patch.shape}")

    gradcam = GradCAM(model) 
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
        test_set, batch_size=1, shuffle=True, num_workers=0
    )
  
    print(f"\nGenerating {args.num_examples} visual comparisons...")
    examples = []
    seen_classes = set()
    target_class = 14  

    for images, labels in test_loader:
        label = labels.item()
        if label == target_class or label in seen_classes:
            continue

        image = images.to(CONFIG["device"]) 
        clean_cam, clean_pred, clean_conf = gradcam.generate(image)  
        patched_image, patch_loc = apply_patch(image, patch) 
        patched_cam, patched_pred, patched_conf = gradcam.generate(patched_image) 
        clean_entropy = compute_spatial_entropy(clean_cam)
        clean_conc = compute_concentration_ratio(clean_cam)
        patched_entropy = compute_spatial_entropy(patched_cam)
        patched_conc = compute_concentration_ratio(patched_cam)
        clean_img_np = denormalize(images[0])
        patched_img_np = denormalize(patched_image[0])
        examples.append({
            "true_label": label,
            "clean_img": clean_img_np,
            "clean_overlay": overlay_heatmap(clean_img_np, clean_cam),
            "clean_pred": clean_pred,
            "clean_conf": clean_conf,
            "clean_entropy": clean_entropy,
            "clean_concentration": clean_conc,
            "patched_img": patched_img_np,
            "patched_overlay": overlay_heatmap(patched_img_np, patched_cam),
            "patched_pred": patched_pred,
            "patched_conf": patched_conf,
            "patched_entropy": patched_entropy,
            "patched_concentration": patched_conc,
        })
        seen_classes.add(label)

        if len(examples) >= args.num_examples:
            break
  
    visualize_comparison(
        examples,
        os.path.join(CONFIG["gradcam_dir"], "clean_vs_patched.png")
    )
    print("\nMetrics Summary (examples):")
    print(f"  {'Condition':<12} {'Entropy':>10} {'Concentration':>15}")
    print(f"  {'-'*40}")
    clean_ent = np.mean([e["clean_entropy"] for e in examples])
    clean_con = np.mean([e["clean_concentration"] for e in examples])
    patch_ent = np.mean([e["patched_entropy"] for e in examples])
    patch_con = np.mean([e["patched_concentration"] for e in examples])
    print(f"  {'Clean':<12} {clean_ent:>10.3f} {clean_con:>15.3f}")
    print(f"  {'Patched':<12} {patch_ent:>10.3f} {patch_con:>15.3f}")
    print(f"\nComputing metrics over {args.num_metrics} images...")
    all_clean = {"entropy": [], "concentration": []}
    all_patched = {"entropy": [], "concentration": []}
    count = 0

    for images, labels in test_loader:
        if labels.item() == target_class:
            continue

        image = images.to(CONFIG["device"]) 
        clean_cam, _, _ = gradcam.generate(image)
        all_clean["entropy"].append(compute_spatial_entropy(clean_cam))
        all_clean["concentration"].append(compute_concentration_ratio(clean_cam))   
        patched_image, _ = apply_patch(image, patch)
        patched_cam, _, _ = gradcam.generate(patched_image)
        all_patched["entropy"].append(compute_spatial_entropy(patched_cam))
        all_patched["concentration"].append(compute_concentration_ratio(patched_cam))
        count += 1
        if count >= args.num_metrics:
            break
  
    visualize_metrics_distribution(
        all_clean, all_patched,
        os.path.join(CONFIG["gradcam_dir"], "metrics_distribution.png")
    )
 
    print(f"\nMetrics Distribution ({count} images):")
    print(f"  Spatial Entropy:")
    print(f"    Clean:   mean={np.mean(all_clean['entropy']):.3f}  "
          f"std={np.std(all_clean['entropy']):.3f}")
    print(f"    Patched: mean={np.mean(all_patched['entropy']):.3f}  "
          f"std={np.std(all_patched['entropy']):.3f}")
    print(f"  Concentration Ratio:")
    print(f"    Clean:   mean={np.mean(all_clean['concentration']):.3f}  "
          f"std={np.std(all_clean['concentration']):.3f}")
    print(f"    Patched: mean={np.mean(all_patched['concentration']):.3f}  "
          f"std={np.std(all_patched['concentration']):.3f}")
    ent_gap = np.mean(all_clean["entropy"]) - np.mean(all_patched["entropy"])
    conc_gap = np.mean(all_patched["concentration"]) - np.mean(all_clean["concentration"])
    print(f"\n  Entropy gap (clean - patched): {ent_gap:.3f}")
    print(f"  Concentration gap (patched - clean): {conc_gap:.3f}")

    if ent_gap > 0 and conc_gap > 0:
        print("  -> Patched images show LOWER entropy and HIGHER concentration")
        print("  -> This supports using attention metrics for detection!")
    else:
        print("  -> Metrics overlap significantly, detection may be challenging")

    print(f"\nAll results saved to {CONFIG['gradcam_dir']}/")

if __name__ == "__main__":
    main()
