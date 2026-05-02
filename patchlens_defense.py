from __future__ import annotations
import argparse
import json
import math
import os
import pickle
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from skimage.restoration import denoise_tv_chambolle
from skimage.restoration import inpaint as sk_inpaint
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm


MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


CONFIG = {
    "root_dir": os.path.dirname(__file__),
    "data_dir": os.path.join(os.path.dirname(__file__), "data"),
    "model_dir": os.path.join(os.path.dirname(__file__), "models"),
    "results_dir": os.path.join(os.path.dirname(__file__), "Results"),
    "patch_dir": os.path.join(os.path.dirname(__file__), "patches"),
    "defense_dir": os.path.join(os.path.dirname(__file__), "Results", "defense"),
    "img_size": 224,
    "num_classes": 43,
    "target_class": 14,
    "batch_size": 32,
    "patch_train_batch_size": 16,
    "num_workers": 0,
    "attack_subset_size": 3000,
    "patch_size_ratio": 0.30,
    "patch_steps": 300,
    "patch_lr": 0.02,
    "eot_samples": 3,
    "eot_rotation": 20.0,
    "eot_scale_min": 0.85,
    "eot_scale_max": 1.15,
    "eot_brightness": 0.20,
    "calibration_clean": 200,
    "calibration_patched": 200,
    "evaluation_images": 1500,
    "detector_max_fpr": 0.03,
    "detector_min_area": 0.012,
    "detector_max_area": 0.18,
    "mask_dilation": 4,
    "diffusion_steps": 10,
    "diffusion_sigma": 1.25,
    "tv_weight": 0.03,
    "seed": 42,
}


GTSRB_CLASSES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing (>3.5t)",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "No trucks (>3.5t)",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End all limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing (>3.5t)",
}


@dataclass
class DetectorPrediction:
    probability: float
    flagged: bool
    mask: np.ndarray
    features: Dict[str, float]
    target_class: int
    confidence: float
    target_probability: float
    cam: np.ndarray


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs() -> None:
    for path in (
        CONFIG["data_dir"],
        CONFIG["model_dir"],
        CONFIG["results_dir"],
        CONFIG["patch_dir"],
        CONFIG["defense_dir"],
    ):
        os.makedirs(path, exist_ok=True)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available in the current torch build; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN.flatten().tolist(), std=STD.flatten().tolist()),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN.flatten().tolist(), std=STD.flatten().tolist()),
        ]
    )
    return train_transform, eval_transform


def resolve_model_path(user_path: Optional[str]) -> str:
    if user_path and os.path.exists(user_path):
        return user_path

    candidates = [
        os.path.join(CONFIG["model_dir"], "best_model.pth"),
        os.path.join(CONFIG["results_dir"], "best_model.pth"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Could not find best_model.pth. Expected it in ./models or ./Results."
    )


def build_model(model_path: str, device: torch.device) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, CONFIG["num_classes"])
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def denormalize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    mean = MEAN.to(tensor.device)
    std = STD.to(tensor.device)
    return (tensor * std + mean).clamp(0.0, 1.0)


def tensor_to_numpy_image(tensor: torch.Tensor) -> np.ndarray:
    image = denormalize_tensor(tensor.detach().cpu())
    return image.permute(1, 2, 0).numpy()


def numpy_to_tensor_image(image_np: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float()
    tensor = (tensor - MEAN) / STD
    return tensor.unsqueeze(0).to(device)


def grayscale(image_np: np.ndarray) -> np.ndarray:
    return 0.2989 * image_np[..., 0] + 0.5870 * image_np[..., 1] + 0.1140 * image_np[..., 2]


def random_patch_locations(
    batch_size: int,
    image_size: int,
    patch_size: int,
    central_fraction: float = 0.6,
) -> List[Tuple[int, int]]:
    margin = int((1.0 - central_fraction) * image_size / 2.0)
    low = margin
    high = image_size - patch_size - margin
    high = max(low, high)
    return [
        (
            random.randint(low, high),
            random.randint(low, high),
        )
        for _ in range(batch_size)
    ]


def apply_patch_batch(
    images: torch.Tensor,
    patch: torch.Tensor,
    locations: Optional[Sequence[Tuple[int, int]]] = None,
    return_mask: bool = False,
) -> Tuple[torch.Tensor, Sequence[Tuple[int, int]], Optional[torch.Tensor]]:
    batch_size, _, height, width = images.shape
    patch_h, patch_w = patch.shape[1], patch.shape[2]
    patched = images.clone()
    if locations is None:
        locations = random_patch_locations(batch_size, height, patch_h)

    mask = None
    if return_mask:
        mask = torch.zeros((batch_size, 1, height, width), dtype=torch.float32, device=images.device)

    for idx, (y, x) in enumerate(locations):
        patched[idx, :, y : y + patch_h, x : x + patch_w] = patch
        if mask is not None:
            mask[idx, :, y : y + patch_h, x : x + patch_w] = 1.0

    return patched, locations, mask


def batch_rotate(images: torch.Tensor, max_angle: float) -> torch.Tensor:
    batch_size = images.size(0)
    angles = torch.empty(batch_size, device=images.device).uniform_(-max_angle, max_angle)
    angles_rad = angles * (math.pi / 180.0)
    cos_a = torch.cos(angles_rad)
    sin_a = torch.sin(angles_rad)
    theta = torch.zeros(batch_size, 2, 3, device=images.device)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    grid = F.affine_grid(theta, images.size(), align_corners=False)
    return F.grid_sample(images, grid, align_corners=False, padding_mode="zeros")


def batch_brightness(images: torch.Tensor, max_shift: float) -> torch.Tensor:
    factors = torch.empty(images.size(0), 1, 1, 1, device=images.device).uniform_(
        1.0 - max_shift, 1.0 + max_shift
    )
    return images * factors


def batch_scale(
    images: torch.Tensor, scale_min: float, scale_max: float, target_size: int
) -> torch.Tensor:
    scale = random.uniform(scale_min, scale_max)
    new_size = max(4, int(round(target_size * scale)))
    scaled = F.interpolate(images, size=(new_size, new_size), mode="bilinear", align_corners=False)
    if new_size >= target_size:
        offset = (new_size - target_size) // 2
        return scaled[:, :, offset : offset + target_size, offset : offset + target_size]
    pad = (target_size - new_size) // 2
    pad_config = [pad, target_size - new_size - pad, pad, target_size - new_size - pad]
    return F.pad(scaled, pad_config)


def apply_eot(images: torch.Tensor) -> torch.Tensor:
    images = batch_rotate(images, CONFIG["eot_rotation"])
    images = batch_brightness(images, CONFIG["eot_brightness"])
    images = batch_scale(
        images,
        CONFIG["eot_scale_min"],
        CONFIG["eot_scale_max"],
        CONFIG["img_size"],
    )
    return images


def load_datasets(download: bool = True) -> Tuple[datasets.GTSRB, datasets.GTSRB]:
    train_transform, eval_transform = get_transforms()
    train_set = datasets.GTSRB(
        root=CONFIG["data_dir"],
        split="train",
        download=download,
        transform=train_transform,
    )
    test_set = datasets.GTSRB(
        root=CONFIG["data_dir"],
        split="test",
        download=download,
        transform=eval_transform,
    )
    return train_set, test_set


def build_eval_dataset(download: bool = True) -> datasets.GTSRB:
    _, eval_transform = get_transforms()
    return datasets.GTSRB(
        root=CONFIG["data_dir"],
        split="test",
        download=download,
        transform=eval_transform,
    )


def build_train_eval_dataset(download: bool = True) -> datasets.GTSRB:
    _, eval_transform = get_transforms()
    return datasets.GTSRB(
        root=CONFIG["data_dir"],
        split="train",
        download=download,
        transform=eval_transform,
    )


def make_loader(dataset, batch_size: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )


def resolve_patch_path(user_path: Optional[str]) -> str:
    if user_path:
        return user_path
    return os.path.join(CONFIG["patch_dir"], f"patch_target{CONFIG['target_class']}.pt")


def generate_or_load_patch(
    model: nn.Module,
    patch_path: str,
    device: torch.device,
    patch_steps: int,
    attack_subset_size: int,
) -> torch.Tensor:
    if os.path.exists(patch_path):
        patch = torch.load(patch_path, map_location=device)
        return patch.to(device)
    os.makedirs(os.path.dirname(patch_path), exist_ok=True)

    train_set, _ = load_datasets(download=True)
    subset_size = min(attack_subset_size, len(train_set))
    indices = random.sample(range(len(train_set)), subset_size)
    subset = Subset(train_set, indices)
    loader = make_loader(subset, batch_size=CONFIG["patch_train_batch_size"], shuffle=True)

    patch_size = int(CONFIG["img_size"] * CONFIG["patch_size_ratio"])
    patch = torch.randn(3, patch_size, patch_size, device=device) * 0.1
    patch.requires_grad_(True)

    optimizer = torch.optim.Adam([patch], lr=CONFIG["patch_lr"])
    criterion = nn.CrossEntropyLoss()
    history = {"loss": [], "success_rate": []}
    iterator = iter(loader)

    print(f"Generating adversarial patch for class {CONFIG['target_class']} ({GTSRB_CLASSES[CONFIG['target_class']]})")
    for step in tqdm(range(patch_steps), desc="Patch optimization"):
        try:
            images, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, _ = next(iterator)

        images = images.to(device)
        target_labels = torch.full(
            (images.size(0),), CONFIG["target_class"], dtype=torch.long, device=device
        )

        total_loss = 0.0
        total_correct = 0
        total_count = 0
        for _ in range(CONFIG["eot_samples"]):
            patched, _, _ = apply_patch_batch(images, patch)
            transformed = apply_eot(patched)
            outputs = model(transformed)
            loss = criterion(outputs, target_labels)
            total_loss = total_loss + loss
            with torch.no_grad():
                predictions = outputs.argmax(dim=1)
                total_correct += (predictions == CONFIG["target_class"]).sum().item()
                total_count += images.size(0)

        avg_loss = total_loss / float(CONFIG["eot_samples"])
        optimizer.zero_grad()
        avg_loss.backward()
        optimizer.step()

        with torch.no_grad():
            patch.clamp_(-2.5, 2.5)

        success_rate = total_correct / max(1, total_count)
        history["loss"].append(float(avg_loss.item()))
        history["success_rate"].append(float(success_rate))

    torch.save(patch.detach().cpu(), patch_path)
    save_patch_training_figure(patch.detach(), history)
    return patch.detach()


def save_patch_training_figure(patch: torch.Tensor, history: Dict[str, List[float]]) -> None:
    os.makedirs(CONFIG["patch_dir"], exist_ok=True)
    patch_np = tensor_to_numpy_image(patch)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].imshow(patch_np)
    axes[0].set_title("Optimized Patch")
    axes[0].axis("off")

    axes[1].plot(history["loss"])
    axes[1].set_title("Patch Loss")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Loss")

    axes[2].plot(history["success_rate"])
    axes[2].set_title("Train Batch Success Rate")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("ASR")

    plt.tight_layout()
    plt.savefig(
        os.path.join(CONFIG["defense_dir"], "patch_training.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.gradients = None
        self.activations = None
        if target_layer is None:
            target_layer = model.layer4[-1].conv2
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_inputs, grad_outputs):
        self.gradients = grad_outputs[0].detach()

    def generate(self, image: torch.Tensor, target_class: Optional[int] = None):
        image = image.requires_grad_(True)
        output = self.model(image)
        probabilities = F.softmax(output, dim=1)
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        confidence = probabilities[0, target_class].item()

        self.model.zero_grad()
        output[0, target_class].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(CONFIG["img_size"], CONFIG["img_size"]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().detach().cpu().numpy()
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()
        return cam_np, target_class, confidence


def find_attention_mask(
    cam: np.ndarray,
    image_np: np.ndarray,
    expected_area_ratio: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    cam_smooth = ndimage.gaussian_filter(cam, sigma=2.0)
    threshold = max(float(np.quantile(cam_smooth, 0.92)), 0.35)
    binary = cam_smooth >= threshold
    binary = ndimage.binary_opening(binary, structure=np.ones((3, 3)))
    binary = ndimage.binary_closing(binary, structure=np.ones((5, 5)))
    binary = ndimage.binary_fill_holes(binary)

    labeled, num_labels = ndimage.label(binary)
    gray = grayscale(image_np)
    grad_y, grad_x = np.gradient(gray)
    edge_map = np.sqrt(grad_x**2 + grad_y**2)
    if edge_map.max() > 0:
        edge_map = edge_map / edge_map.max()

    best_mask = np.zeros_like(binary, dtype=bool)
    best_features: Dict[str, float] = {
        "area_ratio": 0.0,
        "mass_ratio": 0.0,
        "mean_attention": 0.0,
        "inside_outside_ratio": 0.0,
        "edge_density": 0.0,
        "fill_ratio": 0.0,
        "center_distance": 1.0,
        "compact_score": 0.0,
    }
    best_score = -1e9

    total_attention = float(cam_smooth.sum()) + 1e-8
    image_center = np.array([cam.shape[0] / 2.0, cam.shape[1] / 2.0])
    image_diag = float(np.linalg.norm(image_center)) + 1e-8

    for label_id in range(1, num_labels + 1):
        component = labeled == label_id
        area = int(component.sum())
        if area < 20:
            continue
        area_ratio = area / float(component.size)
        if area_ratio < CONFIG["detector_min_area"] or area_ratio > CONFIG["detector_max_area"]:
            continue

        ys, xs = np.where(component)
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        bbox_area = max(1, (y1 - y0) * (x1 - x0))
        fill_ratio = area / float(bbox_area)
        mass_ratio = float(cam_smooth[component].sum()) / total_attention
        mean_attention = float(cam_smooth[component].mean())
        outside_attention = float(cam_smooth[~component].mean()) + 1e-6
        inside_outside_ratio = mean_attention / outside_attention
        edge_density = float(edge_map[component].mean())
        comp_center = np.array([ys.mean(), xs.mean()])
        center_distance = float(np.linalg.norm(comp_center - image_center) / image_diag)
        compact_score = fill_ratio / (abs(area_ratio - expected_area_ratio) + 0.02)

        score = (
            2.2 * mass_ratio
            + 0.8 * mean_attention
            + 0.9 * inside_outside_ratio
            + 0.8 * edge_density
            + 0.35 * fill_ratio
            + 0.25 * compact_score
            - 0.8 * center_distance
            - 0.6 * abs(area_ratio - expected_area_ratio)
        )
        if score > best_score:
            best_score = score
            best_mask = component
            best_features = {
                "area_ratio": area_ratio,
                "mass_ratio": mass_ratio,
                "mean_attention": mean_attention,
                "inside_outside_ratio": inside_outside_ratio,
                "edge_density": edge_density,
                "fill_ratio": fill_ratio,
                "center_distance": center_distance,
                "compact_score": compact_score,
            }

    if best_mask.sum() == 0:
        peak_y, peak_x = np.unravel_index(np.argmax(cam_smooth), cam_smooth.shape)
        fallback_half = max(8, int(CONFIG["img_size"] * CONFIG["patch_size_ratio"] * 0.22))
        y0 = max(0, peak_y - fallback_half)
        y1 = min(CONFIG["img_size"], peak_y + fallback_half)
        x0 = max(0, peak_x - fallback_half)
        x1 = min(CONFIG["img_size"], peak_x + fallback_half)
        best_mask[y0:y1, x0:x1] = True
        best_features["area_ratio"] = best_mask.mean()
        best_features["mass_ratio"] = float(cam_smooth[best_mask].sum()) / total_attention
        best_features["mean_attention"] = float(cam_smooth[best_mask].mean())
        best_features["inside_outside_ratio"] = best_features["mean_attention"] / (
            float(cam_smooth[~best_mask].mean()) + 1e-6
        )
        best_features["edge_density"] = float(edge_map[best_mask].mean())
        best_features["fill_ratio"] = 1.0
        best_features["center_distance"] = 0.5
        best_features["compact_score"] = 0.0

    repair_mask = ndimage.binary_dilation(
        best_mask, iterations=CONFIG["mask_dilation"], structure=np.ones((3, 3))
    )
    if best_mask.sum() > 0:
        ys, xs = np.where(best_mask)
        cy = int(round(float(ys.mean())))
        cx = int(round(float(xs.mean())))
        half = max(10, int(round(CONFIG["img_size"] * CONFIG["patch_size_ratio"] * 0.52)))
        y0 = max(0, cy - half)
        y1 = min(CONFIG["img_size"], cy + half)
        x0 = max(0, cx - half)
        x1 = min(CONFIG["img_size"], cx + half)
        square = np.zeros_like(best_mask, dtype=bool)
        square[y0:y1, x0:x1] = True
        repair_mask = np.logical_or(repair_mask, square)
    return repair_mask.astype(bool), best_features


def feature_vector(
    features: Dict[str, float],
    confidence: float,
    target_probability: float,
    predicted_is_target: bool,
) -> np.ndarray:
    return np.array(
        [
            features["area_ratio"],
            features["mass_ratio"],
            features["mean_attention"],
            features["inside_outside_ratio"],
            features["edge_density"],
            features["fill_ratio"],
            features["center_distance"],
            features["compact_score"],
            confidence,
            target_probability,
            float(predicted_is_target),
        ],
        dtype=np.float32,
    )


def build_detector(
    model: nn.Module,
    gradcam: GradCAM,
    dataset,
    patch: torch.Tensor,
    device: torch.device,
    num_clean: int,
    num_patched: int,
) -> Dict[str, object]:
    print("Calibrating attention-guided detector...")

    non_target_indices = [
        idx for idx in range(len(dataset)) if dataset._samples[idx][1] != CONFIG["target_class"]
    ]
    clean_indices = random.sample(range(len(dataset)), min(num_clean, len(dataset)))
    patched_indices = random.sample(non_target_indices, min(num_patched, len(non_target_indices)))

    features: List[np.ndarray] = []
    labels: List[int] = []

    for idx in tqdm(clean_indices, desc="Detector clean calibration"):
        image, _ = dataset[idx]
        image = image.unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(image)
            probs = F.softmax(output, dim=1)
            pred_cls = int(output.argmax(dim=1).item())
            target_prob = float(probs[0, CONFIG["target_class"]].item())
        cam, pred_cls, conf = gradcam.generate(image)
        mask, stats = find_attention_mask(cam, tensor_to_numpy_image(image[0]), CONFIG["patch_size_ratio"] ** 2)
        features.append(
            feature_vector(
                stats,
                conf,
                target_prob,
                pred_cls == CONFIG["target_class"],
            )
        )
        labels.append(0)

    for idx in tqdm(patched_indices, desc="Detector patched calibration"):
        image, _ = dataset[idx]
        image = image.unsqueeze(0).to(device)
        patched, _, _ = apply_patch_batch(image, patch)
        with torch.no_grad():
            output = model(patched)
            probs = F.softmax(output, dim=1)
            pred_cls = int(output.argmax(dim=1).item())
            target_prob = float(probs[0, CONFIG["target_class"]].item())
        cam, pred_cls, conf = gradcam.generate(patched)
        mask, stats = find_attention_mask(
            cam, tensor_to_numpy_image(patched[0]), CONFIG["patch_size_ratio"] ** 2
        )
        features.append(
            feature_vector(
                stats,
                conf,
                target_prob,
                pred_cls == CONFIG["target_class"],
            )
        )
        labels.append(int(pred_cls == CONFIG["target_class"]))

    X = np.stack(features, axis=0)
    y = np.array(labels, dtype=np.int64)

    estimator = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=CONFIG["seed"],
                ),
            ),
        ]
    )
    estimator.fit(X, y)

    probabilities = estimator.predict_proba(X)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    f1_scores = (2.0 * precision * recall) / np.maximum(precision + recall, 1e-8)
    threshold = 0.5
    if len(thresholds) > 0:
        best_recall = -1.0
        negative_mask = y == 0
        for thr in thresholds:
            preds = (probabilities >= thr).astype(np.int64)
            false_positive_rate = float(preds[negative_mask].mean()) if negative_mask.any() else 0.0
            recall_at_thr = float(recall_score(y, preds, zero_division=0))
            if false_positive_rate <= CONFIG["detector_max_fpr"] and recall_at_thr > best_recall:
                threshold = float(thr)
                best_recall = recall_at_thr
        if best_recall < 0:
            best_idx = int(np.argmax(f1_scores[:-1]))
            threshold = float(thresholds[best_idx])

    predictions = (probabilities >= threshold).astype(np.int64)
    detector_stats = {
        "num_positive_examples": int(y.sum()),
        "num_negative_examples": int((y == 0).sum()),
        "train_accuracy": float(accuracy_score(y, predictions)),
        "train_precision": float(precision_score(y, predictions, zero_division=0)),
        "train_recall": float(recall_score(y, predictions, zero_division=0)),
        "train_auroc": float(roc_auc_score(y, probabilities)),
        "threshold": threshold,
        "train_false_positive_rate": float(predictions[y == 0].mean()) if np.any(y == 0) else 0.0,
    }
    print(
        "Detector calibration:",
        json.dumps(detector_stats, indent=2),
    )
    return {
        "estimator": estimator,
        "threshold": threshold,
        "stats": detector_stats,
    }


def save_detector(detector_bundle: Dict[str, object], detector_path: str) -> str:
    os.makedirs(os.path.dirname(detector_path), exist_ok=True)
    with open(detector_path, "wb") as handle:
        pickle.dump(detector_bundle, handle)

    stats_root, _ = os.path.splitext(detector_path)
    stats_path = f"{stats_root}_stats.json"
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(detector_bundle["stats"], handle, indent=2)
    return detector_path


def load_detector(detector_path: str) -> Dict[str, object]:
    with open(detector_path, "rb") as handle:
        return pickle.load(handle)


def predict_patch(
    model: nn.Module,
    gradcam: GradCAM,
    detector_bundle: Dict[str, object],
    image: torch.Tensor,
) -> DetectorPrediction:
    with torch.no_grad():
        output = model(image)
        probs = F.softmax(output, dim=1)
        predicted_class = int(output.argmax(dim=1).item())
        target_probability = float(probs[0, CONFIG["target_class"]].item())
    cam, target_class, confidence = gradcam.generate(image)
    mask, stats = find_attention_mask(cam, tensor_to_numpy_image(image[0]), CONFIG["patch_size_ratio"] ** 2)
    features = feature_vector(
        stats,
        confidence,
        target_probability,
        predicted_class == CONFIG["target_class"],
    ).reshape(1, -1)
    probability = float(detector_bundle["estimator"].predict_proba(features)[0, 1])
    flagged = (
        probability >= float(detector_bundle["threshold"])
        and predicted_class == CONFIG["target_class"]
    )
    return DetectorPrediction(
        probability=probability,
        flagged=flagged,
        mask=mask,
        features=stats,
        target_class=target_class,
        confidence=confidence,
        target_probability=target_probability,
        cam=cam,
    )


def masked_diffusion_refine(
    image_np: np.ndarray,
    mask_np: np.ndarray,
    steps: int,
    sigma: float,
    tv_weight: float,
) -> np.ndarray:
    work = image_np.copy()
    mask_3c = mask_np[..., None]
    for _ in range(steps):
        smooth = ndimage.gaussian_filter(work, sigma=(sigma, sigma, 0))
        work = np.where(mask_3c, smooth, work)
    work = denoise_tv_chambolle(work, weight=tv_weight, channel_axis=-1)
    return np.clip(work, 0.0, 1.0)


def masked_blur_fill(image_np: np.ndarray, mask_np: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    blurred = ndimage.gaussian_filter(image_np, sigma=(sigma, sigma, 0))
    return np.where(mask_np[..., None], blurred, image_np)


def global_blur(image_np: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    return np.clip(ndimage.gaussian_filter(image_np, sigma=(sigma, sigma, 0)), 0.0, 1.0)


def restore_variants(image_np: np.ndarray, mask_np: np.ndarray) -> Dict[str, np.ndarray]:
    inpainted = sk_inpaint.inpaint_biharmonic(image_np, mask_np, channel_axis=-1)
    diffused = masked_diffusion_refine(
        inpainted,
        mask_np,
        steps=CONFIG["diffusion_steps"],
        sigma=CONFIG["diffusion_sigma"],
        tv_weight=CONFIG["tv_weight"],
    )
    local_blur = masked_blur_fill(diffused, mask_np, sigma=2.5)
    return {
        "inpaint": np.clip(inpainted, 0.0, 1.0),
        "diffusion": diffused,
        "local_blur": np.clip(local_blur, 0.0, 1.0),
        "global_blur": global_blur(image_np, sigma=2.0),
    }


def classify_variants(
    model: nn.Module, device: torch.device, variants: Dict[str, np.ndarray], target_class: int
) -> Tuple[int, torch.Tensor, Dict[str, Dict[str, float]]]:
    logits = []
    details: Dict[str, Dict[str, float]] = {}
    with torch.no_grad():
        for name, image_np in variants.items():
            tensor = numpy_to_tensor_image(image_np, device)
            output = model(tensor)
            probs = F.softmax(output, dim=1)
            pred = int(output.argmax(dim=1).item())
            conf = float(probs[0, pred].item())
            logits.append(output)
            details[name] = {
                "pred": pred,
                "confidence": conf,
                "target_probability": float(probs[0, target_class].item()),
            }
    mean_logits = torch.stack(logits, dim=0).mean(dim=0)
    final_pred = int(mean_logits.argmax(dim=1).item())
    if final_pred == target_class:
        safest_name = min(details, key=lambda key: details[key]["target_probability"])
        final_pred = int(details[safest_name]["pred"])
        mean_logits = logits[list(variants.keys()).index(safest_name)]
    return final_pred, mean_logits, details


def mask_iou(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)
    union = np.logical_or(pred, true).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(pred, true).sum() / union)


def overlay_mask_and_heatmap(image_np: np.ndarray, cam: np.ndarray, mask: np.ndarray) -> np.ndarray:
    cmap = matplotlib.colormaps["jet"](cam)[..., :3]
    overlay = 0.55 * image_np + 0.35 * cmap
    boundary = ndimage.binary_dilation(mask, iterations=1) ^ mask
    overlay[boundary] = np.array([1.0, 1.0, 1.0])
    return np.clip(overlay, 0.0, 1.0)


def save_defense_examples(examples: List[Dict[str, object]]) -> None:
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 4, figsize=(16, 4 * len(examples)))
    if len(examples) == 1:
        axes = axes[None, :]

    for row, example in enumerate(examples):
        axes[row, 0].imshow(example["patched"])
        axes[row, 0].set_title(example["patched_title"], fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(example["attention"])
        axes[row, 1].set_title(example["attention_title"], fontsize=9)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(example["restored"])
        axes[row, 2].set_title(example["restored_title"], fontsize=9)
        axes[row, 2].axis("off")

        axes[row, 3].imshow(example["mask"])
        axes[row, 3].set_title(example["mask_title"], fontsize=9)
        axes[row, 3].axis("off")

    plt.suptitle("PatchLens Defense Examples", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(
        os.path.join(CONFIG["defense_dir"], "defense_examples.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def evaluate_defense(
    model: nn.Module,
    gradcam: GradCAM,
    detector_bundle: Dict[str, object],
    dataset,
    patch: torch.Tensor,
    device: torch.device,
    num_eval_images: int,
) -> Dict[str, object]:
    print("Evaluating end-to-end defense...")
    eval_indices = list(range(len(dataset)))
    if num_eval_images > 0:
        eval_indices = eval_indices[: min(num_eval_images, len(eval_indices))]

    examples: List[Dict[str, object]] = []
    localization_ious: List[float] = []

    clean_total = 0
    clean_correct_before = 0
    clean_correct_after = 0
    clean_flagged = 0

    patched_total = 0
    patched_flagged = 0
    patch_detected_successful_attacks = 0
    attack_success_before = 0
    attack_success_after = 0
    patched_correct_after = 0
    recovered_successful_attacks = 0
    originally_successful_attacks = 0

    with torch.no_grad():
        pass

    for idx in tqdm(eval_indices, desc="Defense evaluation"):
        image, label = dataset[idx]
        label = int(label)
        clean = image.unsqueeze(0).to(device)

        with torch.no_grad():
            clean_output = model(clean)
            clean_pred_before = int(clean_output.argmax(dim=1).item())
        clean_total += 1
        clean_correct_before += int(clean_pred_before == label)

        clean_detection = predict_patch(model, gradcam, detector_bundle, clean.clone())
        if clean_detection.flagged:
            clean_flagged += 1
            variants = restore_variants(tensor_to_numpy_image(clean[0]), clean_detection.mask)
            clean_pred_after, _, _ = classify_variants(
                model, device, variants, CONFIG["target_class"]
            )
        else:
            clean_pred_after = clean_pred_before
        clean_correct_after += int(clean_pred_after == label)

        if label == CONFIG["target_class"]:
            continue

        patched_total += 1
        patched, _, true_mask = apply_patch_batch(clean, patch, return_mask=True)
        with torch.no_grad():
            patched_output = model(patched)
            patched_pred_before = int(patched_output.argmax(dim=1).item())

        patched_detection = predict_patch(model, gradcam, detector_bundle, patched.clone())
        originally_attacked = patched_pred_before == CONFIG["target_class"]
        attack_success_before += int(originally_attacked)
        originally_successful_attacks += int(originally_attacked)

        defended_pred = patched_pred_before
        restored_for_plot = tensor_to_numpy_image(patched[0])
        restored_details = {}

        if patched_detection.flagged:
            patched_flagged += 1
            if originally_attacked:
                patch_detected_successful_attacks += 1
            variants = restore_variants(tensor_to_numpy_image(patched[0]), patched_detection.mask)
            defended_pred, _, restored_details = classify_variants(
                model, device, variants, CONFIG["target_class"]
            )
            restored_for_plot = variants["diffusion"]
            localization_ious.append(
                mask_iou(patched_detection.mask, true_mask[0, 0].detach().cpu().numpy() > 0.5)
            )

        attack_success_after += int(defended_pred == CONFIG["target_class"])
        patched_correct_after += int(defended_pred == label)
        if originally_attacked and defended_pred == label:
            recovered_successful_attacks += 1

        if len(examples) < 8 and (originally_attacked or patched_detection.flagged):
            overlay = overlay_mask_and_heatmap(
                tensor_to_numpy_image(patched[0]), patched_detection.cam, patched_detection.mask
            )
            mask_vis = patched_detection.mask.astype(np.float32)
            examples.append(
                {
                    "patched": tensor_to_numpy_image(patched[0]),
                    "patched_title": (
                        f"Patched\nTrue: {GTSRB_CLASSES[label][:20]}\n"
                        f"Pred before: {GTSRB_CLASSES[patched_pred_before][:20]}"
                    ),
                    "attention": overlay,
                    "attention_title": (
                        f"Detector p={patched_detection.probability:.2f}\n"
                        f"Flagged: {patched_detection.flagged}"
                    ),
                    "restored": restored_for_plot,
                    "restored_title": f"Pred after: {GTSRB_CLASSES[defended_pred][:20]}",
                    "mask": mask_vis,
                    "mask_title": "Localized patch mask",
                }
            )

    save_defense_examples(examples)

    results = {
        "num_eval_images": len(eval_indices),
        "clean_accuracy_before": clean_correct_before / max(1, clean_total),
        "clean_accuracy_after": clean_correct_after / max(1, clean_total),
        "clean_false_positive_rate": clean_flagged / max(1, clean_total),
        "patched_images_evaluated": patched_total,
        "attack_success_rate_before": attack_success_before / max(1, patched_total),
        "attack_success_rate_after": attack_success_after / max(1, patched_total),
        "patched_accuracy_after": patched_correct_after / max(1, patched_total),
        "successful_attack_recovery_rate": recovered_successful_attacks
        / max(1, originally_successful_attacks),
        "detector_recall_on_patched": patched_flagged / max(1, patched_total),
        "detector_recall_on_successful_attacks": patch_detected_successful_attacks
        / max(1, originally_successful_attacks),
        "mean_localization_iou": float(np.mean(localization_ious)) if localization_ious else 0.0,
        "num_localized_examples": len(localization_ious),
    }
    return results


def print_results(results: Dict[str, object]) -> None:
    print("\nDefense Results")
    print(f"  Clean accuracy before:           {results['clean_accuracy_before']:.2%}")
    print(f"  Clean accuracy after:            {results['clean_accuracy_after']:.2%}")
    print(f"  Clean false positive rate:       {results['clean_false_positive_rate']:.2%}")
    print(f"  Attack success rate before:      {results['attack_success_rate_before']:.2%}")
    print(f"  Attack success rate after:       {results['attack_success_rate_after']:.2%}")
    print(f"  Patched accuracy after defense:  {results['patched_accuracy_after']:.2%}")
    print(
        "  Recovery rate on successful attacks: "
        f"{results['successful_attack_recovery_rate']:.2%}"
    )
    print(f"  Detector recall on patched:      {results['detector_recall_on_patched']:.2%}")
    print(
        "  Detector recall on successful attacks: "
        f"{results['detector_recall_on_successful_attacks']:.2%}"
    )
    print(f"  Mean localization IoU:           {results['mean_localization_iou']:.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PatchLens defense pipeline")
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

    set_seed(args.seed)
    ensure_dirs()
    device = resolve_device(args.device)
    model_path = resolve_model_path(args.model_path)
    patch_path = resolve_patch_path(args.patch_path)

    print(f"Using device: {device}")
    print(f"Model path:   {model_path}")
    print(f"Patch path:   {patch_path}")
    model = build_model(model_path, device)
    gradcam = GradCAM(model)

    patch = None
    if args.prepare_patch or args.fit_detector or args.evaluate:
        patch = generate_or_load_patch(
            model=model,
            patch_path=patch_path,
            device=device,
            patch_steps=args.patch_steps,
            attack_subset_size=args.attack_subset_size,
        )

    detector_bundle = None
    detector_path = args.detector_path or os.path.join(CONFIG["defense_dir"], "detector.pkl")
    if args.fit_detector:
        train_set = build_train_eval_dataset(download=True)
        detector_bundle = build_detector(
            model=model,
            gradcam=gradcam,
            dataset=train_set,
            patch=patch,
            device=device,
            num_clean=args.calibration_clean,
            num_patched=args.calibration_patched,
        )
        detector_path = save_detector(detector_bundle, detector_path)
        print(f"Detector saved to {detector_path}")
    elif args.evaluate:
        if not os.path.exists(detector_path):
            raise FileNotFoundError(
                "Detector not found. Run --fit_detector first or pass --detector_path."
            )
        detector_bundle = load_detector(detector_path)

    if args.evaluate:
        test_set = build_eval_dataset(download=True)
        results = evaluate_defense(
            model=model,
            gradcam=gradcam,
            detector_bundle=detector_bundle,
            dataset=test_set,
            patch=patch,
            device=device,
            num_eval_images=args.evaluation_images,
        )
        print_results(results)
        results_path = os.path.join(CONFIG["defense_dir"], "defense_results.json")
        with open(results_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        print(f"Saved defense metrics to {results_path}")


if __name__ == "__main__":
    main()
