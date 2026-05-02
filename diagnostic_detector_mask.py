import argparse
import json
import os
import random
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from diagnostic_dilation import (
    GTSRB_PROMPTS,
    _get_pipeline,
    _get_pipeline_lora,
    predict_context_class,
)
from restoration import (
    CONFIG as REST_CONFIG,
    apply_patch_with_mask,
    restore_telea,
    tensor_to_uint8_image,
    uint8_image_to_tensor,
)
import patchlens_defense as pld

DEFAULT_N = 500


def _diffusion_inpaint_with_prompt_lora(image_bgr, mask, prompt):
    pipe = _get_pipeline_lora()
    H, W = image_bgr.shape[:2]
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb).resize((512, 512), Image.BILINEAR)
    pil_mask = Image.fromarray(mask).resize((512, 512), Image.NEAREST)
    with torch.no_grad():
        out = pipe(
            prompt=prompt,
            image=pil_img,
            mask_image=pil_mask,
            num_inference_steps=25,
            guidance_scale=7.5,
        ).images[0]
    out_np = np.array(out.resize((W, H), Image.BILINEAR))
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)


def restore_telea_method(patched_bgr, det_mask_uint8, predicted_class):
    return restore_telea(patched_bgr, det_mask_uint8)


def restore_lora_method(patched_bgr, det_mask_uint8, predicted_class):
    prompt = GTSRB_PROMPTS.get(predicted_class, "a traffic sign on a road")
    return _diffusion_inpaint_with_prompt_lora(patched_bgr, det_mask_uint8, prompt)


def evaluate_with_detector_mask(model, gradcam, detector_bundle, test_loader, patch,
                                restore_fn, num_images, desc):
    target_class = REST_CONFIG["target_class"]
    attacks = recovered = still_fooled = new_error = 0
    detector_misses = 0
    iou_sum = 0.0
    iou_n = 0
    seen = 0

    pbar = tqdm(test_loader, total=num_images, desc=desc, leave=False)
    for image, label in pbar:
        if seen >= num_images:
            break
        seen += 1
        label = int(label.item())
        image = image.to(REST_CONFIG["device"])
        if label == target_class:
            continue

        with torch.no_grad():
            patched, gt_mask, _ = apply_patch_with_mask(image, patch)
            patched_pred = int(model(patched).argmax(dim=1).item())

        if patched_pred != target_class:
            continue
        attacks += 1
        detection = pld.predict_patch(model, gradcam, detector_bundle, patched.clone())

        if not detection.flagged or detection.mask.sum() < 50:
            detector_misses += 1
            still_fooled += 1
            continue
        
        det_mask = detection.mask.astype(np.uint8) * 255
        gt_np = (gt_mask > 127)
        det_bool = detection.mask.astype(bool)
        intersection = float(np.logical_and(gt_np, det_bool).sum())
        union = float(np.logical_or(gt_np, det_bool).sum())
        if union > 0:
            iou_sum += intersection / union
            iou_n += 1
        predicted_class = predict_context_class(patched, det_mask, model, target_class)
        patched_bgr = tensor_to_uint8_image(patched[0])
        restored_bgr = restore_fn(patched_bgr, det_mask, predicted_class)
        restored = uint8_image_to_tensor(restored_bgr).unsqueeze(0).to(REST_CONFIG["device"])
        with torch.no_grad():
            restored_pred = int(model(restored).argmax(dim=1).item())

        if restored_pred == label:
            recovered += 1
        elif restored_pred == target_class:
            still_fooled += 1
        else:
            new_error += 1

    n = max(attacks, 1)
    return {
        "successful_attacks": attacks,
        "recovery": recovered / n,
        "still_fooled": still_fooled / n,
        "new_error": new_error / n,
        "detector_misses": detector_misses,
        "mean_iou": iou_sum / iou_n if iou_n > 0 else 0.0,
        "iou_samples": iou_n,
    }

def _reseed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default="./patches/patch_target14.pt")
    ap.add_argument("--detector", default="./Results/defense/detector.pkl",
                    help="Path to trained detector .pkl from patchlens_defense")
    ap.add_argument("--num_images", type=int, default=DEFAULT_N)
    ap.add_argument("--methods", default="telea,lora",
                    help="comma-separated: telea, lora")
    ap.add_argument("--out", default="./results/dilation_diagnostic_detector.json")
    args = ap.parse_args()
    pld.set_seed(42)
    pld.ensure_dirs()
    device = pld.resolve_device("auto")
    model_path = pld.resolve_model_path(None)
    model = pld.build_model(model_path, device)
    gradcam = pld.GradCAM(model)

    if not os.path.exists(args.detector):
        raise FileNotFoundError(
            f"Detector not found at {args.detector}. Pass --detector with the .pkl path "
            f"from your teammate's defense pipeline."
        )
    detector_bundle = pld.load_detector(args.detector)
    print(f"Loaded detector from {args.detector}")
    print(f"  threshold: {detector_bundle['threshold']:.4f}")

    patch = torch.load(args.patch, map_location=device)
    print(f"Patch loaded: {patch.shape}")

    transform = transforms.Compose([
        transforms.Resize((REST_CONFIG["img_size"], REST_CONFIG["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_set = datasets.GTSRB(
        root=REST_CONFIG["data_dir"], split="test", download=False, transform=transform,
    )
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

    method_fns = {"telea": restore_telea_method, "lora": restore_lora_method}
    selected = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in selected:
        if m not in method_fns:
            raise ValueError(f"unknown method '{m}', expected one of {list(method_fns)}")

    print(f"\nDetector-mask evaluation, {args.num_images} test images, methods: {selected}\n")

    rows = []
    header = (f"{'method':>10} | {'attacks':>8} {'recov':>8} {'fooled':>8} "
              f"{'new_err':>8} {'det_iou':>8} {'misses':>7}")
    print(header)
    print("-" * len(header))

    for name in selected:
        _reseed(0)
        r = evaluate_with_detector_mask(
            model, gradcam, detector_bundle, test_loader, patch,
            method_fns[name], args.num_images, desc=f"{name} (det-mask)",
        )
        r["method"] = name
        r["mask_source"] = "detector"
        rows.append(r)
        print(f"{name:>10} | {r['successful_attacks']:>8} "
              f"{r['recovery']:>7.1%} {r['still_fooled']:>7.1%} "
              f"{r['new_error']:>7.1%} {r['mean_iou']:>7.3f} {r['detector_misses']:>7}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()