import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from diagnostic_dilation import (
    GTSRB_PROMPTS,
    _get_pipeline,
    _get_pipeline_lora,
    predict_context_class,
)
from restoration import (
    CONFIG,
    apply_patch_with_mask,
    prepare_mask,
    restore_telea,
    tensor_to_uint8_image,
    uint8_image_to_tensor,
)

GTSRB_CLASSES = {
    0: "20 km/h", 1: "30 km/h", 2: "50 km/h", 3: "60 km/h", 4: "70 km/h",
    5: "80 km/h", 6: "End 80", 7: "100 km/h", 8: "120 km/h",
    9: "No passing", 10: "No passing 3.5t", 11: "Right of way",
    12: "Priority", 13: "Yield", 14: "Stop", 15: "No vehicles",
    16: "No trucks", 17: "No entry", 18: "Caution",
    19: "Curve L", 20: "Curve R", 21: "Double curve", 22: "Bumpy",
    23: "Slippery", 24: "Narrows R", 25: "Road work", 26: "Signals",
    27: "Pedestrians", 28: "Children", 29: "Bicycles", 30: "Ice/snow",
    31: "Animals", 32: "End limits", 33: "Right ahead", 34: "Left ahead",
    35: "Ahead only", 36: "Straight/right", 37: "Straight/left",
    38: "Keep right", 39: "Keep left", 40: "Roundabout",
    41: "End no passing", 42: "End no passing 3.5t",
}


def restore_lora(image_bgr, mask, predicted_class):
    pipe = _get_pipeline_lora()
    H, W = image_bgr.shape[:2]
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb).resize((512, 512), Image.BILINEAR)
    pil_mask = Image.fromarray(mask).resize((512, 512), Image.NEAREST)
    prompt = GTSRB_PROMPTS.get(predicted_class, "a traffic sign on a road")
    with torch.no_grad():
        out = pipe(prompt=prompt, image=pil_img, mask_image=pil_mask,
                   num_inference_steps=25, guidance_scale=7.5).images[0]
    out_np = np.array(out.resize((W, H), Image.BILINEAR))
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)


def restore_sd_generic(image_bgr, mask):
    pipe = _get_pipeline()
    H, W = image_bgr.shape[:2]
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb).resize((512, 512), Image.BILINEAR)
    pil_mask = Image.fromarray(mask).resize((512, 512), Image.NEAREST)
    with torch.no_grad():
        out = pipe(prompt="a traffic sign on a road", image=pil_img,
                   mask_image=pil_mask, num_inference_steps=25,
                   guidance_scale=7.5).images[0]
    out_np = np.array(out.resize((W, H), Image.BILINEAR))
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)


def annotate(img_bgr, label, color=(255, 255, 255)):
    """Add a small caption strip below the image."""
    h, w = img_bgr.shape[:2]
    canvas = np.zeros((h + 28, w, 3), dtype=np.uint8)
    canvas[:h] = img_bgr
    cv2.putText(canvas, label, (4, h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                color, 1, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default="./patches/patch_target14.pt")
    ap.add_argument("--num_images", type=int, default=200,
                    help="Test images to scan for examples")
    ap.add_argument("--max_per_category", type=int, default=6)
    ap.add_argument("--out_dir", default="./viz_examples")
    ap.add_argument("--dilation_px", type=int, default=5)
    args = ap.parse_args()

    out = Path(args.out_dir)
    for cat in ("sd_hallucinates_stop", "lora_wins_over_telea",
                "telea_wins_over_lora", "all_three_diverge",
                "both_diff_correct"):
        (out / cat).mkdir(parents=True, exist_ok=True)
    device = CONFIG["device"]
    target_class = CONFIG["target_class"]

    from torchvision import models
    import torch.nn as nn
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, CONFIG["num_classes"])
    model.load_state_dict(torch.load(
        os.path.join(CONFIG["model_dir"], "best_model.pth"),
        map_location=device,
    ))
    model = model.to(device).eval()

    patch = torch.load(args.patch, map_location=device)

    transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_set = datasets.GTSRB(
        root=CONFIG["data_dir"], split="test", download=False, transform=transform,
    )
    loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)
    categories = (
        "sd_hallucinates_stop",  
        "lora_wins_over_telea",   
        "telea_wins_over_lora",   
        "all_three_diverge",      
        "both_diff_correct",     
    )
    counts = {c: 0 for c in categories}
    all_strips = {c: [] for c in categories}
    seen = 0

    print(f"Scanning up to {args.num_images} test images for examples...")

    for image, label in loader:
        if seen >= args.num_images:
            break
        seen += 1
        if all(counts[k] >= args.max_per_category for k in counts):
            break

        label = int(label.item())
        if label == target_class:
            continue
        image = image.to(device)

        with torch.no_grad():
            patched, mask, _ = apply_patch_with_mask(image, patch)
            patched_pred = int(model(patched).argmax(dim=1).item())
        if patched_pred != target_class:
            continue   

        patched_bgr = tensor_to_uint8_image(patched[0])
        clean_bgr = tensor_to_uint8_image(image[0])
        m = prepare_mask(mask, dilation_pixels=args.dilation_px)
   
        telea_bgr = restore_telea(patched_bgr, m)
        telea_t = uint8_image_to_tensor(telea_bgr).unsqueeze(0).to(device)
        with torch.no_grad():
            telea_pred = int(model(telea_t).argmax(dim=1).item())

        sd_bgr = restore_sd_generic(patched_bgr, m)
        sd_t = uint8_image_to_tensor(sd_bgr).unsqueeze(0).to(device)
        with torch.no_grad():
            sd_pred = int(model(sd_t).argmax(dim=1).item())

        pred_class = predict_context_class(patched, m, model, target_class)
        lora_bgr = restore_lora(patched_bgr, m, pred_class)
        lora_t = uint8_image_to_tensor(lora_bgr).unsqueeze(0).to(device)
        with torch.no_grad():
            lora_pred = int(model(lora_t).argmax(dim=1).item())

        telea_ok = (telea_pred == label)
        lora_ok = (lora_pred == label)
        sd_stop = (sd_pred == target_class)
        lora_stop = (lora_pred == target_class)
        cat = None
        if sd_stop and not lora_stop:
            cat = "sd_hallucinates_stop"
        elif lora_ok and not telea_ok:
            cat = "lora_wins_over_telea"
        elif telea_ok and not lora_ok:
            cat = "telea_wins_over_lora"
        elif telea_ok and lora_ok and not (sd_pred == lora_pred):
            cat = "both_diff_correct"
        elif len({telea_pred, sd_pred, lora_pred}) == 3:
            cat = "all_three_diverge"

        if cat is None or counts[cat] >= args.max_per_category:
            continue
        counts[cat] += 1

        true_name = GTSRB_CLASSES.get(label, f"c{label}")
        telea_name = GTSRB_CLASSES.get(telea_pred, f"c{telea_pred}")
        sd_name = GTSRB_CLASSES.get(sd_pred, f"c{sd_pred}")
        lora_name = GTSRB_CLASSES.get(lora_pred, f"c{lora_pred}")

        green = (96, 220, 96)
        red = (96, 96, 220)
        white = (255, 255, 255)
        amber = (96, 175, 240)   

        c1 = annotate(clean_bgr, f"clean: {true_name}", white)
        c2 = annotate(patched_bgr, "patched -> Stop", red)
        c3 = annotate(telea_bgr, f"telea -> {telea_name}",
                      green if telea_ok else red)
        c4_color = amber if sd_stop else (green if sd_pred == label else red)
        c4 = annotate(sd_bgr, f"sd -> {sd_name}", c4_color)
        c5_color = amber if lora_stop else (green if lora_ok else red)
        c5 = annotate(lora_bgr, f"lora -> {lora_name}", c5_color)

        strip = np.concatenate([c1, c2, c3, c4, c5], axis=1)
        path = out / cat / f"example_{counts[cat]:03d}.png"
        cv2.imwrite(str(path), strip)
        all_strips[cat].append(strip)

        status = " ".join(f"{k}={v}" for k, v in counts.items())
        print(f"  [{cat:24s}] saved {path.name}   ({status})")

    print("\nBuilding grids...")
    for cat, strips in all_strips.items():
        if not strips:
            continue
        sep = np.full((4, strips[0].shape[1], 3), 30, dtype=np.uint8)
        rows = []
        for s in strips:
            rows.append(s)
            rows.append(sep)
        grid = np.concatenate(rows[:-1], axis=0)
        cv2.imwrite(str(out / f"grid_{cat}.png"), grid)
        print(f"  grid_{cat}.png  ({len(strips)} cases)")

    print(f"\nDone. Examples in {out}/")
    print("\nRecommended picks for the deck:")
    print("  Mechanism slide: grid_sd_hallucinates_stop.png "
          "-- shows generic SD generating Stop content while LoRA doesn't.")
    print("  Comparison slide: 1-2 from grid_lora_wins_over_telea.png and "
          "1-2 from grid_telea_wins_over_lora.png.")
    print("  Failure-mode discussion: grid_all_three_diverge.png "
          "-- 3 different wrong answers to the same image, by method.")


if __name__ == "__main__":
    main()
