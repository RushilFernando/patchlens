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

from restoration import (
    CONFIG,
    apply_patch_with_mask,
    load_model,
    prepare_mask,
    restore_telea,
    tensor_to_uint8_image,
    uint8_image_to_tensor,
)

DILATIONS = [5, 10, 15, 20]   
DEFAULT_N = 150               
GTSRB_PROMPTS = {
    0:  "a round speed limit traffic sign",
    1:  "a round speed limit traffic sign",
    2:  "a round speed limit traffic sign",
    3:  "a round speed limit traffic sign",
    4:  "a round speed limit traffic sign",
    5:  "a round speed limit traffic sign",
    6:  "an end of speed limit traffic sign",
    7:  "a round speed limit traffic sign",
    8:  "a round speed limit traffic sign",
    9:  "a no passing traffic sign",
    10: "a no passing traffic sign for trucks",
    11: "a yellow priority intersection sign",
    12: "a yellow diamond priority road sign",
    13: "a downward triangle yield traffic sign",
    14: "a stop sign",  
    15: "a no vehicles round traffic sign",
    16: "a no trucks round traffic sign",
    17: "a do not enter red round traffic sign",
    18: "a triangular warning traffic sign",
    19: "a triangular dangerous left curve sign",
    20: "a triangular dangerous right curve sign",
    21: "a triangular double curve warning sign",
    22: "a triangular bumpy road warning sign",
    23: "a triangular slippery road warning sign",
    24: "a triangular road narrows warning sign",
    25: "a triangular road work warning sign",
    26: "a triangular traffic signals warning sign",
    27: "a triangular pedestrian warning sign",
    28: "a triangular children crossing warning sign",
    29: "a triangular bicycle warning sign",
    30: "a triangular ice warning sign",
    31: "a triangular animal warning sign",
    32: "an end of all speed limits round sign",
    33: "a round blue turn right arrow sign",
    34: "a round blue turn left arrow sign",
    35: "a round blue ahead arrow sign",
    36: "a round blue go straight or right arrow sign",
    37: "a round blue go straight or left arrow sign",
    38: "a round blue keep right arrow sign",
    39: "a round blue keep left arrow sign",
    40: "a round blue roundabout sign",
    41: "an end of no passing round sign",
    42: "an end of no passing for trucks round sign",
}

#diffusion inpainting (lazy)

_PIPE = None
_PIPE_CN = None
_PIPE_LORA = None


def _get_pipeline():
    global _PIPE
    if _PIPE is None:
        from diffusers import StableDiffusionInpaintPipeline
        dtype = torch.float16 if CONFIG["device"] == "cuda" else torch.float32
        _PIPE = StableDiffusionInpaintPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-inpainting",
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(CONFIG["device"])
        _PIPE.set_progress_bar_config(disable=True)
    return _PIPE


def _get_pipeline_lora(lora_path="./lora_weights/gtsrb_inpaint_lora/final"):
    global _PIPE_LORA
    if _PIPE_LORA is None:
        from diffusers import StableDiffusionInpaintPipeline
        dtype = torch.float16 if CONFIG["device"] == "cuda" else torch.float32
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-inpainting",
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(CONFIG["device"])
        from peft import PeftModel
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
        pipe.unet = pipe.unet.to(CONFIG["device"], dtype=dtype)
        pipe.set_progress_bar_config(disable=True)
        _PIPE_LORA = pipe
    return _PIPE_LORA


def _get_pipeline_controlnet():
    global _PIPE_CN
    if _PIPE_CN is None:
        from diffusers import (
            ControlNetModel,
            StableDiffusionControlNetInpaintPipeline,
        )
        dtype = torch.float16 if CONFIG["device"] == "cuda" else torch.float32
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_canny",
            torch_dtype=dtype,
        )
        _PIPE_CN = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-inpainting",
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(CONFIG["device"])
        _PIPE_CN.set_progress_bar_config(disable=True)
    return _PIPE_CN


def _diffusion_inpaint_with_prompt(image_bgr, mask, prompt):
    pipe = _get_pipeline()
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


def _make_canny_control_image(image_bgr, mask, low=100, high=200): #canny stuff
    H, W = image_bgr.shape[:2]
    masked_input = image_bgr.copy()
    masked_input[mask > 0] = 128 
    edges = cv2.Canny(masked_input, low, high)
    edges_3ch = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(edges_3ch).resize((512, 512), Image.NEAREST)


def _diffusion_controlnet_inpaint(image_bgr, mask, prompt,
                                  controlnet_conditioning_scale=0.8):
    pipe = _get_pipeline_controlnet()
    H, W = image_bgr.shape[:2]
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb).resize((512, 512), Image.BILINEAR)
    pil_mask = Image.fromarray(mask).resize((512, 512), Image.NEAREST)
    pil_control = _make_canny_control_image(image_bgr, mask)

    with torch.no_grad():
        out = pipe(
            prompt=prompt,
            image=pil_img,
            mask_image=pil_mask,
            control_image=pil_control,
            controlnet_conditioning_scale=controlnet_conditioning_scale,
            num_inference_steps=25,
            guidance_scale=7.5,
        ).images[0]

    out_np = np.array(out.resize((W, H), Image.BILINEAR))
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

def restore_telea_wrapped(image_bgr, mask, **_):
    return restore_telea(image_bgr, mask)


def restore_diffusion_generic(image_bgr, mask, **_):
    return _diffusion_inpaint_with_prompt(image_bgr, mask, "a traffic sign on a road")


def restore_diffusion_classcond(image_bgr, mask, predicted_class=None, **_):
    prompt = GTSRB_PROMPTS.get(predicted_class, "a traffic sign on a road")
    return _diffusion_inpaint_with_prompt(image_bgr, mask, prompt)


def restore_diffusion_controlnet(image_bgr, mask, predicted_class=None, **_):
    prompt = GTSRB_PROMPTS.get(predicted_class, "a traffic sign on a road")
    return _diffusion_controlnet_inpaint(image_bgr, mask, prompt)


def restore_diffusion_lora(image_bgr, mask, predicted_class=None, **_):
    prompt = GTSRB_PROMPTS.get(predicted_class, "a traffic sign on a road")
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


def predict_context_class(patched_tensor, mask_uint8, classifier, target_class):
    masked = patched_tensor.clone()
    mask_bool = torch.from_numpy(mask_uint8 > 0).to(masked.device)
    masked[0, :, mask_bool] = 0.0  # neutral gray in normalized space
    with torch.no_grad():
        logits = classifier(masked)
        logits[0, target_class] = -float("inf")  # exclude attack target
        return int(logits.argmax(dim=1).item())


#diagnosis

def evaluate_at_dilation(model, test_loader, patch, restore_fn, dilation_px,
                         num_images, desc):
    target_class = CONFIG["target_class"]
    attacks = recovered = still_fooled = new_error = 0
    seen = 0

    pbar = tqdm(test_loader, total=num_images, desc=desc, leave=False)
    for image, label in pbar:
        if seen >= num_images:
            break
        seen += 1
        label = int(label.item())
        image = image.to(CONFIG["device"])
        if label == target_class:
            continue

        with torch.no_grad():
            patched, mask, _ = apply_patch_with_mask(image, patch)
            patched_pred = int(model(patched).argmax(dim=1).item())

        if patched_pred != target_class:
            continue 

        attacks += 1
        patched_bgr = tensor_to_uint8_image(patched[0])
        mask_dilated = prepare_mask(mask, dilation_pixels=dilation_px)
        predicted_class = predict_context_class(
            patched, mask_dilated, model, target_class,
        )
        restored_bgr = restore_fn(
            patched_bgr, mask_dilated, predicted_class=predicted_class,
        )
        restored = uint8_image_to_tensor(restored_bgr).unsqueeze(0).to(CONFIG["device"])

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
    }


def _reseed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default="./patches/patch_target14.pt")
    ap.add_argument("--num_images", type=int, default=DEFAULT_N)
    ap.add_argument("--methods",
                    default="telea,diffusion,diffusion_classcond,diffusion_controlnet,diffusion_lora",
                    help="comma-separated: telea, diffusion, diffusion_classcond, "
                         "diffusion_controlnet, diffusion_lora")
    ap.add_argument("--out", default="./results/dilation_diagnostic.json")
    args = ap.parse_args()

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
        root=CONFIG["data_dir"], split="test", download=False, transform=transform,
    )
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

    method_fns = {
        "telea": restore_telea_wrapped,
        "diffusion": restore_diffusion_generic,
        "diffusion_classcond": restore_diffusion_classcond,
        "diffusion_controlnet": restore_diffusion_controlnet,
        "diffusion_lora": restore_diffusion_lora,
    }
    selected = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in selected:
        if m not in method_fns:
            raise ValueError(f"unknown method '{m}', expected one of {list(method_fns)}")

    print(f"\nSweeping dilations on up to {args.num_images} test images per setting.")
    print(f"Methods: {selected}\n")

    rows = []
    header = (f"{'method':>10} {'dil':>4} | {'attacks':>8} "
              f"{'recov':>8} {'fooled':>8} {'new_err':>8}")
    print(header)
    print("-" * len(header))

    for name in selected:
        for d in DILATIONS:
            _reseed(0)  
            r = evaluate_at_dilation(
                model, test_loader, patch,
                method_fns[name], d, args.num_images,
                desc=f"{name} d={d}",
            )
            r["method"] = name
            r["dilation_px"] = d
            rows.append(r)
            print(f"{name:>10} {d:>4} | "
                  f"{r['successful_attacks']:>8} {r['recovery']:>7.1%} "
                  f"{r['still_fooled']:>7.1%} {r['new_error']:>7.1%}")
        print()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()