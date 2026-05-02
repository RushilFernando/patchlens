import argparse
import math
import os
import random
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from diagnostic_dilation import GTSRB_PROMPTS
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

class GTSRBInpaintingDataset(Dataset):
    def __init__(self, root, resolution=512, mask_size_range=(0.15, 0.35)):
        self.transform = transforms.Compose([
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(), 
        ])
        self.dataset = datasets.GTSRB(
            root=root, split="train", download=False, transform=self.transform,
        )
        self.resolution = resolution
        self.mask_size_range = mask_size_range

    def __len__(self):
        return len(self.dataset)

    def _random_mask(self, h, w):
        frac = random.uniform(*self.mask_size_range)
        mh = int(h * frac)
        mw = int(w * frac)
        margin = int(0.1 * h)
        y0 = random.randint(margin, max(margin, h - mh - margin))
        x0 = random.randint(margin, max(margin, w - mw - margin))
        mask = torch.zeros(1, h, w)
        mask[0, y0:y0+mh, x0:x0+mw] = 1.0
        return mask

    def __getitem__(self, idx):
        image, label = self.dataset[idx]   
        pixel_values = image * 2.0 - 1.0
        mask = self._random_mask(self.resolution, self.resolution)
        masked_pixel_values = pixel_values * (1 - mask)
        prompt = GTSRB_PROMPTS.get(int(label), "a traffic sign")
        return {
            "pixel_values": pixel_values,
            "masked_pixel_values": masked_pixel_values,
            "mask": mask,
            "prompt": prompt,
        }

def collate(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "masked_pixel_values": torch.stack([b["masked_pixel_values"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "prompts": [b["prompt"] for b in batch],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--output_dir", default="./lora_weights/gtsrb_inpaint_lora")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--resolution", type=int, default=512)
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    from diffusers import (
        AutoencoderKL,
        DDPMScheduler,
        StableDiffusionInpaintPipeline,
        UNet2DConditionModel,
    )
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPTextModel, CLIPTokenizer

    print(f"Device: {DEVICE}")
    print(f"Loading SD-1.5 inpainting components...")

    base_id = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    tokenizer = CLIPTokenizer.from_pretrained(base_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        base_id, subfolder="text_encoder", torch_dtype=DTYPE,
    ).to(DEVICE)
    vae = AutoencoderKL.from_pretrained(
        base_id, subfolder="vae", torch_dtype=DTYPE,
    ).to(DEVICE)
    unet = UNet2DConditionModel.from_pretrained(
        base_id, subfolder="unet", torch_dtype=torch.float32,  
    ).to(DEVICE)
    noise_scheduler = DDPMScheduler.from_pretrained(base_id, subfolder="scheduler")
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=0.0,
        bias="none",
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()
    params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    print(f"Loading GTSRB train split from {args.data_dir}...")
    dataset = GTSRBInpaintingDataset(args.data_dir, resolution=args.resolution)
    print(f"  {len(dataset)} training images")
    loader = DataLoader(
        dataset, batch_size=args.batch, shuffle=True,
        num_workers=2, collate_fn=collate, pin_memory=True, drop_last=True,
    )
    unet.train()
    step = 0
    t0 = time.time()
    losses = []
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break

            pixel_values = batch["pixel_values"].to(DEVICE, dtype=DTYPE)
            masked_pixel_values = batch["masked_pixel_values"].to(DEVICE, dtype=DTYPE)
            mask = batch["mask"].to(DEVICE, dtype=DTYPE)
            prompts = batch["prompts"]
            text_inputs = tokenizer(
                prompts, padding="max_length", max_length=tokenizer.model_max_length,
                truncation=True, return_tensors="pt",
            ).to(DEVICE)
            with torch.no_grad():
                encoder_hidden_states = text_encoder(text_inputs.input_ids)[0]
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                masked_latents = vae.encode(masked_pixel_values).latent_dist.sample() * vae.config.scaling_factor
            latent_h = latents.shape[-2]
            mask_latent = F.interpolate(mask, size=(latent_h, latent_h), mode="nearest")
            bs = latents.shape[0]
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (bs,),
                device=DEVICE, dtype=torch.long,
            )
            noise = torch.randn_like(latents)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            unet_input = torch.cat([noisy_latents, mask_latent, masked_latents], dim=1)
            unet_input = unet_input.to(dtype=torch.float32)
            noise_pred = unet(
                unet_input,
                timesteps,
                encoder_hidden_states.to(dtype=torch.float32),
            ).sample
            loss = F.mse_loss(noise_pred.float(), noise.float())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            losses.append(loss.item())
            step += 1

            if step % 50 == 0:
                avg = sum(losses[-50:]) / min(50, len(losses))
                elapsed = time.time() - t0
                eta = elapsed / step * (args.steps - step)
                print(f"step {step:>5}/{args.steps}  loss {avg:.4f}  "
                      f"elapsed {elapsed/60:.1f}m  eta {eta/60:.1f}m")

            if step % args.save_every == 0:
                ckpt = os.path.join(args.output_dir, f"step_{step}")
                unet.save_pretrained(ckpt)
                print(f"  -> saved {ckpt}")
                
    final_path = os.path.join(args.output_dir, "final")
    unet.save_pretrained(final_path)
    print(f"\nDone. Final LoRA weights at {final_path}")
    print(f"Total time: {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
