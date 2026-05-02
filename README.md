# PatchLens
A comparative study of inpainting-based defenses against adversarial patches on traffic sign classifiers.
This repository contains code, configurations, and result files for the report *PatchLens: A Comparative Study of Inpainting-Based Defenses Against Adversarial Patches on Traffic Sign Classifiers* (Boston University CS585, 2026).

## Summary
PatchLens is an end-to-end defense pipeline that detects adversarial patches on GTSRB traffic sign images using Grad-CAM features, localizes the patch with a learned classifier, and restores the patched region via inpainting. The central contribution is a controlled comparison of five restoration methods at 30% patch size: classical Telea inpainting, three configurations of off-the-shelf Stable Diffusion inpainting, and a domain-adapted Stable Diffusion model fine-tuned on GTSRB via LoRA.
Headline result: classical Telea inpainting (73.0% recovery) outperforms all four diffusion variants we tested, including LoRA-fine-tuned Stable Diffusion (67.7%). The diffusion-variants comparison isolates the mechanism: target-class hallucination is reduced by class-conditioned prompting and nearly eliminated by LoRA fine-tuning, but a structural gap remains because generation introduces wrong-class errors that classical smearing avoids. The classical method's lead is preserved when ground-truth masks are replaced with realistic detector localizations.

## Repository structure

```
.
├── pipeline.py                          # ResNet-18 training on GTSRB
├── generate_patches.py                  # Adversarial patch generation (Brown et al. + EoT)
├── baseline_defenses.py                 # Gaussian blur, JPEG compression baselines
├── gradcam_analysis.py                  # Grad-CAM visualizations and metrics
├── patch_detector.py                    # Patch detection and localization
├── restoration.py                       # Telea + Stable Diffusion restoration backends
├── train_gtsrb_lora.py                  # GTSRB-domain LoRA fine-tuning
├── diagnostic_dilation.py               # n=455 sweep across 5 restoration methods
├── diagnostic_detector_mask.py          # Deployment test (detector mask vs ground truth)
├── visualize_restoration_examples.py    # Qualitative visualization grids
├── run_patch_size_sweep.py              # Scaffolding for patch-size regime sweep
├── patches/                             # Saved adversarial patch (.pt)
├── results/                             # JSON output from each evaluation
├── requirements.txt
└── README.md
```

Files excluded from the repo (see `.gitignore`):
- `venv/`, `__pycache__/` — local environment artifacts
- `data/` — GTSRB dataset, download separately
- `models/` — trained ResNet-18 weights (~45 MB)
- `lora_weights/` — trained LoRA adapters (~13 MB)
- `viz_examples/` — generated visualization grids

## Setup

this was developed and tested on windows laptop so, should work on linux too with minor changes (like, `num_workers > 0` instead of `0`).

```
git clone https://github.com/<your-username>/patchlens
cd patchlens
python -m venv venv
venv\Scripts\activate              # Windows
# source venv/bin/activate         # Linux/Mac
pip install -r requirements.txt
```

### Download the GTSRB dataset

The code expects the GTSRB dataset in `./data/`. Download from <https://benchmark.ini.rub.de/gtsrb_dataset.html> and extract so that `./data/GTSRB/` contains the canonical train/test split.

### Pretrained model weights

The trained ResNet-18 (`models/best_model.pth`) and LoRA adapters (`lora_weights/`) are not committed to the repo because of size. To regenerate:

```
python pipeline.py                  # Trains ResNet-18, saves to models/best_model.pth
python generate_patches.py          # Generates the adversarial patch, saves to patches/
python train_gtsrb_lora.py          # Fine-tunes Stable Diffusion via LoRA, saves to lora_weights/
```

Each of these takes between 30 minutes and 1 hour on a consumer GPU.

## Reproducing the main results

The headline numbers in the report are produced by:

```
python diagnostic_dilation.py
```

This evaluates all five restoration methods on the same 455 successful attacks, with mask dilation values of 5, 10, 15, and 20 pixels. Output is written to `results/restoration/dilation_diagnostic_full_500.json`. The report's Table 2 uses the dilation=5 numbers.

The deployment-realism comparison (Table 4) is produced by:

```
python diagnostic_detector_mask.py
```

Output is written to `results/restoration/dilation_diagnostic_detector.json`.

The qualitative restoration visualizations in the appendix are produced by:

```
set HF_HUB_OFFLINE=1
python visualize_restoration_examples.py --max_per_category 6 --num_images 250
```

Output is written to `viz_examples/grid_*.png`.

## Result files

The `results/` directory contains the raw JSON outputs that back every number in the report:

- `attack_results_target14.json` — per-class attack success rate for the generated patch
- `baseline_defenses.json` — Gaussian blur and JPEG compression baseline ASRs
- `dilation_diagnostic_full_500.json` — 5-method × 4-dilation restoration sweep (the headline result)
- `dilation_diagnostic_detector.json` — Telea and SD-LoRA recovery under detector masks (deployment test)
- `dilation_diagnostic_classcond.json`, `dilation_diagnostic_controlnet.json`, `dilation_diagnostic_lora.json` — intermediate per-method runs

## Citation

If this work is useful to you, please cite the original paper and the methods we benchmark: Brown et al. (2018) for the patch attack, Telea (2004) for classical inpainting, Rombach et al. (2022) for Stable Diffusion, Hu et al. (2022) for LoRA, Zhang et al. (2023) for ControlNet, and Kang et al. (2024) for DIFFender.

## Limitations

This codebase reproduces the experiments described in the report. It is not a maintained library; it is a research artifact tied to a specific evaluation setting (30% patch size, GTSRB, ResNet-18, non-adaptive attacker). See the report's Section 6.3 for a full discussion of limitations.

## License

MIT.
