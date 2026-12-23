# EuroSAT ViT Ensemble: Twins-SVT + CrossViT for remote-sensing scene classification

Two vision transformers with different inductive biases, **Twins-SVT** (local plus global sub-sampled attention) and **CrossViT** (small and large patch streams joined by cross-attention), are fine-tuned separately and combined by soft voting. Because their errors overlap only partly, the ensemble fixes mistakes that each model makes alone.

Paper draft (LaTeX) in `paper/`, all experiments and logs in `experiments/`.

## How it was tested
Each model is trained with 3 seeds (1, 2, 42) on the same 80/20 split per dataset; accuracy, macro F1, per-model error overlap and inference time are logged to `experiments/results*/*_summary.json`.

## Results (mean of the 3 seeds)

| Dataset | Val images | Twins-SVT | CrossViT | Ensemble (mean ± sd) | Ensemble macro F1 |
|---|---|---|---|---|---|
| EuroSAT (RGB, 10 classes) | 5,400 | 99.10 % | 99.05 % | **99.22 ± 0.05 %** | 99.18 % |
| UC Merced (21 classes) | 420 | 98.89 % | 98.89 % | **99.37 ± 0.22 %** | 99.25 % |
| AID (30 classes) | 5,000 | 97.56 % | 97.23 % | **97.84 ± 0.03 %** | 97.71 % |
| NWPU-RESISC45 (45 classes) | 25,200 | 95.08 % | 94.36 % | **95.46 ± 0.04 %** | 95.46 % |

- On EuroSAT the ensemble fixed 21 to 28 errors per seed that one of the two models made.
- Inference cost on EuroSAT: Twins-SVT about 9 ms/image, CrossViT about 15 ms/image.
- Remaining EuroSAT errors sit among spectrally similar vegetation classes (pasture, permanent crop, herbaceous vegetation, annual crop).

## Accuracy vs cost: other ways to combine the two models (EuroSAT, `results_methods/`)

| Method | Accuracy | Note |
|---|---|---|
| Soft-voting ensemble (teacher) | 99.17 % | two backbones at inference |
| Cross-attention fusion head | 99.11 % | 3.7 M extra parameters, 20 min training |
| Deep mutual learning (averaged) | 99.17 % | 138 min joint training |
| Twins-SVT-Small student alone | 99.07 % | 23.6 M parameters, 1.9 ms/image |
| Same student with ensemble distillation (T = 2, α = 0.5) | 98.98 % | distillation did not beat training the student alone |

## Ablation (`results_abl/`)
Stochastic Weight Averaging helps more than Mixup/CutMix here (EuroSAT, seed 42). Twins-SVT: final epoch 98.72 % vs 99.07 % with SWA, and 99.13 % with SWA but no Mixup/CutMix. CrossViT: final epoch 98.94 % vs 99.20 % with SWA when trained without Mixup/CutMix (99.15 % vs 99.20 % with it).

## Tech stack
Python, PyTorch, `timm` (Twins-SVT, CrossViT), scikit-learn metrics, Kaggle GPU notebooks, LaTeX for the paper.

## Recipe
ImageNet-pretrained `timm` backbones, strong geometric augmentation, Mixup/CutMix with label smoothing, mixed precision, gradient accumulation, SWA, 15 epochs on a single Kaggle GPU. Scripts: `experiments/kaggle_run*.py` (training), `methods_*.py` (fusion, mutual learning, distillation), `analyze.py` (tables and confusion matrices).

## Status
Paper in preparation. The same-protocol baseline models for the comparison table are still being trained.
