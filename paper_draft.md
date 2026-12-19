# Hierarchical and Multi-Scale Vision Transformer Ensemble for Land-Use and Land-Cover Classification on EuroSAT

**Author(s):** [Name], [Affiliation], [Email]

---

## Abstract

Land-use and land-cover (LULC) classification from satellite imagery underpins environmental monitoring, urban planning and agricultural assessment. We present an ensemble of two complementary Vision Transformer (ViT) architectures for this task: **Twins-SVT-Base**, which combines locally grouped and global sub-sampled self-attention, and **CrossViT-Base**, which fuses small- and large-patch token streams through cross-attention. Both ImageNet-pretrained backbones are fine-tuned on the RGB EuroSAT benchmark (27,000 Sentinel-2 images, 10 classes) under a regularisation strategy of strong geometric augmentation, Mixup/CutMix with label smoothing, gradient accumulation, mixed precision and Stochastic Weight Averaging (SWA). Their softmax probabilities are fused by soft voting. On an 80/20 split (21,600 training and 5,400 validation images), the individual models reach 99.09 % (Twins-SVT) and 99.11 % (CrossViT), and the equal-weight ensemble reaches **99.20 %** overall accuracy (macro F1 0.9916). Remaining errors are concentrated among spectrally similar vegetation classes (Pasture, Permanent Crop, Herbaceous Vegetation, Annual Crop).

**Keywords:** remote sensing, EuroSAT, vision transformer, Twins-SVT, CrossViT, ensemble learning, stochastic weight averaging, land-cover classification

---

## 1. Introduction

Satellite missions such as ESA's Sentinel-2 produce freely available, high-revisit imagery of the Earth's surface. Turning this imagery into reliable LULC maps requires classifiers that are robust to orientation, illumination and seasonal variation. Convolutional neural networks (CNNs) have dominated the field since the release of EuroSAT [1], where a fine-tuned ResNet-50 reached 98.57 % on RGB data. However, CNNs have limited receptive fields and struggle to model the long-range spatial context that separates, for example, a river from a highway or pasture from permanent crops.

Vision Transformers [2] model global context through self-attention but are data-hungry and lack the multi-scale inductive biases useful for remote-sensing scenes. Two later designs address these weaknesses in different ways:

- **Twins-SVT** [3] alternates *locally-grouped self-attention* (LSA) with *global sub-sampled attention* (GSA) in a hierarchical pyramid, capturing fine texture and global layout efficiently.
- **CrossViT** [4] processes two token streams at different patch sizes and exchanges information between them through cross-attention, giving explicit multi-scale reasoning.

Because these architectures encode different inductive biases, we hypothesise that their errors are partly uncorrelated and that combining them yields a stronger classifier.

**Contributions:**
1. A complementary two-transformer ensemble (hierarchical local–global attention + dual-branch multi-scale attention) for EuroSAT RGB classification.
2. A practical fine-tuning recipe (Mixup/CutMix, label smoothing, SWA, AMP, gradient accumulation) that trains both large backbones on a single GPU in 15 epochs.
3. A detailed per-class analysis and an evaluation of test-time augmentation (TTA) and stacking as fusion alternatives.

---

## 2. Related Work

**EuroSAT benchmarks.** Helber et al. [1] introduced EuroSAT and reported CNN baselines (GoogLeNet, ResNet-50). Later works examined transfer learning, attention-augmented CNNs and multispectral inputs.

**Transformers in remote sensing.** ViT [2], Swin [5], Twins [3] and CrossViT [4] have been adapted for scene classification, where hierarchical and multi-scale attention typically outperform plain ViTs on small aerial images.

**Ensembling and regularisation.** Soft-voting ensembles of heterogeneous models reduce variance. Most recently, Sharma-Tiwari and Sharma [11] compared several ViT architectures on EuroSAT and found Swin Transformer the strongest; combined with SWA, cosine annealing with warm restarts and data augmentation, it reached 99.19 % accuracy (weighted F1 99.18 %), the best published EuroSAT result we are aware of. Mixup [6], CutMix [7], label smoothing [8] and SWA [9] all improve generalisation under limited data.

> *[TODO: add 4–6 recent EuroSAT transformer papers with their reported accuracies for a comparison table.]*

---

## 3. Dataset

EuroSAT (RGB version) contains **27,000** 64×64-pixel Sentinel-2 image patches at 10 m ground sampling distance, covering 34 European countries and labelled into 10 classes:

| ID | Class | ID | Class |
|---|---|---|---|
| 0 | Annual Crop | 5 | Pasture |
| 1 | Forest | 6 | Permanent Crop |
| 2 | Herbaceous Vegetation | 7 | Residential |
| 3 | Highway | 8 | River |
| 4 | Industrial | 9 | Sea/Lake |

**Split.** The full image list was shuffled with a fixed seed (42) and divided **80/20**: 21,600 training and 5,400 validation images. Validation class counts range from 397 (Pasture) to 612 (Forest).

---

## 4. Methodology

### 4.1 Backbones

| Model | timm ID | Input | Params (approx.) | Key mechanism |
|---|---|---|---|---|
| Twins-SVT-Base | `twins_svt_base` | 224×224 | 55.3 M | Hierarchical LSA + GSA |
| CrossViT-Base | `crossvit_base_240` | 240×240 | 103.9 M | Dual-branch (small/large patch) cross-attention |

Both are initialised from ImageNet-pretrained weights. The classification head is replaced by a 10-way linear layer. The 64×64 inputs are bilinearly up-sampled to each model's native resolution.

### 4.2 Data Augmentation

Training (Albumentations): resize → horizontal flip (p = 0.5) → vertical flip (p = 0.5) → rotation ±180° (p = 0.5) → random brightness/contrast (p = 0.2) → ImageNet normalisation. Satellite scenes have no canonical orientation, so full rotation and flips are label-preserving.

Batch-level: **Mixup** (α = 0.8) and **CutMix** (α = 1.0) with **label smoothing** 0.1, trained with soft-target cross-entropy.

Validation: resize and normalisation only.

### 4.3 Training Configuration

| Hyper-parameter | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | 4 × 10⁻⁵ (constant) |
| Weight decay | 1 × 10⁻⁴ |
| Epochs | 15 |
| Batch size | 16 (× 4 gradient-accumulation steps = effective 64) |
| Precision | Automatic mixed precision (FP16) |
| Weight averaging | SWA (equal-weight average of the weights at the end of each of the last 5 epochs) |
| Seed | 42, deterministic cuDNN |
| Hardware | Single NVIDIA GPU (Kaggle) |

The SWA-averaged weights are used for all evaluation.

### 4.4 Ensemble Fusion

For an input *x*, let *p*ᵀ(*x*) and *p*ᶜ(*x*) be the softmax outputs of Twins-SVT and CrossViT. The ensemble prediction is

  ŷ = argmax_k [ w · pᵀ_k(x) + (1 − w) · pᶜ_k(x) ]

We evaluate equal weighting (w = 0.5) and a weight chosen by grid search over w ∈ [0, 1] in steps of 0.01.

We also study two optional extensions:
- **TTA:** averaging logits over the identity, horizontal flip, vertical flip and 90°/180°/270° rotations.
- **Stacking:** a multinomial logistic-regression meta-learner on the concatenated 20-dimensional probability vectors, evaluated with 5-fold stratified cross-validation.

![Architecture overview](Gemini_Generated_Image_robobxrobobxrobo.png)
*Figure 1. Overview of the proposed Twins-SVT + CrossViT ensemble.* [TODO: confirm figure]

---

## 5. Results

### 5.1 Overall Performance (80/20 split, 5,400 validation images)

| Method | Accuracy (%) | Macro F1 |
|---|---|---|
| Twins-SVT-Base (SWA) | 99.09 | 0.9905 |
| CrossViT-Base (SWA) | 99.11 | 0.9907 |
| **Proposed ensemble (Twins-SVT + CrossViT, equal weights)** | **99.20** | **0.9916** |
| Ensemble + 6-view TTA | 99.17 | 0.9913 |
| Stacking meta-learner (5-fold OOF) | 99.20 | — |

The ensemble improves on the best single model by about 0.1 percentage points, roughly 4–6 fewer errors out of 5,400. Neither TTA nor stacking gave a meaningful further gain, which suggests the rotation/flip invariance learned during training already saturates what geometric TTA can add.

### 5.2 Per-Class Results (Ensemble)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Annual Crop | 0.976 | 0.998 | 0.987 |
| Forest | 1.000 | 1.000 | 1.000 |
| Herbaceous Veg. | 0.983 | 0.986 | 0.984 |
| Highway | 0.990 | 0.998 | 0.994 |
| Industrial | 0.996 | 0.994 | 0.995 |
| Pasture | 0.987 | 0.980 | 0.984 |
| Permanent Crop | 0.994 | 0.968 | 0.981 |
| Residential | 0.997 | 0.998 | 0.998 |
| River | 0.996 | 0.993 | 0.995 |
| Sea/Lake | 1.000 | 0.998 | 0.999 |

### 5.3 Error Analysis

Forest, Sea/Lake and Residential are classified almost perfectly. Most errors involve agricultural and vegetation classes:

- **Permanent Crop → Annual Crop / Herbaceous Vegetation:** orchards and vineyards share row-structure textures with annual fields at 10 m resolution.
- **Pasture → Annual Crop / Herbaceous Vegetation:** homogeneous green surfaces with little discriminative structure in RGB.
- **River ↔ Highway:** thin linear features with similar geometry.

These confusions are consistent with prior EuroSAT studies and point to multispectral (NIR/SWIR) bands as the most promising route for further gains.

### 5.4 Comparison with Prior Work

| Method | Input | Accuracy (%) |
|---|---|---|
| ResNet-50 (Helber et al. [1]) | RGB | 98.57 |
| [TODO: add other published methods] | | |
| Optimized Swin Transformer + SWA + cosine warm restarts (Sharma-Tiwari & Sharma [11]) | RGB | 99.19 |
| **Ours (Twins-SVT + CrossViT ensemble)** | RGB | **99.20** |

---

## 6. Discussion

**Complementarity.** The two backbones reach nearly identical accuracy individually but distribute their errors differently (e.g. CrossViT has higher Permanent Crop recall, 0.978 vs 0.964), which the ensemble exploits.

**Efficiency.** Both models train in 15 epochs with a small, constant learning rate. SWA over the final epochs provided a stable checkpoint without validation-based early stopping.

**Limitations.**
1. Results are reported on a single 80/20 split with one seed. Repeated runs or k-fold cross-validation would give confidence intervals.
2. Only RGB bands are used.
3. The two backbones are large (~159 M parameters combined), which raises inference cost compared with a single CNN.

---

## 7. Conclusion

We proposed an ensemble of Twins-SVT and CrossViT vision transformers for EuroSAT LULC classification. With strong augmentation, Mixup/CutMix and SWA, the ensemble reaches **99.20 %** accuracy on an 80/20 split, outperforming each constituent model and classical CNN baselines, and matching the best previously published result (99.19 %, optimized Swin Transformer [11]) under the same protocol. Future work will extend the approach to the 13-band multispectral EuroSAT data, add lightweight distillation for deployment, and test cross-dataset generalisation (e.g. UC Merced, NWPU-RESISC45).

---

## References

[1] P. Helber, B. Bischke, A. Dengel, D. Borth, "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification," *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, vol. 12, no. 7, pp. 2217–2226, 2019.
[2] A. Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," *ICLR*, 2021.
[3] X. Chu et al., "Twins: Revisiting the Design of Spatial Attention in Vision Transformers," *NeurIPS*, 2021.
[4] C.-F. Chen, Q. Fan, R. Panda, "CrossViT: Cross-Attention Multi-Scale Vision Transformer for Image Classification," *ICCV*, 2021.
[5] Z. Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows," *ICCV*, 2021.
[6] H. Zhang, M. Cisse, Y. Dauphin, D. Lopez-Paz, "mixup: Beyond Empirical Risk Minimization," *ICLR*, 2018.
[7] S. Yun et al., "CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features," *ICCV*, 2019.
[8] C. Szegedy et al., "Rethinking the Inception Architecture for Computer Vision," *CVPR*, 2016.
[9] P. Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization," *UAI*, 2018.
[10] R. Wightman, "PyTorch Image Models (timm)," GitHub, 2019.
[11] A. Sharma-Tiwari, A. Sharma, "Reaching New Heights in EuroSAT Land Cover Classification with an Optimized Swin Transformer," in *Proc. 2025 IEEE 6th Int. Conf. Pattern Recognition and Machine Learning (PRML)*, 2025, pp. 116–123, doi: 10.1109/PRML66062.2025.11160304.
