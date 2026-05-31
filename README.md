# PCN-DL: AI-Driven Diagnostic Pathway for Pancreatic Cystic Neoplasms

This repository contains the official implementation of the **PCN-DL** model.

## Overview

**PCN-DL** is a comprehensive diagnostic decision-support system designed for real-world clinical deployment. It achieves simultaneous four-way histopathologic Pancreatic Cystic Neoplasm (PCN) classification (IPMN, MCN, SCN, SPN) and dynamic mucinous lesion malignancy risk stratification aligned with WHO 2019 criteria. 

The core architecture integrates a novel **3D Mamba U-Net** for volumetric lesion characterization with a hierarchical **DenseNet121** for classification.

## Repository Structure

```
paper/
├── model.py            # PCN-DL model: 3D Mamba U-Net + Hierarchical DenseNet121
├── loss.py             # Loss functions: Dice+CE (seg), Weighted CE (cls), Deep Supervision
├── preprocess.py       # Preprocessing pipeline: DEEDS, normalization, resampling, ComBat
├── train.py            # Two-phase training pipeline (Phase 1: seg, Phase 2: joint)
├── gradcam_utils.py    # Grad-CAM interpretability and confidence scoring
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── DOCUMENTATION.md    # Detailed technical documentation for reviewers
```

## Architecture Highlights

1. **3D Mamba U-Net (Segmentation Module)**:
   - **Encoder**: Employs Channel and Spatial Attention mechanisms to focus on critical features.
   - **Bottleneck**: Incorporates dilated and deformable convolutions alongside sequence modeling (Mamba) to efficiently capture fine details, complex patterns, and long-range spatial dependencies without losing resolution.
   - **Decoder & Deep Supervision**: Utilizes skip connections for multi-scale feature fusion and auxiliary deep supervision outputs at multiple levels for robust training.

2. **Hierarchical DenseNet121 (Classification Module)**:
   - **Task 1**: 4-way PCN subtype classification (IPMN / MCN / SCN / SPN)
   - **Task 2**: Mucinous lesion malignancy stratification (Low-Intermediate dysplasia vs High-Grade / Invasive carcinoma)
   - The high-level spatial and contextual features extracted by the Mamba U-Net decoder are concatenated with the original normalized multi-phase CT input.
   - The fused multi-modal tensor is passed into two separate 3D DenseNet121 heads for hierarchical classification.

3. **Grad-CAM Interpretability**:
   - Spatial attention heatmaps highlighting radiologically actionable biomarkers.
   - Confidence scoring for clinical trust.

## Requirements

```bash
pip install -r requirements.txt
```
*(Note: If using native Mamba components, the `mamba_ssm` library and its hardware-specific dependencies will also be required. DEEDS registration requires [mattiaspaul/deedsBCV](https://github.com/mattiaspaul/deedsBCV).)*

## Quick Start

```python
import torch
from model import PCNDL_System

# Initialize the PCN-DL system
# Input: 4 channels (Unenhanced, Arterial, Portal Venous, Delayed phases)
# Segmentation: 2 classes (Background, PCN)
# Task 1: 4-way subtype (IPMN, MCN, SCN, SPN)
# Task 2: 2-way malignancy (Low-Intermediate vs High-Grade/Invasive)
model = PCNDL_System(in_channels=4, seg_classes=2, cls_classes=4, malignancy_classes=2, base_c=16)
model.eval()

# Dummy input: Batch Size=1, Channel=4, Depth=128, Height=128, Width=128
# Note: Ensure input is normalized (window width 350, level 50) and all 4 phases are co-registered using DEEDS.
dummy_input = torch.randn(1, 4, 128, 128, 128)

with torch.no_grad():
    final_seg, cls_task1, cls_task2 = model(dummy_input)

print(f"Segmentation: {final_seg.shape}")       # (1, 2, 128, 128, 128)
print(f"Subtype (Task 1): {cls_task1.shape}")    # (1, 4)
print(f"Malignancy (Task 2): {cls_task2.shape}") # (1, 2)
```

## Preprocessing

The preprocessing pipeline (`preprocess.py`) implements the 7 standardized steps described in the paper:

1. **DEEDS Registration** – Non-linear deformable alignment of 4 CT phases ([mattiaspaul/deedsBCV](https://github.com/mattiaspaul/deedsBCV))
2. **Window/Level Normalization** – Abdominal window (WW=350, WL=50)
3. **Resampling** – Trilinear interpolation to 128×128×128
4. **Cropping** – Tight 3D bounding box around pancreas mask
5. **Stacking** – 4 phases into 4-channel tensor (4×128×128×128)
6. **ComBat Harmonization** – Inter-scanner/site variability removal
7. **Augmentation** – Random cropping and rotation (training only)

```python
from preprocess import PCNPreprocessor

preprocessor = PCNPreprocessor(window_width=350, window_level=50)
multi_phase = preprocessor.preprocess_multiphase(
    phase_paths=['unenhanced.nii.gz', 'arterial.nii.gz', 'portal_venous.nii.gz', 'delayed.nii.gz'],
    mask_path='pancreas_mask.nii.gz'
)
# Output: (4, 128, 128, 128) float32 tensor
```

## Training

Two-phase training strategy:

### Phase 1: Segmentation Pre-training
```bash
python train.py --data_dir /path/to/data --phase 1 --epochs 100 --batch_size 16 --lr 1e-3
```

### Phase 2: Joint Fine-tuning (Seg + Classification)
```bash
python train.py --data_dir /path/to/data --phase 2 --epochs 100 --batch_size 16 --lr 1e-4
```

Training configuration:
- **Optimizer**: ADAM (weight decay=0.0005)
- **Batch Size**: 16
- **Loss**: Dice + CE (segmentation with deep supervision) + Weighted CE (classification, class weights based on epidemiologic prevalence)
- **Class Weights (Task 1)**: IPMN:45%, MCN:10%, SCN:25%, SPN:20%

## Interpretability (Grad-CAM)

```python
from gradcam_utils import GradCAM3D, get_denseNet_target_layer, generate_confidence_score

target_layer = get_denseNet_target_layer(model, task='task1')
grad_cam = GradCAM3D(model, target_layer)

heatmap, pred_class = grad_cam.generate(input_tensor, task='task1')
confidence = generate_confidence_score(output, pred_class)
```

## Citation
If you find this code helpful in your research, please cite our paper:
*(Citation details pending publication)*
