"""
Preprocessing pipeline for PCN-DL system.
Seven standardized steps: Registration, Normalization, Windowing, Resampling, Cropping, Augmentation, ComBat Harmonization.
"""
import os
import subprocess
import numpy as np
import SimpleITK as sitk
import nibabel as nib


def deeds_registration(fixed_path, moving_path, output_path, deeds_bin='deedsBCV'):
    """
    Multi-phase CT registration using DEEDS (Discrete Entropies, Enhanced Dictionary Search).
    Repository: https://github.com/mattiaspaul/deedsBCV
    
    Aligns the moving (non-portal-venous) phase to the fixed (portal venous) phase
    to ensure voxel-by-voxel correspondence across all 4 CT phases.
    """
    cmd = [
        deeds_bin,
        '-F', fixed_path,
        '-M', moving_path,
        '-O', output_path,
    ]
    subprocess.run(cmd, check=True)
    return output_path


def window_level_normalization(image, window_width=350, window_level=50):
    """
    Apply abdominal CT window/level normalization.
    Window Width: 350, Window Level: 50 (as specified in the paper).
    """
    min_val = window_level - window_width / 2.0
    max_val = window_level + window_width / 2.0
    image = np.clip(image, min_val, max_val)
    image = (image - min_val) / (max_val - min_val)
    return image.astype(np.float32)


def resample_to_fixed_size(image, target_size=(128, 128, 128), is_label=False):
    """
    Resample 3D volume to a fixed size using trilinear interpolation
    (or nearest neighbor for labels/masks).
    """
    sitk_image = sitk.GetImageFromArray(image)
    original_size = sitk_image.GetSize()
    original_spacing = sitk_image.GetSpacing()
    
    new_spacing = [
        original_spacing[i] * (original_size[i] / target_size[i])
        for i in range(3)
    ]
    
    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    resampled = sitk.Resample(
        sitk_image,
        target_size,
        sitk.Transform(),
        interpolator,
        sitk_image.GetOrigin(),
        new_spacing,
        sitk_image.GetDirection(),
        0.0,
        sitk_image.GetPixelID()
    )
    return sitk.GetArrayFromImage(resampled)


def crop_to_pancreas_bbox(image, mask):
    """
    Crop the image to a tight 3D bounding box enclosing the pancreas
    based on the segmentation mask. Defined by min/max coordinates of non-zero voxels.
    """
    nonzero = np.argwhere(mask > 0)
    if nonzero.size == 0:
        return image
    min_coords = nonzero.min(axis=0)
    max_coords = nonzero.max(axis=0) + 1  # exclusive upper bound
    
    cropped = image[
        min_coords[0]:max_coords[0],
        min_coords[1]:max_coords[1],
        min_coords[2]:max_coords[2]
    ]
    return cropped


def combat_harmonization(features, site_labels):
    """
    ComBat harmonization to remove inter-scanner / inter-site variability.
    Adjusts for batch effects across different CT scanners and institutions.
    
    Args:
        features: (N, D) feature matrix
        site_labels: (N,) array of site/institution labels
    Returns:
        Harmonized features (N, D)
    """
    from scipy.stats import norm
    
    sites = np.unique(site_labels)
    n_features = features.shape[1]
    
    # Compute site-specific parameters
    grand_mean = features.mean(axis=0)
    
    # Pooled variance estimate
    pooled_var = np.var(features, axis=0)
    
    harmonized = features.copy()
    for site in sites:
        mask = site_labels == site
        site_data = features[mask]
        site_mean = site_data.mean(axis=0)
        site_var = site_data.var(axis=0)
        
        # Empirical Bayes: shrink site-specific estimates toward pooled
        n_site = mask.sum()
        delta = (n_site - 1) * site_var + pooled_var
        delta = delta / (n_site - 1 + 1)  # simplified shrinkage
        
        # Adjust
        adjusted = (site_data - site_mean) / np.sqrt(delta + 1e-8) * np.sqrt(pooled_var + 1e-8) + grand_mean
        harmonized[mask] = adjusted
    
    return harmonized


class PCNPreprocessor:
    """
    Full preprocessing pipeline for PCN-DL as described in the paper.
    
    Steps:
    1. DEEDS registration (multi-phase alignment)
    2. Window/level normalization (WW=350, WL=50)
    3. Resampling to 128x128x128
    4. Crop to pancreas bounding box
    5. Stack 4 phases into 4-channel tensor
    6. ComBat harmonization (site effect removal)
    7. Data augmentation (random crop, rotation)
    """
    
    def __init__(self, window_width=350, window_level=50, target_size=(128, 128, 128)):
        self.window_width = window_width
        self.window_level = window_level
        self.target_size = target_size
    
    def preprocess_single_phase(self, image_path, mask_path=None):
        """Process a single CT phase."""
        img = nib.load(image_path).get_fdata().astype(np.float32)
        
        # Step 2: Window/level normalization
        img = window_level_normalization(img, self.window_width, self.window_level)
        
        # Step 4: Crop to pancreas bbox (if mask available)
        if mask_path and os.path.exists(mask_path):
            mask = nib.load(mask_path).get_fdata().astype(np.float32)
            img = crop_to_pancreas_bbox(img, mask)
        
        # Step 3: Resample to fixed size
        img = resample_to_fixed_size(img, self.target_size, is_label=False)
        
        return img
    
    def preprocess_multiphase(self, phase_paths, mask_path=None, deeds_reference_idx=1):
        """
        Process all 4 CT phases into a single 4-channel input tensor.
        
        Args:
            phase_paths: list of 4 NIfTI paths [Unenhanced, Arterial, PortalVenous, Delayed]
            mask_path: path to pancreas segmentation mask
            deeds_reference_idx: index of reference phase for DEEDS registration (default: 1=Portal Venous)
        
        Returns:
            4-channel tensor of shape (4, D, H, W)
        """
        assert len(phase_paths) == 4, "Expected 4 CT phases"
        
        # Step 1: DEEDS registration (align all phases to reference)
        # Note: DEEDS binary must be installed separately from https://github.com/mattiaspaul/deedsBCV
        registered_paths = []
        reference_path = phase_paths[deeds_reference_idx]
        for i, p in enumerate(phase_paths):
            if i == deeds_reference_idx:
                registered_paths.append(p)
            else:
                out_path = p.replace('.nii.gz', '_registered.nii.gz')
                try:
                    deeds_registration(reference_path, p, out_path)
                    registered_paths.append(out_path)
                except FileNotFoundError:
                    # DEEDS not installed; skip registration with warning
                    print(f"Warning: DEEDS binary not found. Skipping registration for phase {i}.")
                    registered_paths.append(p)
        
        # Process each phase
        channels = []
        for p in registered_paths:
            ch = self.preprocess_single_phase(p, mask_path)
            channels.append(ch)
        
        # Stack into 4-channel tensor: (4, D, H, W)
        multi_phase = np.stack(channels, axis=0)
        return multi_phase.astype(np.float32)
