"""
Grad-CAM interpretability utilities for PCN-DL.
Generates spatial attention heatmaps highlighting radiologically actionable biomarkers.
Applied to DenseNet121's final convolutional layer (layer 4.3) as described in the paper.
"""
import torch
import torch.nn.functional as F
import numpy as np


class GradCAM3D:
    """
    3D Gradient-weighted Class Activation Mapping.
    Generates visual explanations for the PCN-DL classification decisions.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate(self, input_tensor, task='task1', target_class=None):
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: (B, C, D, H, W) input CT volume
            task: 'task1' for subtype classification, 'task2' for malignancy stratification
            target_class: class index to explain (if None, uses predicted class)
        
        Returns:
            heatmap: (D, H, W) normalized Grad-CAM heatmap
            pred_class: predicted class index
        """
        self.model.eval()
        
        # Forward pass
        final_seg, cls_task1, cls_task2, _, _, _ = self.model(input_tensor)
        
        # Select task output
        if task == 'task1':
            output = cls_task1
        else:
            output = cls_task2
        
        # Get predicted class if not specified
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass for target class
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Compute Grad-CAM
        weights = self.gradients.mean(dim=[2, 3, 4], keepdim=True)  # Global average pool
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Normalize
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        # Resize to input size
        cam_tensor = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
        cam_resized = F.interpolate(
            cam_tensor,
            size=input_tensor.shape[2:],
            mode='trilinear',
            align_corners=False
        )
        
        return cam_resized.squeeze().numpy(), target_class


def get_denseNet_target_layer(model, task='task1'):
    """
    Get the final convolutional layer of DenseNet121 for Grad-CAM.
    The paper specifies 'layer 4.3' as the target for visualization.
    """
    if task == 'task1':
        densenet = model.cls_net_task1
    else:
        densenet = model.cls_net_task2
    
    # DenseNet121 final dense block's last conv layer
    # MONAI DenseNet121 structure: features -> denseblock4 -> denselayer16
    target = densenet.features.denseblock4.denselayer16.layers.conv2
    return target


def generate_confidence_score(output, target_class):
    """
    Compute confidence score for clinical trust.
    Uses softmax probability as the confidence measure.
    """
    probs = F.softmax(output, dim=1)
    confidence = probs[0, target_class].item()
    return confidence


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from model import PCNDL_System
    
    model = PCNDL_System(in_channels=4, seg_classes=2, cls_classes=4, malignancy_classes=2, base_c=16)
    
    # Get target layer for Grad-CAM
    target_layer = get_denseNet_target_layer(model, task='task1')
    grad_cam = GradCAM3D(model, target_layer)
    
    # Generate heatmap
    dummy_input = torch.randn(1, 4, 64, 64, 64, requires_grad=True)
    heatmap, pred_class = grad_cam.generate(dummy_input, task='task1')
    confidence = generate_confidence_score(
        model(dummy_input)[1], pred_class
    )
    
    print(f"Predicted class: {pred_class}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Heatmap shape: {heatmap.shape}")
