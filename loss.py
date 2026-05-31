import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice Loss for volumetric segmentation."""
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred_softmax = F.softmax(pred, dim=1)
        num_classes = pred.shape[1]
        total_loss = 0.0
        for c in range(num_classes):
            pred_c = pred_softmax[:, c].contiguous().view(-1)
            target_c = (target[:, c] if target.shape[1] == num_classes 
                        else (target == c).float()).view(-1)
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            total_loss += (1.0 - dice)
        return total_loss / num_classes


class DeepSupervisionSegLoss(nn.Module):
    """
    Combined Dice + Cross-Entropy loss with deep supervision.
    Auxiliary outputs from decoder levels 1-3 are weighted less than the final output.
    """
    def __init__(self, dice_weight=0.5, ce_weight=0.5, ds_weights=(1.0, 0.5, 0.25)):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.ds_weights = ds_weights
        self.dice = DiceLoss()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, final_seg, seg1, seg2, seg3, target):
        # Ensure target is 5D: (B, C, D, H, W) for interpolation
        if target.dim() == 4:
            target_5d = target.unsqueeze(1).float()  # (B, 1, D, H, W)
        else:
            target_5d = target.float()
        
        # Final segmentation loss (full weight)
        loss = self.dice_weight * self.dice(final_seg, target) + \
               self.ce_weight * self.ce(final_seg, target)
        
        # Deep supervision losses (progressively reduced weights)
        ds_outputs = [seg1, seg2, seg3]
        for ds_out, w in zip(ds_outputs, self.ds_weights):
            # Downsample target to match deep supervision output size
            ds_target_5d = F.interpolate(
                target_5d, size=ds_out.shape[2:], mode='nearest'
            )
            ds_target = ds_target_5d.squeeze(1).long()  # (B, D, H, W)
            loss += w * (self.dice_weight * self.dice(ds_out, ds_target) + \
                        self.ce_weight * self.ce(ds_out, ds_target))
        return loss


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted Cross-Entropy Loss for classification tasks.
    Addresses class imbalance (e.g., IPMN: 45%, MCN: 10%, SCN: 25%, SPN: 20%).
    """
    def __init__(self, weight=None):
        super().__init__()
        if weight is not None:
            self.weight = torch.tensor(weight, dtype=torch.float32)
        else:
            self.weight = None
        self.ce = nn.CrossEntropyLoss()

    def forward(self, pred, target):
        if self.weight is not None and self.weight.device != pred.device:
            self.weight = self.weight.to(pred.device)
        loss = F.cross_entropy(pred, target, weight=self.weight)
        return loss


class PCNDL_Loss(nn.Module):
    """
    Total loss for PCN-DL system:
    L_total = L_seg + λ1 * L_task1 + λ2 * L_task2
    
    L_seg: Dice + CE with deep supervision
    L_task1: Weighted CE for 4-way subtype classification
    L_task2: Weighted CE for malignancy stratification
    """
    def __init__(self, seg_dice_weight=0.5, seg_ce_weight=0.5,
                 task1_weight=1.0, task2_weight=1.0,
                 cls_weights_task1=None, cls_weights_task2=None,
                 ds_weights=(1.0, 0.5, 0.25)):
        super().__init__()
        self.task1_weight = task1_weight
        self.task2_weight = task2_weight
        
        self.seg_loss = DeepSupervisionSegLoss(
            dice_weight=seg_dice_weight,
            ce_weight=seg_ce_weight,
            ds_weights=ds_weights
        )
        self.cls_loss_task1 = WeightedCrossEntropyLoss(weight=cls_weights_task1)
        self.cls_loss_task2 = WeightedCrossEntropyLoss(weight=cls_weights_task2)

    def forward(self, final_seg, cls_task1, cls_task2, seg1, seg2, seg3,
                seg_target, task1_target, task2_target):
        l_seg = self.seg_loss(final_seg, seg1, seg2, seg3, seg_target)
        l_task1 = self.cls_loss_task1(cls_task1, task1_target)
        l_task2 = self.cls_loss_task2(cls_task2, task2_target)
        return l_seg + self.task1_weight * l_task1 + self.task2_weight * l_task2, \
               {'seg': l_seg.item(), 'task1': l_task1.item(), 'task2': l_task2.item()}
