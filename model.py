import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import DenseNet121

class ChannelSpatialAttention3d(nn.Module):
    """
    Attention mechanism as described in the paper:
    'Through 1x1xC convolutions, the model combines spatial correlations into an HxWx1 format. 
    Simultaneously, channel attention is achieved through average pooling'
    """
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv3d(in_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_att(x)
        x_ca = x * ca
        sa = self.spatial_att(x_ca)
        return x_ca * sa

class MambaSequenceModeling3D(nn.Module):
    """
    Placeholder for the actual 3D State Space Model (Mamba) layer.
    The paper mentions 'Mamba U-Net's innovative sequence processing approach'.
    Since standard PyTorch doesn't include mamba_ssm natively for 3D, this serves 
    as the integration point for Mamba layers (e.g., U-Mamba or Vision Mamba blocks).
    """
    def __init__(self, channels):
        super().__init__()
        # In a real setup with mamba_ssm installed, this would be:
        # self.mamba = Mamba(...) 
        # Here we use a residual block as a placeholder for sequence modeling
        self.proj = nn.Conv3d(channels, channels, kernel_size=1)
        
    def forward(self, x):
        # Mamba typically processes flattened sequences: (B, C, H, W, D) -> (B, L, C)
        # B, C, H, W, D = x.shape
        # L = H * W * D
        # x_flat = x.view(B, C, L).transpose(1, 2)
        # out = self.mamba(x_flat)
        # out = out.transpose(1, 2).view(B, C, H, W, D)
        return x + self.proj(x)

class MambaBottleneck(nn.Module):
    """
    Bottleneck section of Mamba U-Net.
    Processes the most condensed and abstract features.
    Incorporates 'dilated and deformable convolutions'.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Dilated Convolutions
        self.dilated_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Deformable Convolutions placeholder (Standard PyTorch uses regular convs unless torchvision.ops.DeformConv2d is used, 3D requires custom ops)
        self.deformable_conv = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1), # Proxy for DeformConv3d
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Mamba sequence modeling
        self.mamba_block = MambaSequenceModeling3D(out_channels)

    def forward(self, x):
        x = self.dilated_conv(x)
        x = self.deformable_conv(x)
        x = self.mamba_block(x)
        return x

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.att = ChannelSpatialAttention3d(out_channels)
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x_att = self.att(x)
        p = self.pool(x_att)
        return x_att, p

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv1 = nn.Conv3d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = self.up(x)
        # Ensure dimensions match in case of odd sizes
        diffZ = skip.size()[2] - x.size()[2]
        diffY = skip.size()[3] - x.size()[3]
        diffX = skip.size()[4] - x.size()[4]
        x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                      diffY // 2, diffY - diffY // 2,
                      diffZ // 2, diffZ - diffZ // 2])
        # Skip connection: weighting / multi-scale fusion
        x = torch.cat([skip, x], dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x

class PCNDL_System(nn.Module):
    """
    AI-driven diagnostic decision support system (PCN-DL)
    Integrates 3D Mamba U-Net segmentation with hierarchical DenseNet121 classification.
    
    Hierarchical Classification:
        Task 1: 4-way PCN subtype classification (IPMN / MCN / SCN / SPN)
        Task 2: Mucinous lesion malignancy stratification (Low-Intermediate vs High-Grade/Invasive)
    """
    def __init__(self, in_channels=4, seg_classes=2, cls_classes=4, malignancy_classes=2, base_c=16):
        super().__init__()
        # ---------------------------------------------------------
        # 1. 3D Mamba U-Net Segmentation Network
        # ---------------------------------------------------------
        self.enc1 = EncoderBlock(in_channels, base_c)
        self.enc2 = EncoderBlock(base_c, base_c*2)
        self.enc3 = EncoderBlock(base_c*2, base_c*4)
        self.enc4 = EncoderBlock(base_c*4, base_c*8)
        
        self.bottleneck = MambaBottleneck(base_c*8, base_c*16)
        
        self.dec4 = DecoderBlock(base_c*16, base_c*8, base_c*8)
        self.dec3 = DecoderBlock(base_c*8, base_c*4, base_c*4)
        self.dec2 = DecoderBlock(base_c*4, base_c*2, base_c*2)
        self.dec1 = DecoderBlock(base_c*2, base_c, base_c)
        
        # Deep supervision outputs (auxiliary outputs at various decoder levels)
        self.ds3 = nn.Conv3d(base_c*4, seg_classes, kernel_size=1)
        self.ds2 = nn.Conv3d(base_c*2, seg_classes, kernel_size=1)
        self.ds1 = nn.Conv3d(base_c, seg_classes, kernel_size=1)
        self.final_seg = nn.Conv3d(base_c, seg_classes, kernel_size=1)
        
        # ---------------------------------------------------------
        # 2. Hierarchical DenseNet121 Classification Network
        # ---------------------------------------------------------
        # "concatenating the features extracted by Mamba with the input of DenseNet121"
        # Decoder outputs (layers 3-5) concatenated to DenseNet121 inputs after adaptive average pooling
        # We concatenate original multi-phase CT input (4ch) + Decoder features (base_c ch)
        densenet_in_channels = base_c + in_channels
        
        # Task 1: 4-way PCN subtype classification (IPMN/MCN/SCN/SPN)
        self.cls_net_task1 = DenseNet121(
            spatial_dims=3,
            in_channels=densenet_in_channels,
            out_channels=cls_classes
        )
        
        # Task 2: Mucinous lesion malignancy stratification (Low-Intermediate vs High-Grade/Invasive)
        self.cls_net_task2 = DenseNet121(
            spatial_dims=3,
            in_channels=densenet_in_channels,
            out_channels=malignancy_classes
        )

    def forward(self, x):
        # 1. Feature Extraction & Segmentation
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        s4, p4 = self.enc4(p3)
        
        b = self.bottleneck(p4)
        
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        
        seg3 = self.ds3(d3)
        seg2 = self.ds2(d2)
        seg1 = self.ds1(d1)
        final_seg = self.final_seg(d1)
        
        # 2. Hierarchical Classification
        # Concatenate Mamba U-Net decoder features with original multi-phase CT input
        cls_input = torch.cat([x, d1], dim=1) 
        
        # Task 1: 4-way subtype classification
        cls_output_task1 = self.cls_net_task1(cls_input)
        
        # Task 2: Malignancy stratification (applied to mucinous lesions only)
        cls_output_task2 = self.cls_net_task2(cls_input)
        
        if self.training:
            return final_seg, cls_output_task1, cls_output_task2, seg1, seg2, seg3
        else:
            return final_seg, cls_output_task1, cls_output_task2

