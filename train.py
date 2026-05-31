"""
Training pipeline for PCN-DL system.
Two-phase training strategy:
  Phase 1: Pre-train Mamba U-Net on segmentation task
  Phase 2: Joint fine-tuning of Mamba U-Net + DenseNet121 for hierarchical classification
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import PCNDL_System
from loss import PCNDL_Loss


class PCNDataset(Dataset):
    """
    Dataset for PCN-DL training.
    Expects preprocessed 4-phase CT volumes with segmentation masks and classification labels.
    """
    def __init__(self, data_dir, augment=False):
        self.data_dir = data_dir
        self.augment = augment
        self.samples = []
        # Expected structure:
        #   data_dir/
        #     case_001/
        #       ct_4phase.npy        # (4, 128, 128, 128)
        #       seg_mask.npy         # (128, 128, 128) or (2, 128, 128, 128)
        #       task1_label.npy      # scalar: 0=IPMN, 1=MCN, 2=SCN, 3=SPN
        #       task2_label.npy      # scalar: 0=Low-Intermediate, 1=High-Grade/Invasive
        for case_name in sorted(os.listdir(data_dir)):
            case_path = os.path.join(data_dir, case_name)
            if os.path.isdir(case_path):
                self.samples.append(case_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        case_path = self.samples[idx]
        ct = np.load(os.path.join(case_path, 'ct_4phase.npy'))          # (4, D, H, W)
        seg = np.load(os.path.join(case_path, 'seg_mask.npy'))          # (D, H, W)
        task1_label = np.load(os.path.join(case_path, 'task1_label.npy'))  # scalar
        task2_label = np.load(os.path.join(case_path, 'task2_label.npy'))  # scalar
        
        ct = torch.from_numpy(ct).float()
        seg = torch.from_numpy(seg).long()
        task1_label = torch.from_numpy(task1_label).long()
        task2_label = torch.from_numpy(task2_label).long()
        
        if self.augment:
            ct, seg = self._augment(ct, seg)
        
        return ct, seg, task1_label, task2_label

    def _augment(self, ct, seg):
        """Data augmentation: random cropping and rotation."""
        # Random horizontal flip
        if torch.rand(1) > 0.5:
            ct = torch.flip(ct, dims=[-1])
            seg = torch.flip(seg, dims=[-1])
        # Random vertical flip
        if torch.rand(1) > 0.5:
            ct = torch.flip(ct, dims=[-2])
            seg = torch.flip(seg, dims=[-2])
        return ct, seg


import numpy as np


def train_phase1(model, train_loader, val_loader, num_epochs=100, lr=1e-3, device='cuda'):
    """
    Phase 1: Pre-train Mamba U-Net on segmentation task only.
    Uses Dice + CE loss with deep supervision.
    """
    model.to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    seg_loss_fn = PCNDL_Loss(task1_weight=0.0, task2_weight=0.0)  # Only segmentation
    
    best_val_loss = float('inf')
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for ct, seg, _, _ in train_loader:
            ct, seg = ct.to(device), seg.to(device)
            optimizer.zero_grad()
            
            final_seg, cls_t1, cls_t2, seg1, seg2, seg3 = model(ct)
            loss, _ = seg_loss_fn(final_seg, cls_t1, cls_t2, seg1, seg2, seg3,
                                  seg, torch.zeros(ct.size(0), dtype=torch.long, device=device),
                                  torch.zeros(ct.size(0), dtype=torch.long, device=device))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for ct, seg, _, _ in val_loader:
                ct, seg = ct.to(device), seg.to(device)
                final_seg, cls_t1, cls_t2, seg1, seg2, seg3 = model(ct)
                loss, _ = seg_loss_fn(final_seg, cls_t1, cls_t2, seg1, seg2, seg3,
                                      seg, torch.zeros(ct.size(0), dtype=torch.long, device=device),
                                      torch.zeros(ct.size(0), dtype=torch.long, device=device))
                val_loss += loss.item()
        
        scheduler.step(val_loss)
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {epoch_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'checkpoints/phase1_best_model.pth')
    
    return model


def train_phase2(model, train_loader, val_loader, num_epochs=100, lr=1e-4, device='cuda',
                 cls_weights_task1=None, cls_weights_task2=None):
    """
    Phase 2: Joint fine-tuning of Mamba U-Net + DenseNet121.
    Full PCN-DL loss: L_seg + L_task1 + L_task2
    Class weights to address imbalance (e.g., IPMN: 45%, MCN: 10%, SCN: 25%, SPN: 20%).
    """
    model.to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    total_loss_fn = PCNDL_Loss(
        task1_weight=1.0,
        task2_weight=1.0,
        cls_weights_task1=cls_weights_task1,
        cls_weights_task2=cls_weights_task2
    )
    
    best_val_loss = float('inf')
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for ct, seg, task1_label, task2_label in train_loader:
            ct = ct.to(device)
            seg = seg.to(device)
            task1_label = task1_label.to(device)
            task2_label = task2_label.to(device)
            
            optimizer.zero_grad()
            final_seg, cls_t1, cls_t2, seg1, seg2, seg3 = model(ct)
            loss, loss_dict = total_loss_fn(
                final_seg, cls_t1, cls_t2, seg1, seg2, seg3,
                seg, task1_label, task2_label
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for ct, seg, task1_label, task2_label in val_loader:
                ct = ct.to(device)
                seg = seg.to(device)
                task1_label = task1_label.to(device)
                task2_label = task2_label.to(device)
                
                final_seg, cls_t1, cls_t2, seg1, seg2, seg3 = model(ct)
                loss, _ = total_loss_fn(
                    final_seg, cls_t1, cls_t2, seg1, seg2, seg3,
                    seg, task1_label, task2_label
                )
                val_loss += loss.item()
        
        scheduler.step(val_loss)
        print(f"Epoch {epoch+1}/{num_epochs} | Train: {epoch_loss/len(train_loader):.4f} | Val: {val_loss/len(val_loader):.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'checkpoints/phase2_best_model.pth')
    
    return model


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='PCN-DL Training Pipeline')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to preprocessed dataset')
    parser.add_argument('--phase', type=int, default=2, choices=[1, 2], help='Training phase (1=seg only, 2=joint)')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    os.makedirs('checkpoints', exist_ok=True)
    
    train_dataset = PCNDataset(os.path.join(args.data_dir, 'train'), augment=True)
    val_dataset = PCNDataset(os.path.join(args.data_dir, 'val'), augment=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    model = PCNDL_System(in_channels=4, seg_classes=2, cls_classes=4, malignancy_classes=2, base_c=16)
    
    if args.phase == 1:
        model = train_phase1(model, train_loader, val_loader, args.epochs, args.lr, args.device)
    else:
        # Load Phase 1 checkpoint if available
        if os.path.exists('checkpoints/phase1_best_model.pth'):
            model.load_state_dict(torch.load('checkpoints/phase1_best_model.pth'))
            print("Loaded Phase 1 pre-trained weights.")
        # Class weights based on epidemiologic prevalence (IPMN:45%, MCN:10%, SCN:25%, SPN:20%)
        cls_weights_t1 = [1.0/0.45, 1.0/0.10, 1.0/0.25, 1.0/0.20]
        model = train_phase2(model, train_loader, val_loader, args.epochs, 1e-4, args.device,
                             cls_weights_task1=cls_weights_t1)
