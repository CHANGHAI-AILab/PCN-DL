import torch
from model import PCNDL_System

model = PCNDL_System(in_channels=4)
model.eval()
x = torch.randn(1, 4, 64, 64, 64)
seg, cls = model(x)
print("Segmentation mask shape:", seg.shape)
print("Classification output shape:", cls.shape)
