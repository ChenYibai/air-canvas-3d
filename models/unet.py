import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[32, 64, 128]):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        for feature in features:
            self.encoder.append(DoubleConv(in_channels, feature))
            in_channels = feature
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.up_convs = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for feature in reversed(features):
            self.up_convs.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.decoder.append(DoubleConv(feature * 2, feature))
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []
        for encode in self.encoder:
            x = encode(x)
            skip_connections.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]
        for idx in range(len(self.up_convs)):
            x = self.up_convs[idx](x)
            skip = skip_connections[idx]
            x = torch.cat([skip, x], dim=1)
            x = self.decoder[idx](x)
        return self.final_conv(x)

from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from torchvision import tv_tensors
from PIL import Image
import os
import cv2
import numpy as np

class SegmentationDataset(Dataset):
    def __init__(self, root, indices, img_size=(80,80)):
        self.root = root
        self.indices = indices
        self.img_size = img_size
        self.transform = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=90),
            v2.RandomResizedCrop(size=img_size, scale=(0.8, 1.0)),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            v2.ToTensor(),
        ])
        self.bg_transform = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=15),
            v2.RandomResizedCrop(size=img_size, scale=(0.05, 0.2)),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            v2.ToTensor(),
        ])
        self.bg = Image.open(os.path.join(self.root, "bg0.jpg")).convert("RGB")

    def __len__(self):
        return len(self.indices)
    
    def _add_noise(self, color: torch.Tensor):
        """color: shape (3,) with RGB values in [0, 1]"""
        img = cv2.cvtColor((color.numpy() * 255).astype(np.uint8)[None, None, :], cv2.COLOR_RGB2HSV)
        noise = np.random.randn(2, 2, 3) * np.array([1, 10, 20])
        noise = cv2.resize(noise, self.img_size[::-1], interpolation=cv2.INTER_CUBIC)
        img = torch.from_numpy(cv2.cvtColor(np.clip(img + noise, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)).permute(2, 0, 1).float() / 255
        return img

    def __getitem__(self, idx):
        i = self.indices[idx]
        img = Image.open(os.path.join(self.root, f"{i}.jpg")).convert("RGB")
        mask = tv_tensors.Mask(Image.open(os.path.join(self.root, f"{i}_GT.jpg")))
        lower = tv_tensors.Mask(Image.open(os.path.join(self.root, f"{i}_lower.jpg")))
        img, mask, lower = self.transform(img, mask, lower) # Augment
        mask = (mask > 127).float()
        lower = (lower > 127).float()
        if i < 300: # 0 ~ 299: Synthetic data; 300 ~ : Real data + pseudo label
            # Erode dark edges
            mask = mask.numpy().astype(np.uint8) * 255
            mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8))
            mask2 = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=2)
            mask = torch.from_numpy(mask).bool()
            mask2 = torch.from_numpy(mask2).bool()
            mask = (mask2 | (mask & (img.sum(dim=0) > 1.5))).float()
            # Randomly dilate lower bound
            lower = lower.numpy().astype(np.uint8) * 255
            kernel_size = torch.randint(0, 3, (1,)).item() * 2 + 1
            lower = cv2.dilate(lower, np.ones((kernel_size, kernel_size), dtype=np.uint8))
            lower = torch.from_numpy(lower) / 255
            # Impose on background & Soften edges
            if np.random.rand() < 0.5: # Preset background
                bg_trans = self.bg_transform(self.bg)
            else: # Synthetic hard background
                noise_mask = np.random.randn(*self.img_size)
                kernel_size = self.img_size[0] // 4 * 2 + 1
                noise_mask = cv2.GaussianBlur(noise_mask, (kernel_size, kernel_size), 0) > 0
                noise_mask = torch.from_numpy(noise_mask).bool()
                skin = self._add_noise(img[:, mask.bool().squeeze(0)].mean(dim=1))
                other = self._add_noise(torch.rand(3))
                bg_trans = torch.where(noise_mask, skin, other)
            img = torch.where(mask.bool(), img, bg_trans)
            kernel = torch.eye(3).view(3, 3, 1, 1).repeat(1, 1, 3, 3) * torch.tensor([[1,2,1],[2,4,2],[1,2,1]]) / 16
            img = F.conv2d(img.unsqueeze(0), weight=kernel, padding=1).squeeze(0)
        return torch.cat([img, lower], dim=0), mask # Shapes: (4, H, W), (1, H, W)

# ----- Training configuration -----
model = UNet(in_channels=4, out_channels=1)
model.load_state_dict(torch.load("models/unet_model.pth"))
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
criterion = torch.nn.BCEWithLogitsLoss()

indices = list(range(0, 287)) + list(range(300, 354))
dataset = SegmentationDataset("data", indices, img_size=(80,80))
loader = DataLoader(dataset, batch_size=64, shuffle=True)

# ----- Training loop -----
def train():
    n_epochs = 20
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        for imgs, masks in loader:
            optimizer.zero_grad()
            preds = model(imgs)
            loss = criterion(preds, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch+1}/{n_epochs} - Loss: {epoch_loss/len(loader):.4f}")
    torch.save(model.state_dict(), "models/unet_model.pth")

if __name__ == "__main__":
    train()
