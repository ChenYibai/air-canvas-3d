import torch
from unet import UNet, SegmentationDataset
import numpy as np
import time

model = UNet(in_channels=4, out_channels=1)
model.load_state_dict(torch.load("models/unet_model.pth"))
model.eval()
dataset = SegmentationDataset(root="data", indices=list(range(1000, 1039)), img_size=(80,80))
dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)
inference_time, iou_score, num_test = 0.0, 0.0, 0
min_iou = 1.0
with torch.no_grad():
    for input_tensor, gt_mask in dataloader:
        start_time = time.time()
        output = model(input_tensor)
        end_time = time.time()
        inference_time += (end_time - start_time)
        pred_mask = (output.squeeze(0).squeeze(0) > 0).numpy().astype(bool)
        gt_mask = gt_mask.squeeze(0).squeeze(0) > 0
        gt_mask = gt_mask.cpu().numpy().astype(bool)
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        iou = intersection / union if union > 0 else 1.0
        iou_score += iou
        min_iou = min(min_iou, iou)
        num_test += 1
print(f"Average IOU: {iou_score / num_test:.4f}")
print(f"Minimum IOU: {min_iou:.4f}")
print(f"Average inference time: {inference_time * 1000 / num_test:.1f} ms")
