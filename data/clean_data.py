import sys
sys.path.append(".")
import torch, cv2, numpy as np
from models.unet import UNet
model = UNet(in_channels=4, out_channels=1)
model.load_state_dict(torch.load("models/unet_model.pth"))
from torchvision import tv_tensors
from torchvision.transforms import v2
from PIL import Image

indices = list(range(502, 517))
transform = v2.Compose([v2.Resize((80, 80)), v2.ToTensor()])
for idx in indices:
    img = Image.open(f"data/{idx}.jpg").convert("RGB")
    size = img.size
    mask = tv_tensors.Mask(Image.open(f"data/{idx}_GT.jpg"))
    lower = tv_tensors.Mask(Image.open(f"data/{idx}_lower.jpg"))
    orig_mask = (mask.clone() > 127).squeeze().numpy()
    orig_lower = (lower.clone() > 127).squeeze().numpy()
    img, mask, lower = transform(img, mask, lower) # Augment
    mask = (mask > 127).float()
    lower = (lower > 127).float()
    input_tensor = torch.cat([img, lower], dim=0)
    with torch.no_grad():
        pred = model(input_tensor.unsqueeze(0)).squeeze().numpy()
    pred = cv2.resize(pred, size)
    clean = np.where(np.abs(pred) > 4.6, pred > 0, orig_mask)
    lower_bound = orig_lower.astype(np.uint8) * 255
    upper_bound = cv2.dilate(lower_bound, np.ones((31, 31), dtype=np.uint8))
    lower_bound = cv2.dilate(lower_bound, np.ones((11, 11), dtype=np.uint8))
    clean = clean & (upper_bound > 0) | (lower_bound > 0)
    clean = clean.astype(np.uint8) * 255
    # cv2.imwrite(f"data/{idx}_GT.jpg", clean)
    img = cv2.imread(f"data/{idx}.jpg")
    cv2.imshow("Cleaned Mask", np.where((clean > 0)[:,:,None], img // 2 + np.array([255, 0, 0], dtype=np.uint8) // 2, img))
    if cv2.waitKey(0) & 0xFF == ord("q"):
        break
cv2.destroyAllWindows()
