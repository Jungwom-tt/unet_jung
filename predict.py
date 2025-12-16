import os
from pathlib import Path

import torch
from PIL import Image

from model import UNet
from util.inference import mask_to_image, predict_img

# Configuration
MODEL_PATH = 'checkpoints/CP_epoch5.pth'
INPUT_DIR = 'data/test'
OUTPUT_DIR = 'outputs/pred'

N_CHANNELS = 3
N_CLASSES = 1
IMG_SCALE = 0.5
MASK_THRESHOLD = 0.5
# End configuration


def iter_images(input_dir: str):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    for p in sorted(Path(input_dir).iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = UNet(n_channels=N_CHANNELS, n_classes=N_CLASSES)
    net.to(device=device)
    net.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for img_path in iter_images(INPUT_DIR):
        img = Image.open(img_path)
        mask = predict_img(
            net=net,
            full_img=img,
            device=device,
            scale_factor=IMG_SCALE,
            out_threshold=MASK_THRESHOLD,
        )
        out = mask_to_image(mask)
        out_path = Path(OUTPUT_DIR) / (img_path.stem + '.png')
        out.save(out_path)


if __name__ == '__main__':
    main()
