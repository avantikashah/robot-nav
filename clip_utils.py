# clip_utils.py

import torch
import clip
import torchvision.transforms as T
from PIL import Image
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def get_clip_similarity(image_crops, text_prompt):
    images = [preprocess(Image.fromarray(img)).unsqueeze(0) for img in image_crops]
    images = torch.cat(images).to(device)

    text = clip.tokenize([text_prompt]).to(device)

    with torch.no_grad():
        image_features = model.encode_image(images)
        text_features = model.encode_text(text)

        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        similarity = (image_features @ text_features.T).squeeze()
        return similarity.cpu().numpy()
