#!/usr/bin/env python3
"""Predict one digit image using a trained local MNIST checkpoint. Requires Pillow."""
import argparse
import sys
from pathlib import Path
import torch
from torch import nn

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(32*7*7,128),nn.ReLU(),nn.Dropout(0.2),nn.Linear(128,10))
    def forward(self,x): return self.classifier(self.features(x))

def preprocess(path):
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Pillow is required for prediction. Install it with: python -m pip install Pillow") from exc
    with Image.open(path) as source:
        image=ImageOps.grayscale(source).copy()
    image.thumbnail((1200,1200))
    # MNIST has a dark background and light ink. Infer polarity by comparing the border and overall brightness.
    pixels=image.load(); w,h=image.size
    if pixels is None:
        raise RuntimeError("Failed to load image pixel access.")
    border=[]
    for x in range(w): border.extend((pixels[x,0],pixels[x,h-1]))
    for y in range(1,h-1): border.extend((pixels[0,y],pixels[w-1,y]))
    border_mean=sum(border)/max(1,len(border))
    raw_bytes=image.tobytes()
    overall=sum(raw_bytes)/len(raw_bytes)
    if border_mean > overall: image=ImageOps.invert(image)
    # Suppress low-level photo/background noise before finding the ink bounds.
    lut=[0 if i < 35 else i for i in range(256)]
    image=image.point(lut)
    bbox=image.getbbox()
    if not bbox: raise ValueError("No visible foreground digit found in the image.")
    crop=image.crop(bbox)
    crop.thumbnail((20,20),Image.Resampling.LANCZOS)
    canvas=Image.new("L",(28,28),0)
    canvas.paste(crop,((28-crop.width)//2,(28-crop.height)//2))
    tensor=torch.frombuffer(bytearray(canvas.tobytes()),dtype=torch.uint8).reshape(1,1,28,28).float().div_(255)
    return tensor

def main():
    parser=argparse.ArgumentParser(description="Predict a handwritten digit from an image")
    parser.add_argument("--image",required=True,help="Image file, for example PNG or JPEG")
    parser.add_argument("--model",default="mnist_digit_model.pth",help="Checkpoint produced by train_mnist.py")
    args=parser.parse_args()
    image_path=Path(args.image); model_path=Path(args.model)
    if not image_path.is_file(): raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.is_file(): raise FileNotFoundError(f"Model checkpoint not found: {model_path}. Run train_mnist.py first.")
    image=preprocess(image_path)
    model=DigitCNN()
    try:
        try: state=torch.load(model_path,map_location="cpu",weights_only=True)
        except TypeError: state=torch.load(model_path,map_location="cpu")
        model.load_state_dict(state)
    except Exception as exc:
        raise RuntimeError(f"Could not load a compatible model checkpoint from {model_path}: {exc}") from exc
    model.eval()
    with torch.inference_mode():
        probabilities=torch.softmax(model(image),dim=1)[0]
        confidence,digit=probabilities.max(0)
    print(f"Predicted digit: {digit.item()}")
    print(f"Confidence: {confidence.item()*100:.2f}%")
    print("Photo/camera images may need cropping, lighting, or threshold adjustments for best results.")
if __name__=="__main__":
    try: main()
    except (OSError,ValueError,RuntimeError) as exc: print(f"Error: {exc}",file=sys.stderr); sys.exit(1)
