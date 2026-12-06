#!/usr/bin/env python3
"""Train a small MNIST CNN from random initialization. Requires only PyTorch."""
import argparse
import gzip
import os
import random
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FILES = {
    "train-images-idx3-ubyte.gz": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
        "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    ],
    "train-labels-idx1-ubyte.gz": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
        "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
    ],
    "t10k-images-idx3-ubyte.gz": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
        "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    ],
    "t10k-labels-idx1-ubyte.gz": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
        "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
    ],
}

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(128, 10),
        )
    def forward(self, x):
        return self.classifier(self.features(x))

def download(path: Path, urls):
    if path.exists() and path.stat().st_size:
        print(f"Found {path.name}")
        return
    errors=[]
    for url in urls:
        part=path.with_name(path.name + ".part")
        try:
            print(f"Downloading {path.name} from {url.split('/')[2]} ...")
            request=urllib.request.Request(url, headers={"User-Agent":"mnist-from-scratch/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response, open(part, "wb") as out:
                total=int(response.headers.get("Content-Length", "0") or 0)
                done=0; last=-1
                while True:
                    chunk=response.read(1024*128)
                    if not chunk: break
                    out.write(chunk); done += len(chunk)
                    pct=int(done*100/total) if total else None
                    if pct != last:
                        print(f"  {done:,} bytes" + (f" ({pct}%)" if pct is not None else ""), end="\r", flush=True)
                        last=pct
            print()
            if part.stat().st_size == 0: raise OSError("Downloaded empty file")
            part.replace(path)
            return
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            try: part.unlink(missing_ok=True)
            except OSError: pass
            print(f"  Mirror failed: {exc}")
    raise RuntimeError("Could not download " + path.name + ". Check internet and retry.\n" + "\n".join(errors))

def load_images(path):
    with gzip.open(path, "rb") as f:
        header=f.read(16)
        if not isinstance(header, bytes) or len(header)!=16: raise ValueError(f"Invalid image IDX header: {path}")
        magic,count,rows,cols=struct.unpack(">IIII", header)
        if magic!=2051 or rows!=28 or cols!=28: raise ValueError(f"Unexpected image IDX format: {path}")
        raw=f.read()
        if not isinstance(raw, bytes) or len(raw)!=count*rows*cols: raise ValueError(f"Image data length mismatch: {path}")
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(count,1,rows,cols).float().div_(255)

def load_labels(path):
    with gzip.open(path, "rb") as f:
        header=f.read(8)
        if not isinstance(header, bytes) or len(header)!=8: raise ValueError(f"Invalid label IDX header: {path}")
        magic,count=struct.unpack(">II",header)
        if magic!=2049: raise ValueError(f"Unexpected label IDX format: {path}")
        raw=f.read()
        if not isinstance(raw, bytes) or len(raw)!=count: raise ValueError(f"Label data length mismatch: {path}")
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()

def evaluate(model, loader, criterion, device):
    model.eval(); loss_sum=0.; correct=0; total=0
    with torch.inference_mode():
        for images,labels in loader:
            images,labels=images.to(device),labels.to(device)
            logits=model(images); loss=criterion(logits,labels)
            loss_sum += loss.item()*labels.size(0)
            correct += (logits.argmax(1)==labels).sum().item(); total += labels.size(0)
    return loss_sum/total, correct/total

def main():
    p=argparse.ArgumentParser(description="Train a small MNIST digit classifier from scratch")
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--data-dir",default="data",help="Directory for the four official MNIST gzip files")
    p.add_argument("--output",default="mnist_digit_model.pth",help="Checkpoint output path")
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if args.epochs<1 or args.batch_size<1: p.error("--epochs and --batch-size must be positive")
    random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))
    device=torch.device("cpu")
    data_dir=Path(args.data_dir); data_dir.mkdir(parents=True,exist_ok=True)
    for name,urls in FILES.items(): download(data_dir/name,urls)
    print("Reading MNIST IDX data...")
    train_x=load_images(data_dir/"train-images-idx3-ubyte.gz")
    train_y=load_labels(data_dir/"train-labels-idx1-ubyte.gz")
    test_x=load_images(data_dir/"t10k-images-idx3-ubyte.gz")
    test_y=load_labels(data_dir/"t10k-labels-idx1-ubyte.gz")
    if len(train_x)!=len(train_y) or len(test_x)!=len(test_y): raise ValueError("Image/label counts do not match")
    train_loader=DataLoader(TensorDataset(train_x,train_y),batch_size=args.batch_size,shuffle=True,num_workers=0)
    test_loader=DataLoader(TensorDataset(test_x,test_y),batch_size=args.batch_size,shuffle=False,num_workers=0)
    model=DigitCNN().to(device)  # All parameters start with PyTorch's random initialization; no pretrained weights.
    criterion=nn.CrossEntropyLoss(); optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
    print(f"Training from random initialization on CPU: {len(train_x):,} train / {len(test_x):,} test images; {args.epochs} epoch(s).")
    for epoch in range(1,args.epochs+1):
        model.train(); total_loss=0.; seen=0; started=time.time()
        for step,(images,labels) in enumerate(train_loader,1):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(images),labels); loss.backward(); optimizer.step()
            total_loss += loss.item()*labels.size(0); seen += labels.size(0)
            if step==1 or step%100==0 or step==len(train_loader):
                print(f"Epoch {epoch}/{args.epochs} | batch {step}/{len(train_loader)} | train loss {total_loss/seen:.4f}",flush=True)
        test_loss,accuracy=evaluate(model,test_loader,criterion,device)
        print(f"Epoch {epoch}/{args.epochs} complete | train loss {total_loss/seen:.4f} | test loss {test_loss:.4f} | test accuracy {accuracy*100:.2f}% | {time.time()-started:.1f}s")
    test_loss,accuracy=evaluate(model,test_loader,criterion,device)
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    # Plain state_dict is compatible with torch.load(..., weights_only=True) on supported PyTorch versions.
    torch.save(model.state_dict(),output)
    print(f"Final test accuracy: {accuracy*100:.2f}% ({accuracy*len(test_y):.0f}/{len(test_y)})")
    print(f"Saved state_dict: {output.resolve()}")
if __name__=="__main__":
    try: main()
    except KeyboardInterrupt: print("\nTraining interrupted.",file=sys.stderr); sys.exit(130)
