# MNIST From Scratch (Windows, Python 3.11)

A small PyTorch project that trains a handwritten digit classifier from random initialization, then predicts a digit from an image. It uses the official raw MNIST gzip IDX files and Python's standard library to download and parse them. Training does not use torchvision, NumPy, dataset packages, pretrained models, or pretrained weights. Pillow is needed only by the prediction script.

## Requirements

- Windows 10/11 and Python 3.11
- Internet access on the first run to download four official MNIST raw data files
- A few hundred MB of free working disk space is a reasonable allowance for dataset files, Python packages, and checkpoint
- PyTorch; the prediction script also uses Pillow

## Setup in Windows PowerShell

Open PowerShell in this project folder and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install Pillow
```

If PowerShell blocks activation, for this terminal session run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. PyTorch's official CPU wheel index is used above; no CUDA setup is needed.

## Train

```powershell
python train_mnist.py
```

Defaults: CPU, 3 epochs, batch size 64, seed 42. The script creates `data\`, fetches the four official gzip IDX files if absent, prints download and batch progress, evaluates the test set after every epoch and at the end, and saves `mnist_digit_model.pth` in the current directory. Files are downloaded to temporary `.part` files and renamed when complete. If a download mirror fails, another mirror is attempted.

Options:

```powershell
python train_mnist.py --epochs 5 --batch-size 64 --seed 123
python train_mnist.py --data-dir .\data --output .\models\digits.pth
```

The model starts with newly randomized parameters each training run; it does not load pretrained weights. It is a compact CNN with 1→16 and 16→32 convolutions, pooling, and fully connected layers, trained with cross-entropy and Adam. Training is CPU-only by design. On an 8 GB RAM laptop, leave other memory-heavy applications closed if needed; the dataset is loaded as compact tensors and batches are processed incrementally. Training time depends on CPU speed and system load, and accuracy depends on settings and environment. No fixed duration or accuracy is guaranteed.

## Predict an image

Train first, then run:

```powershell
python predict_digit.py --image .\my_digit.png --model .\mnist_digit_model.pth
```

The script converts the image to grayscale, estimates whether the background is light or dark and inverts when needed, crops foreground, scales it to fit within 20×20 pixels, centers it on a 28×28 canvas, then prints the predicted digit and model confidence. Plain, high-contrast images with one large centered digit work best. Camera photos can include shadows, texture, perspective, or background objects; preprocessing may need adjustment for a particular photo. Confidence is a model score, not a guarantee of correctness.

## Project files and outputs

- `train_mnist.py` — downloader, IDX parser, training and evaluation
- `predict_digit.py` — image preprocessing and inference
- `requirements.txt` — PyTorch and optional-for-training Pillow dependencies
- `data/` — downloaded official raw MNIST gzip files
- `mnist_digit_model.pth` — trained model state dictionary

The checkpoint contains only the model `state_dict`, so it is a basic local weights file and loads with `weights_only=True` on PyTorch versions that support that option.

## Troubleshooting

- **Download error:** Check internet access, firewall/proxy settings, and retry. The script tries two mirrors for each file. Incomplete `.part` files are removed before a retry.
- **Activation is blocked:** Use the PowerShell process-scope execution-policy command above, or invoke `.\.venv\Scripts\python.exe` directly.
- **Pillow missing:** Run `python -m pip install Pillow` in the active environment.
- **Checkpoint missing:** Run training first, or pass the correct path with `--model`.
- **Poor image predictions:** Use a single dark or light digit on a plain background, keep the entire digit visible, and try cropping out surrounding objects. Camera/photo preprocessing can need tuning.
- **Memory pressure:** Use a smaller batch, for example `python train_mnist.py --batch-size 32`; training remains CPU-based.
