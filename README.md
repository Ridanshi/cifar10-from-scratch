# cifar10-from-scratch

A convolutional neural network built from scratch in PyTorch to classify images from the CIFAR-10 dataset. The network achieves **74.4% test accuracy** in 10 training epochs without any pretrained weights or external backbone.

---

## Overview

CIFAR-10 is a benchmark dataset containing 60,000 colour images (32×32 pixels) split across 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. This project demonstrates how to:

- Design and build a multi-layer CNN entirely from scratch.
- Train it with a proper train/validation loop, loss tracking, and best-model checkpointing.
- Evaluate classification accuracy on a held-out test set.
- Visualise training and validation loss curves across epochs.

---

## Features

- **Custom CNN architecture** — three convolutional blocks followed by two fully-connected layers, written entirely in `torch.nn`.
- **Best-model checkpointing** — automatically saves `best_model.pt` whenever validation loss improves.
- **Loss curve visualisation** — training and validation losses plotted side-by-side across all epochs using Matplotlib.
- **Clean train/eval loop** — gradient updates only during training; `torch.no_grad()` used correctly during validation.
- **Reproducible data pipeline** — `torchvision.datasets.CIFAR10` auto-downloads the dataset; normalisation applied consistently.
- **Two runnable formats** — interactive [Jupyter Notebook](CNN_for_CIFAR10.ipynb) and a standalone [Python script](CNN_for_CIFAR10.py).

---

## Architecture

```
Input (3 × 32 × 32)
        │
┌───────▼────────┐
│  Conv2d(3→32)  │  kernel=3, padding=1
│  ReLU          │
│  MaxPool2d(2)  │  → (32 × 16 × 16)
└───────┬────────┘
        │
┌───────▼────────┐
│  Conv2d(32→64) │  kernel=3, padding=1
│  ReLU          │
│  MaxPool2d(2)  │  → (64 × 8 × 8)
└───────┬────────┘
        │
┌───────▼─────────┐
│  Conv2d(64→128) │  kernel=3, padding=1
│  ReLU           │
│  MaxPool2d(2)   │  → (128 × 4 × 4)
└───────┬─────────┘
        │
    Flatten → 2048
        │
┌───────▼────────┐
│  Linear(2048→256) │
│  ReLU             │
└───────┬───────────┘
        │
┌───────▼────────┐
│  Linear(256→10) │  (logits for 10 classes)
└─────────────────┘
```

| Layer group        | Output shape     | Parameters |
|--------------------|-----------------|------------|
| Conv Block 1       | 32 × 16 × 16    | 896        |
| Conv Block 2       | 64 × 8 × 8      | 18,496     |
| Conv Block 3       | 128 × 4 × 4     | 73,856     |
| FC 1               | 256             | 524,544    |
| FC 2 (output)      | 10              | 2,570      |
| **Total**          |                 | **~620K**  |

- **Optimizer:** Adam (default learning rate `1e-3`)
- **Loss function:** CrossEntropyLoss
- **Batch size:** 64
- **Epochs:** 10

---

## Results

| Metric              | Value  |
|---------------------|--------|
| Test Accuracy       | 74.41% |
| Best Validation Loss| ~0.81  |
| Training Epochs     | 10     |

Loss curves show consistent convergence with training loss decreasing from ~1.75 to ~0.66 over 10 epochs, and validation loss tracking closely without significant divergence.

---

## Project Structure

```
cifar10-from-scratch/
├── CNN_for_CIFAR10.ipynb   # Interactive notebook: build → train → evaluate
├── CNN_for_CIFAR10.py      # Standalone Python script (same functionality)
├── requirements.txt         # Python dependencies
├── .gitignore               # Excludes datasets, checkpoints, caches
└── README.md                # This file
```

> **Note:** The `data/` directory and `best_model.pt` checkpoint are excluded from version control via `.gitignore`. The dataset (~170 MB) is downloaded automatically by `torchvision` on the first run.

---

## Installation

**Prerequisites:** Python 3.9+ and pip.

```bash
# 1. Clone the repository
git clone https://github.com/Ridanshi/cifar10-from-scratch.git
cd cifar10-from-scratch

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

GPU support (optional but recommended):
```bash
# Install the CUDA-enabled build of PyTorch for your CUDA version.
# Visit https://pytorch.org/get-started/locally/ and pick your configuration.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## Usage

### Option A — Jupyter Notebook

```bash
jupyter notebook CNN_for_CIFAR10.ipynb
```

Open the [notebook](CNN_for_CIFAR10.ipynb) and run all cells top-to-bottom. The CIFAR-10 dataset (~170 MB) will be downloaded automatically to `./data/` on the first run.

| Section | What it covers |
|---------|----------------|
| 1 — Data Loading | Transforms, `CIFAR10` dataset, `DataLoader` |
| 2 — Architecture | CNN class definition, layer summary table |
| 3 — Training | Train/val loop, checkpointing to `best_model.pt` |
| 4 — Loss Curves | Matplotlib plot of training vs validation loss |
| 5 — Evaluation | Per-image accuracy over 10,000 test images |

### Option B — Python Script

```bash
python CNN_for_CIFAR10.py
```

Runs the full pipeline end-to-end: data download → training → loss curve saved as `loss_curves.png` → final accuracy printed.

---

## Training Process

The training loop runs for 10 epochs. After every epoch:

1. **Forward pass** — images are fed through the network and logits are produced.
2. **Loss calculation** — CrossEntropyLoss compares logits against ground-truth labels.
3. **Backward pass** — gradients are computed and Adam updates all parameters.
4. **Validation** — the model is switched to `eval()` mode; loss is computed on the test set with `torch.no_grad()`.
5. **Checkpointing** — if the current validation loss is lower than all previous epochs, the model state is saved to `best_model.pt`.

Epoch-level output:
```
Epoch  1/10  train_loss=0.0873  val_loss=0.9821
Epoch  2/10  train_loss=0.0921  val_loss=0.9143
...
Epoch 10/10  train_loss=0.0666  val_loss=0.8098
Test Accuracy: 74.41%
```

---

## Future Improvements

- [ ] Add Batch Normalisation after each convolutional layer to stabilise training.
- [ ] Introduce Dropout in fully-connected layers to reduce overfitting.
- [ ] Apply data augmentation (random crops, horizontal flips) to improve generalisation.
- [ ] Extend training to 30–50 epochs with a learning-rate scheduler.
- [ ] Experiment with deeper architectures (ResNet-style skip connections).
- [ ] Add per-class accuracy breakdown and confusion matrix visualisation.
- [ ] Export the trained model to ONNX for deployment.

---

## License

This project is released under the [MIT License](https://opensource.org/licenses/MIT).

```
MIT License

Copyright (c) 2026 Ridanshi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
