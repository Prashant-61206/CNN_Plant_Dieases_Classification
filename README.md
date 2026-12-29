<div align="center">

# 🌿 Plant Disease Classification

**Spot crop diseases from a single leaf photo**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Model-MobileNetV2-2E7D32)
![Accuracy](https://img.shields.io/badge/Val%20Accuracy-91.89%25-brightgreen)
![Classes](https://img.shields.io/badge/Classes-71-blue)

[Results](#-results) • [Setup](#%EF%B8%8F-setup) • [Usage](#-usage) • [Inference](#-inference)

</div>

---

A transfer learning model that classifies leaf images into **71 classes** (healthy and diseased) across **20 plants**, using MobileNetV2 in PyTorch.

```mermaid
flowchart LR
    A[📷 Leaf image] --> B[Resize and normalize] --> C[MobileNetV2<br/>frozen backbone] --> D[71-class head] --> E[🩺 Prediction]
```

## 📊 Results

| Metric | Value |
|---|---|
| Best validation accuracy | 91.89% |
| Final training accuracy | 90.31% |
| Final validation loss | 0.2564 |
| Epochs | 10 |

Accuracy is measured on a random 20% validation split. There is no separate test set.

## 🌱 Supported classes

<details>
<summary><b>Click to view all 71 classes</b></summary>
<br>

| Plant | Classes |
|---|---|
| Apple | Alternaria leaf spot, black rot, brown spot, gray spot, healthy, rust, scab |
| Bell pepper | Bacterial spot, healthy |
| Blueberry | Healthy |
| Cassava | Bacterial blight, brown streak disease, green mottle, healthy, mosaic disease |
| Cherry | Healthy, powdery mildew |
| Coffee | Healthy, red spider mite, rust |
| Corn | Common rust, gray leaf spot, healthy, northern leaf blight |
| Grape | Leaf blight, black measles, black rot, healthy |
| Orange | Citrus greening |
| Peach | Bacterial spot, healthy |
| Potato | Bacterial wilt, early blight, healthy, late blight, leafroll virus, mosaic virus, nematode, pests, phytophthora |
| Raspberry | Healthy |
| Rice | Bacterial blight, blast, brown spot, tungro |
| Rose | Healthy, rust, slug sawfly |
| Soybean | Healthy |
| Squash | Powdery mildew |
| Strawberry | Healthy, leaf scorch |
| Sugarcane | Healthy, mosaic, red rot, rust, yellow leaf |
| Tomato | Bacterial spot, early blight, healthy, late blight, leaf curl, leaf mold, mosaic virus, septoria leaf spot, spider mites, target spot |
| Watermelon | Anthracnose, downy mildew, healthy, mosaic virus |

Note: the sugarcane folders are spelled `Sugercane` in the dataset, so the model's labels use that spelling.

</details>

## 📁 Project structure

```
.
├── main.ipynb               # Data loading, training and validation
├── data/                    # Dataset (one folder per class)
│   ├── Apple___black_rot/
│   ├── Apple___healthy/
│   └── ...
└── crop_disease_model.pth   # Best weights (created by training)
```

## ⚙️ Setup

The notebook was run with Python 3.14 on a CUDA GPU. It also runs on CPU, but more slowly.

```bash
pip install torch torchvision jupyter
```

## 🚀 Usage

1. Place the dataset in `./data`, with one subfolder per class named `Plant___condition`.
2. Start Jupyter with `jupyter notebook main.ipynb`.
3. Run all cells. The best model is saved to `crop_disease_model.pth`.

## 🧠 Model and training

- **Backbone:** MobileNetV2 with ImageNet weights, parameters frozen
- **Head:** final linear layer replaced with a 71-class output
- **Input:** 224 × 224, ImageNet normalization
- **Loss:** cross-entropy
- **Optimizer:** Adam, learning rate 0.001, classifier only
- **Batch size:** 32
- **Split:** 80% train, 20% validation (unseeded)

## 🔍 Inference

```python
import torch
from PIL import Image
from torchvision import datasets, models, transforms

classes = datasets.ImageFolder("./data").classes

model = models.mobilenet_v2(weights=None)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(classes))
model.load_state_dict(torch.load("crop_disease_model.pth", map_location="cpu"))
model.eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

image = tf(Image.open("leaf.jpg").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    probs = model(image).softmax(dim=1)
conf, idx = probs.max(dim=1)
print(classes[idx.item()], f"{conf.item():.2%}")
```

## ⚠️ Known limitations

- Training augmentations (flip, rotation, color jitter) are defined but not applied. Both splits share one underlying dataset, so the validation transform overwrites the training transform.
- The split is not seeded, so results vary between runs.
- Only overall accuracy is reported; per-class performance has not been evaluated.
