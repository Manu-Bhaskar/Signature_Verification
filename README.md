# ✍️ Signature Verification

Offline signature verification using a **Siamese Neural Network** trained on the [CEDAR](http://www.cedar.buffalo.edu/NIJ/data/signatures.rar) dataset.

Given two signature images the model computes an embedding for each and measures the Euclidean distance between them. Pairs below a learned threshold are classified as *genuine*; pairs above it are classified as *forged*.

---

## Architecture

| Component | Detail |
|---|---|
| Backbone | 4-layer CNN (64 → 128 → 128 → 256 filters) |
| Embedding | 4 096-d sigmoid layer |
| Loss | Contrastive Loss (margin = 2.0) |
| Input | 105 × 105 greyscale, Otsu-binarised |
| Optimiser | Adam (lr = 5 × 10⁻⁴) |

The two branches share weights. At inference time only the distance between the two embeddings is used; no re-training on new identities is required.

---

## Project structure

```
signature_verification/
├── run.py               # Main entry point (train / evaluate / predict / app)
├── app.py               # Streamlit web interface
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── preprocess.py    # Image cleaning pipeline
    ├── dataset.py       # CEDAR pair-building Dataset
    ├── model.py         # SiameseNetwork + ContrastiveLoss
    ├── train.py         # Training loop
    ├── evaluate.py      # ROC-AUC, accuracy, threshold selection
    └── predict.py       # Single-pair inference
```

---

## Quick start

### 1 · Install dependencies

```bash
pip install -r requirements.txt
```

### 2 · Prepare the dataset

The CEDAR dataset should be extracted so that each subject has its own
folder containing `original_*.png` and `forgeries_*.png` files:

```
CEDAR/CEDAR/
  1/
    original_1_1.png
    original_1_2.png
    ...
    forgeries_1_1.png
    forgeries_1_2.png
    ...
  2/
    ...
```

### 3 · Train

```bash
python run.py train \
  --data   CEDAR/CEDAR \
  --save   model.pth \
  --epochs 10
```

Key options:

| Flag | Default | Description |
|---|---|---|
| `--data` | *(required)* | Path to CEDAR root folder |
| `--save` | `model.pth` | Where to save the trained model |
| `--epochs` | `10` | Number of training epochs |
| `--batch-size` | `16` | Mini-batch size |
| `--lr` | `5e-4` | Adam learning rate |
| `--margin` | `2.0` | Contrastive loss margin |
| `--split` | `0.8` | Fraction of data used for training |

After training the optimal decision threshold is computed automatically
from ROC analysis and saved inside `model.pth`.

### 4 · Evaluate

```bash
python run.py evaluate \
  --data  CEDAR/CEDAR \
  --model model.pth
```

Prints ROC-AUC and accuracy on the held-out test split.

### 5 · Predict (CLI)

```bash
python run.py predict \
  --ref   CEDAR/CEDAR/1/original_1_1.png \
  --test  CEDAR/CEDAR/1/forgeries_1_7.png \
  --model model.pth
```

Exit code `0` = genuine, `1` = forged — useful in shell scripts.

### 6 · Web application

```bash
python run.py app --model model.pth
```

Opens a Streamlit UI in your browser. Upload a reference signature and
a test signature; the app shows the distance, the verdict, and a visual
distance bar.

---

## How the threshold works

During training the model learns an embedding space where genuine pairs
cluster together and forgery pairs are pushed apart. The threshold is
the Euclidean distance boundary:

```
distance < threshold  →  Genuine ✅
distance ≥ threshold  →  Forged  ❌
```

The default threshold (`1.4537…`) is the value found optimal on CEDAR.
You can override it with `--threshold` if you fine-tune on your own data.

---

## Using a pre-trained model in Python

```python
import torch
from src import SiameseNetwork, predict_signature

device     = torch.device("cpu")
checkpoint = torch.load("model.pth", map_location=device)
model      = SiameseNetwork().to(device)
model.load_state_dict(checkpoint["state_dict"])

result = predict_signature(
    model,
    ref="path/to/genuine.png",
    test="path/to/unknown.png",
    device=device,
    threshold=checkpoint["threshold"],
)
print(result)
# {'distance': 0.8312, 'is_genuine': True, 'verdict': '✅ Genuine'}
```

---

## References

- Bromley et al. (1994) *Signature Verification using a Siamese Time Delay Neural Network*
- Dey et al. (2017) *SigNet: Convolutional Siamese Network for Writer-Independent Offline Signature Verification*
- Hadsell et al. (2006) *Dimensionality Reduction by Learning an Invariant Mapping* (Contrastive Loss)
- [CEDAR Signature Database](http://www.cedar.buffalo.edu/NIJ/data/signatures.rar)
