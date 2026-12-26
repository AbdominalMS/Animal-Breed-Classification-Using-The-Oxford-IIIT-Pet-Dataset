# PetLens — Animal Breed Classification (Oxford-IIIT Pet)

Fine-tuned **ConvNeXt-Small** classifier across all **37 pet breeds** (12 cats, 25 dogs) in the Oxford-IIIT Pet dataset, paired with **PetLens** — an interactive web app featuring **Grad-CAM attention heatmaps** and a **7-stage Linear Algebra Lab** tracing real pixel-to-logit tensor math for every uploaded image.

## Results (same seed-42 split: 2,944 train · 736 val · 3,669 test)

| Model | Parameters | Val Top-1 | Test Top-1 | Test Top-5 | Test Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| `PetCNN` baseline (from scratch) | 7,077 | 11.41% | 8.72% | — | 3.4271 |
| **ConvNeXt-Small** (`best_model.pt`) | 49.48M | **97.15%** | **94.82%** | **99.40%** | **0.2387** |
| **ConvNeXt-Small + Flip TTA** | 49.48M | — | **94.88%** | **99.43%** | 0.2388 |

---

## Try It Yourself (Teammate Quick Start)

You **do not need a GPU** and **do not need the dataset (`data/`)** just to upload photos and test the trained model — `best_model.pt` bundles the model weights, preprocessing config, and all 37 breed names.

### 1. Clone / pull the repo
```bash
git clone https://github.com/AbdominalMS/Animal-Breed-Classification-Using-The-Oxford-IIIT-Pet-Dataset.git
cd Animal-Breed-Classification-Using-The-Oxford-IIIT-Pet-Dataset
```
*(If you already cloned it, just run `git pull`.)*

### 2. Download the trained model (`best_model.pt`, ~189 MB)
Download **`best_model.pt`** from the **[v1.0 Release](https://github.com/AbdominalMS/Animal-Breed-Classification-Using-The-Oxford-IIIT-Pet-Dataset/releases)** and place it in the **project root folder** (next to `api.py`).

### 3. Install dependencies
```bash
pip install torch torchvision -r requirements-api.txt
```
*(CPU PyTorch works fine for testing — single image inference takes under a second.)*

### 4. Launch the PetLens web app
```bash
python api.py
```
Open **http://localhost:8000** in your browser.

What you can do in the app:
- **Classify:** Drag & drop any pet image, press `Ctrl+V` to paste, or click one of the 6 bundled sample photos. Toggle **Flip TTA**, view the Cat vs. Dog split, and **click any Top-5 breed bar** to recompute Grad-CAM specifically for that breed.
- **Linear Algebra Lab:** Step through the real live math behind your uploaded image (`01` raw RGB matrix → `02` bilinear crop & scaling → `03` R/G/B channel split → `04` `(X − μ)/σ` z-score normalization → `05` ConvNeXt 4×4 patchify dot products → `06` `W z + b → Softmax` → `07` Grad-CAM linear combination `Σ αₖ Aᵏ`).
- **Benchmarks:** Compare the original `PetCNN` baseline against `ConvNeXt-Small`, inspect the training curve, top confusions, and all 37 supported breeds.

---

## Command-Line Usage

```bash
# Identify one or more custom images
python predict.py path/to/pet.jpg

# Test on 10 Oxford-IIIT Pet test samples (requires data/)
python predict.py --samples 10

# Evaluate best_model.pt on validation & test sets with TTA + error breakdown
python evaluate.py --split both --tta --errors

# Re-train from scratch (defaults to convnext_small, 2 frozen + 10 unfrozen epochs)
python train.py --arch convnext_small --epochs 12 --freeze-epochs 2
```

---

## Hosting Online (Colab / Hugging Face Spaces / GitHub Pages)

See [DEPLOYMENT.md](DEPLOYMENT.md) for instructions on:
- Running [colab_backend.ipynb](colab_backend.ipynb) on Google Colab with a free Cloudflare tunnel URL
- Deploying permanently with [Dockerfile](Dockerfile) on Hugging Face Spaces
- Pointing a GitHub Pages frontend at your live backend URL

---

## Project Structure

- `api.py` — FastAPI backend serving predictions, Grad-CAM, Linear Algebra tensor traces, and `web/`
- `web/` — Zero-build HTML/CSS/JS frontend (`index.html`, `styles.css`, `app.js`, `samples/`)
- `model.py` — Pretrained model builders (`convnext_small`, `convnext_tiny`, `efficientnet_v2_s`, `resnet50`) + original `PetCNN` baseline
- `train.py` — Two-stage transfer-learning training loop (head warmup → cosine fine-tuning, AMP, best checkpointing)
- `evaluate.py` — Evaluation with top-1/top-5 accuracy, flip TTA, and per-breed error analysis
- `predict.py` — CLI inference on custom image paths or dataset samples
- `transform.py`, `dataset.py`, `split.py` — Data preprocessing and reproducible seed-42 split
- `training_plot.py` — Live and saved train/validation curve plotting
- `colab_backend.ipynb` — One-click Google Colab server notebook
- `Dockerfile`, `requirements-api.txt`, `DEPLOYMENT.md` — Cloud hosting setup
