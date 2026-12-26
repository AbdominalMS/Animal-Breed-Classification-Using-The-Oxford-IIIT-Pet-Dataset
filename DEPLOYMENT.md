# Running & Hosting PetLens

PetLens uses a single FastAPI backend ([api.py](api.py)) and a zero-build static frontend ([web/](web/)). The exact same code runs **locally**, on **Google Colab**, or permanently on **Hugging Face Spaces**.

---

## 1. Run Locally (instant demo on your laptop)

```powershell
.venv\Scripts\python.exe api.py
```

Open **http://localhost:8000** in your browser. FastAPI serves both the web app and the `/api/*` endpoints with full RTX 5060 GPU acceleration.

---

## 2. Host on Google Colab (quick live share link)

1. Commit & push your updated code to GitHub (keep `best_model.pt` out of Git).
2. Upload `best_model.pt` either to **GitHub Releases** (up to 2 GB/file) or your **Google Drive** (`MyDrive/best_model.pt`).
3. Open [colab_backend.ipynb](colab_backend.ipynb) in Google Colab and click **Runtime → Run all**.
4. Copy the printed `https://xxxx.trycloudflare.com` URL.
   - You can **open that link directly** (it serves the entire PetLens web app!), **or**
   - Paste it into the status pill in the top-right corner of PetLens hosted on GitHub Pages.

> Note: Free Colab sessions disconnect when idle and generate a new tunnel URL on restart.

---

## 3. Host Permanently on Hugging Face Spaces (best for grading!)

For a permanent HTTPS link that stays online for your professor without needing Colab running:

1. Create a new **Space** on https://huggingface.co/new-space
   - SDK: **Docker** (Blank)
   - Hardware: **CPU basic** (free, 2 vCPU, 16 GB RAM — single image inference takes <0.5s)
2. Upload these files to the Space repo:
   - `Dockerfile`
   - `requirements-api.txt`
   - `api.py`, `model.py`, `transform.py`, `dataset.py`, `split.py`, `evaluate.py`
   - `web/` folder
   - `best_model.pt` (enable Git LFS or upload via the web UI)
   - `training-progress.png` (optional, for the Benchmarks tab)
3. Wait ~3 minutes for the Docker build — your permanent link (`https://<user>-<space>.hf.space`) serves the full PetLens web app and API!

---

## 4. Optional: Host Frontend on GitHub Pages

1. Go to GitHub repo → **Settings → Pages** → Deploy from branch `main` / `/web` (or copy `web/` into `docs/`).
2. Open the Pages URL, click the top-right status pill, and paste your **Colab** or **Hugging Face Space** API URL.
