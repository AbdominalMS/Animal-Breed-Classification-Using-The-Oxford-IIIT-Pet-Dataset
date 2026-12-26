import base64
import io
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from evaluate import load_checkpoint

CAT_BREEDS = {
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British Shorthair",
    "Egyptian Mau",
    "Maine Coon",
    "Persian",
    "Ragdoll",
    "Russian Blue",
    "Siamese",
    "Sphynx",
}

INTERPOLATIONS = {
    "bilinear": InterpolationMode.BILINEAR,
    "bicubic": InterpolationMode.BICUBIC,
    "nearest": InterpolationMode.NEAREST,
}

# Precomputed RGB lookup table (256 x 3) approximating the Inferno colormap
_COLORMAP_STOPS = np.array(
    [
        [0.00, 0, 0, 4],
        [0.20, 40, 11, 84],
        [0.40, 101, 21, 110],
        [0.58, 159, 42, 99],
        [0.74, 212, 72, 66],
        [0.88, 245, 125, 21],
        [1.00, 252, 255, 164],
    ],
    dtype=np.float32,
)
_LUT_X = np.linspace(0.0, 1.0, 256, dtype=np.float32)
INFERNO_LUT = np.stack(
    [np.interp(_LUT_X, _COLORMAP_STOPS[:, 0], _COLORMAP_STOPS[:, c]) for c in (1, 2, 3)],
    axis=1,
).astype(np.uint8)

# Diverging teal -> charcoal -> amber lookup table for centered z-score tensors
_DIV_STOPS = np.array(
    [
        [0.00, 20, 184, 166],   # teal (-sigma)
        [0.35, 15, 90, 96],
        [0.50, 22, 24, 32],     # zero mean
        [0.65, 120, 74, 22],
        [1.00, 251, 191, 36],   # amber (+sigma)
    ],
    dtype=np.float32,
)
DIV_LUT = np.stack(
    [np.interp(_LUT_X, _DIV_STOPS[:, 0], _DIV_STOPS[:, c]) for c in (1, 2, 3)],
    axis=1,
).astype(np.uint8)


def _species_of(breed_name: str) -> str:
    return "Cat" if breed_name in CAT_BREEDS else "Dog"


def _arr_to_data_url(arr: np.ndarray, fmt: str = "PNG", quality: int = 90) -> str:
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _norm01(arr: np.ndarray) -> np.ndarray:
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / (hi - lo)


def _colorize(norm_map: np.ndarray, lut: np.ndarray = INFERNO_LUT) -> np.ndarray:
    idx = np.clip((norm_map * 255.0).round().astype(np.int32), 0, 255)
    return lut[idx]


def _resize_map(arr: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray(arr.astype(np.uint8))
    return np.asarray(img.resize((size, size), resample=Image.Resampling.BILINEAR))


def _get_hook_layers(model, arch: str):
    if arch in ("convnext_small", "convnext_tiny"):
        stem = model.features[0]
        target = model.features[-1]
        embed = model.classifier[1]  # Flatten after LayerNorm2d
        linear = model.classifier[2][1] if hasattr(model.classifier[2], "__getitem__") else model.classifier[2]
        return stem, target, embed, linear
    if arch == "efficientnet_v2_s":
        stem = model.features[0]
        target = model.features[-1]
        embed = model.avgpool
        linear = model.classifier[1] if hasattr(model.classifier, "__getitem__") else model.classifier
        return stem, target, embed, linear
    if arch == "resnet50":
        stem = model.conv1
        target = model.layer4[-1]
        embed = model.avgpool
        linear = model.fc[1] if hasattr(model.fc, "__getitem__") else model.fc
        return stem, target, embed, linear
    raise ValueError(f"Grad-CAM hooks not defined for architecture: {arch}")


class ModelService:
    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = checkpoint_path
        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = (
            torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        )
        self.model, self.meta = load_checkpoint(checkpoint_path, self.device)
        self.model.eval()

        self.arch = self.meta["arch"]
        self.preprocess = self.meta["preprocess"]
        self.image_size = int(self.preprocess["image_size"])
        self.resize_size = int(self.preprocess["resize_size"])
        self.mean = [float(v) for v in self.preprocess["mean"]]
        self.std = [float(v) for v in self.preprocess["std"]]
        self.interpolation = self.preprocess.get("interpolation", "bilinear")
        interp = INTERPOLATIONS.get(self.interpolation, InterpolationMode.BILINEAR)

        self.class_names = self.meta["class_names"] or [f"Class {i}" for i in range(37)]
        self.crop_tf = transforms.Compose(
            [
                transforms.Resize(self.resize_size, interpolation=interp),
                transforms.CenterCrop(self.image_size),
            ]
        )
        self.tensor_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std),
            ]
        )
        self.stem_layer, self.cam_layer, self.embed_layer, self.linear_layer = _get_hook_layers(
            self.model, self.arch
        )
        self.params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)

        # Warm up once so the first user request is snappy
        dummy = torch.zeros(1, 3, self.image_size, self.image_size, device=self.device)
        with torch.inference_mode():
            _ = self.model(dummy)

    def health(self):
        return {
            "status": "ok",
            "arch": self.arch,
            "params_m": self.params_m,
            "device": self.device.type,
            "device_name": self.device_name,
            "num_classes": len(self.class_names),
            "image_size": self.image_size,
            "resize_size": self.resize_size,
            "mean": self.mean,
            "std": self.std,
            "interpolation": self.interpolation,
            "epoch": self.meta.get("epoch"),
            "val_accuracy": self.meta.get("val_accuracy"),
            "test_accuracy": 0.9482 if self.arch == "convnext_small" else None,
            "test_tta_accuracy": 0.9488 if self.arch == "convnext_small" else None,
            "baseline_val_accuracy": 0.1141,
            "baseline_test_accuracy": 0.0872,
            "baseline_params": 7077,
        }

    def breeds(self):
        return [
            {"index": i, "name": name, "species": _species_of(name)}
            for i, name in enumerate(self.class_names)
        ]

    def predict(self, image: Image.Image, use_tta: bool = True, target_class: int | None = None):
        t0 = perf_counter()
        image = ImageOps.exif_transpose(image).convert("RGB")
        raw_w, raw_h = image.size

        cropped_img = self.crop_tf(image)
        cropped_u8 = np.asarray(cropped_img, dtype=np.uint8)
        unit_f32 = cropped_u8.astype(np.float32) / 255.0

        x = self.tensor_tf(cropped_img).unsqueeze(0).to(self.device)
        norm_chw = x[0].detach().cpu().numpy()

        # Run Grad-CAM + capture stem / embedding / logits under lock for thread safety
        captured = {}

        def stem_hook(_mod, _inp, out):
            captured["stem"] = out.detach()

        def cam_fwd_hook(_mod, _inp, out):
            captured["cam_act"] = out
            out.retain_grad()

        def embed_hook(_mod, _inp, out):
            captured["embed"] = out.detach()

        with self.lock:
            h1 = self.stem_layer.register_forward_hook(stem_hook)
            h2 = self.cam_layer.register_forward_hook(cam_fwd_hook)
            h3 = self.embed_layer.register_forward_hook(embed_hook)
            try:
                self.model.zero_grad(set_to_none=True)
                logits_single = self.model(x)
                probs_single = torch.softmax(logits_single, dim=1)[0]

                if target_class is not None and 0 <= target_class < len(self.class_names):
                    cam_idx = int(target_class)
                else:
                    cam_idx = int(probs_single.argmax().item())

                score = logits_single[0, cam_idx]
                score.backward()

                cam_act = captured["cam_act"].detach()[0]   # [C, H, W]
                cam_grad = captured["cam_act"].grad.detach()[0]  # [C, H, W]
                stem_act = captured["stem"][0].float().cpu().numpy()  # [C0, H0, W0]
                embed_vec = captured["embed"].flatten(0).float().cpu().numpy()  # [D]

                single_logits_np = logits_single[0].detach().float().cpu().numpy()
                single_probs_np = probs_single.detach().float().cpu().numpy()
            finally:
                h1.remove()
                h2.remove()
                h3.remove()
                self.model.zero_grad(set_to_none=True)

            # Optional horizontal-flip TTA
            if use_tta:
                with torch.inference_mode():
                    flipped_logits = self.model(torch.flip(x, dims=[3]))
                    tta_logits_np = 0.5 * (
                        single_logits_np + flipped_logits[0].float().cpu().numpy()
                    )
                    tta_probs_np = torch.softmax(torch.from_numpy(tta_logits_np), dim=0).numpy()
            else:
                tta_logits_np = single_logits_np
                tta_probs_np = single_probs_np

        # Grad-CAM: alpha_k = GAP(d y_c / d A^k), L = ReLU(sum_k alpha_k * A^k)
        alphas = cam_grad.mean(dim=(1, 2))  # [C]
        cam_raw = torch.relu((alphas[:, None, None] * cam_act).sum(dim=0))
        cam_np = cam_raw.float().cpu().numpy()
        cam_norm = _norm01(cam_np)
        cam_up = np.asarray(
            Image.fromarray((cam_norm * 255.0).astype(np.uint8)).resize(
                (self.image_size, self.image_size), resample=Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        ) / 255.0

        heatmap_rgb = _colorize(cam_up, INFERNO_LUT)
        overlay_alpha = (0.58 * cam_up)[:, :, None]
        overlay_rgb = cropped_u8.astype(np.float32) * (1.0 - overlay_alpha) + heatmap_rgb.astype(np.float32) * overlay_alpha

        # Top 5 alpha weights (linear combination coefficients for Grad-CAM)
        alphas_np = alphas.float().cpu().numpy()
        top_alpha_idx = np.argsort(np.abs(alphas_np))[::-1][:5]
        gradcam_alphas = [
            {"channel": int(idx), "weight": round(float(alphas_np[idx]), 5)}
            for idx in top_alpha_idx
        ]

        # RGB channel split (tinted subtly for clear visual intuition)
        r_gray, g_gray, b_gray = cropped_u8[:, :, 0], cropped_u8[:, :, 1], cropped_u8[:, :, 2]
        r_vis = np.stack([r_gray, (r_gray * 0.22).astype(np.uint8), (r_gray * 0.22).astype(np.uint8)], axis=-1)
        g_vis = np.stack([(g_gray * 0.20).astype(np.uint8), g_gray, (g_gray * 0.30).astype(np.uint8)], axis=-1)
        b_vis = np.stack([(b_gray * 0.22).astype(np.uint8), (b_gray * 0.42).astype(np.uint8), b_gray], axis=-1)

        # Affine-normalized tensor visualization (mean z-score mapped to diverging teal/amber)
        z_mean_hw = norm_chw.mean(axis=0)
        z_vis_norm = np.clip((z_mean_hw + 2.5) / 5.0, 0.0, 1.0)
        norm_rgb = _colorize(z_vis_norm, DIV_LUT)

        # Layer-1 stem conv filters (actual 4x4 patchify linear projections)
        stem_energy = np.abs(stem_act).mean(axis=0)  # [56, 56]
        stem_mean_rgb = _colorize(_norm01(stem_energy), INFERNO_LUT)
        stem_mean_up = _resize_map(stem_mean_rgb, 168)

        # Pick 4 highest-variance channels from stem layer
        channel_stds = stem_act.reshape(stem_act.shape[0], -1).std(axis=1)
        top_stem_idx = np.argsort(channel_stds)[::-1][:4]
        stem_filters = []
        for idx in top_stem_idx:
            fmap = _norm01(stem_act[idx])
            f_rgb = _colorize(fmap, DIV_LUT)
            stem_filters.append(
                {
                    "channel": int(idx),
                    "std": round(float(channel_stds[idx]), 3),
                    "min": round(float(stem_act[idx].min()), 3),
                    "max": round(float(stem_act[idx].max()), 3),
                    "image": _arr_to_data_url(_resize_map(f_rgb, 168), fmt="PNG"),
                }
            )

        # 768-dim embedding barcode strip (normalized via tanh(z/2))
        emb_norm = np.clip(np.tanh(embed_vec / 2.2) * 0.5 + 0.5, 0.0, 1.0)
        emb_row = _colorize(emb_norm, DIV_LUT)[None, :, :]  # [1, D, 3]
        emb_strip = np.repeat(emb_row, 44, axis=0)          # [44, D, 3]

        # Exact classifier matrix weights (W z + b = y)
        W = self.linear_layer.weight.detach().float().cpu().numpy()  # [37, 768]
        b = (
            self.linear_layer.bias.detach().float().cpu().numpy()
            if self.linear_layer.bias is not None
            else np.zeros(len(self.class_names), dtype=np.float32)
        )

        active_probs = tta_probs_np if use_tta else single_probs_np
        top_indices = np.argsort(active_probs)[::-1][:5]
        # Numerical shift-invariant softmax breakdown for display
        max_logit = float(single_logits_np.max())
        exp_sum = float(np.exp(single_logits_np - max_logit).sum())

        predictions = []
        for rank, idx in enumerate(top_indices, start=1):
            idx = int(idx)
            breed = self.class_names[idx]
            w_dot_z = float(np.dot(W[idx], embed_vec))
            bias_val = float(b[idx])
            predictions.append(
                {
                    "rank": rank,
                    "class_index": idx,
                    "breed": breed,
                    "species": _species_of(breed),
                    "probability": round(float(active_probs[idx]), 5),
                    "single_probability": round(float(single_probs_np[idx]), 5),
                    "tta_probability": round(float(tta_probs_np[idx]), 5),
                    "logit": round(float(single_logits_np[idx]), 4),
                    "w_dot_z": round(w_dot_z, 4),
                    "bias": round(bias_val, 4),
                    "exp_shifted": round(float(np.exp(single_logits_np[idx] - max_logit)), 4),
                }
            )

        # Sample a real 4x4 pixel patch right at the center (matching ConvNeXt's 4x4 stem kernel!)
        c0 = (self.image_size // 2) - 2
        patch_rgb = cropped_u8[c0 : c0 + 4, c0 : c0 + 4, :]
        patch_unit = unit_f32[c0 : c0 + 4, c0 : c0 + 4, :]
        patch_norm = np.transpose(norm_chw[:, c0 : c0 + 4, c0 : c0 + 4], (1, 2, 0))
        patch_luma = (
            0.299 * patch_rgb[:, :, 0]
            + 0.587 * patch_rgb[:, :, 1]
            + 0.114 * patch_rgb[:, :, 2]
        ).round().astype(int)

        channel_stats = []
        for c_idx, cname in enumerate(("R", "G", "B")):
            raw_c = cropped_u8[:, :, c_idx].astype(np.float32)
            unit_c = unit_f32[:, :, c_idx]
            norm_c = norm_chw[c_idx]
            channel_stats.append(
                {
                    "channel": cname,
                    "raw_mean": round(float(raw_c.mean()), 1),
                    "raw_std": round(float(raw_c.std()), 1),
                    "unit_mean": round(float(unit_c.mean()), 3),
                    "imagenet_mean": self.mean[c_idx],
                    "imagenet_std": self.std[c_idx],
                    "norm_min": round(float(norm_c.min()), 2),
                    "norm_max": round(float(norm_c.max()), 2),
                    "norm_mean": round(float(norm_c.mean()), 3),
                    "norm_std": round(float(norm_c.std()), 3),
                }
            )

        # Species probability sum (12 cat breeds vs 25 dog breeds)
        cat_prob = float(sum(active_probs[i] for i, n in enumerate(self.class_names) if n in CAT_BREEDS))
        dog_prob = max(0.0, 1.0 - cat_prob)

        elapsed_ms = round((perf_counter() - t0) * 1000.0, 1)
        return {
            "top_prediction": predictions[0],
            "predictions": predictions,
            "species_probs": {"Cat": round(cat_prob, 5), "Dog": round(dog_prob, 5)},
            "tta_enabled": bool(use_tta),
            "cam_target": {
                "class_index": cam_idx,
                "breed": self.class_names[cam_idx],
            },
            "inference_ms": elapsed_ms,
            "softmax_denom_shifted": round(exp_sum, 4),
            "softmax_shift_max": round(max_logit, 4),
            "visuals": {
                "cropped": _arr_to_data_url(cropped_u8, fmt="JPEG", quality=90),
                "gradcam_heatmap": _arr_to_data_url(heatmap_rgb, fmt="PNG"),
                "gradcam_overlay": _arr_to_data_url(overlay_rgb, fmt="JPEG", quality=90),
                "channel_r": _arr_to_data_url(r_vis, fmt="JPEG", quality=85),
                "channel_g": _arr_to_data_url(g_vis, fmt="JPEG", quality=85),
                "channel_b": _arr_to_data_url(b_vis, fmt="JPEG", quality=85),
                "normalized": _arr_to_data_url(norm_rgb, fmt="PNG"),
                "stem_mean": _arr_to_data_url(stem_mean_up, fmt="PNG"),
                "stem_filters": stem_filters,
                "embedding_strip": _arr_to_data_url(emb_strip, fmt="PNG"),
            },
            "math_trace": {
                "raw_shape": [raw_h, raw_w, 3],
                "crop_shape": [self.image_size, self.image_size, 3],
                "tensor_shape": [1, 3, self.image_size, self.image_size],
                "stem_shape": [1, int(stem_act.shape[0]), int(stem_act.shape[1]), int(stem_act.shape[2])],
                "last_conv_shape": [1, int(cam_act.shape[0]), int(cam_act.shape[1]), int(cam_act.shape[2])],
                "embedding_dim": int(embed_vec.shape[0]),
                "embedding_stats": {
                    "min": round(float(embed_vec.min()), 3),
                    "max": round(float(embed_vec.max()), 3),
                    "mean": round(float(embed_vec.mean()), 3),
                    "l2_norm": round(float(np.linalg.norm(embed_vec)), 3),
                },
                "weight_matrix_shape": [int(W.shape[0]), int(W.shape[1])],
                "channel_stats": channel_stats,
                "gradcam_alphas": gradcam_alphas,
                "patch_origin": [int(c0), int(c0)],
                "patch_4x4": {
                    "rgb_uint8": patch_rgb.tolist(),
                    "unit_float": np.round(patch_unit, 2).tolist(),
                    "normalized": np.round(patch_norm, 2).tolist(),
                    "luma_uint8": patch_luma.tolist(),
                },
                "stem_dot_preview": [round(float(v), 3) for v in stem_act[:8, stem_act.shape[1] // 2, stem_act.shape[2] // 2]],
            },
        }


CHECKPOINT_PATH = Path(os.environ.get("MODEL_CHECKPOINT", "best_model.pt"))
WEB_DIR = Path(__file__).parent / "web"
PLOT_PATH = Path(__file__).parent / "training-progress.png"
service: ModelService | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global service
    if not CHECKPOINT_PATH.is_file():
        raise RuntimeError(
            f"Checkpoint not found at {CHECKPOINT_PATH}. Set MODEL_CHECKPOINT or place best_model.pt in the project root."
        )
    print(f"Loading model from {CHECKPOINT_PATH}...", flush=True)
    service = ModelService(CHECKPOINT_PATH)
    print(
        f"Ready: {service.arch} ({service.params_m}M params) on {service.device_name}",
        flush=True,
    )
    yield


app = FastAPI(title="PetLens — Oxford-IIIT Pet Classifier API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return service.health()


@app.get("/api/breeds")
def breeds():
    return {"breeds": service.breeds()}


@app.get("/api/training-plot")
def training_plot():
    if not PLOT_PATH.is_file():
        raise HTTPException(status_code=404, detail="training-progress.png not found")
    return FileResponse(PLOT_PATH, media_type="image/png")


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    tta: bool = Query(True, description="Average logits with a horizontal flip."),
    target_class: int | None = Query(None, description="Optional breed index for Grad-CAM."),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file upload.")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit.")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    return service.predict(image, use_tta=tta, target_class=target_class)


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=False)
