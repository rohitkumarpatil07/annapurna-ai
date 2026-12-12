import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image, ImageOps

from app.config import (
    WEIGHTS_DIR,
    DEVICE,
    INPUT_SIZE,
    BATCH_SIZE,
    DEFAULT_DPI,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PURE_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
    INFERENCE_MODE,
)
from app.cv_pipeline import extract_oriented_grains


def pad_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    pad = (
        (m - w) // 2,
        (m - h) // 2,
        m - w - (m - w) // 2,
        m - h - (m - h) // 2,
    )
    return ImageOps.expand(img, border=pad, fill=(0, 0, 0))


class RiceClassifierEngine:
    def __init__(self, checkpoint_path: Path | None = None):
        self.device = torch.device(DEVICE)
        self.checkpoint_path = checkpoint_path or self._find_checkpoint()
        self.class_names: List[str] = []
        self.val_accuracy: float | None = None
        self.epoch: int | None = None
        self.model = None
        self.use_cuda = self.device.type == "cuda"
        self._pool = ThreadPoolExecutor(max_workers=6)

        self.transform = transforms.Compose([
            transforms.Lambda(pad_to_square),
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        if self.checkpoint_path and self.checkpoint_path.exists():
            self._load_model(self.checkpoint_path)
        else:
            raise FileNotFoundError(
                f"No .pth/.pt checkpoint found in {WEIGHTS_DIR}."
            )

    def _find_checkpoint(self) -> Path | None:
        candidates = list(WEIGHTS_DIR.glob("*.pth")) + list(WEIGHTS_DIR.glob("*.pt"))
        return candidates[0] if candidates else None

    def _load_model(self, path: Path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"]
        self.class_names = list(ckpt["class_names"])
        self.val_accuracy = ckpt.get("val_accuracy")
        self.epoch = ckpt.get("epoch")

        num_classes = len(self.class_names)

        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )

        cleaned_sd = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(cleaned_sd, strict=True)
        model = model.to(self.device).eval()

        if self.use_cuda:
            model = model.half()
            with torch.inference_mode():
                dummy = torch.zeros((16, 3, INPUT_SIZE, INPUT_SIZE), device=self.device, dtype=torch.float16)
                _ = model(dummy)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        self.model = model

    @torch.inference_mode()
    def _predict_batch(self, images: List[Image.Image]) -> List[Dict[str, Any]]:
        t0 = time.perf_counter()
        all_tensors = list(self._pool.map(self.transform, images))
        t1 = time.perf_counter()

        eff_batch = 16 if self.use_cuda else BATCH_SIZE
        k_top = min(3, len(self.class_names))
        all_vals_gpu = []
        all_idxs_gpu = []

        for start in range(0, len(all_tensors), eff_batch):
            batch_t = torch.stack(all_tensors[start : start + eff_batch])
            if self.use_cuda:
                batch_t = batch_t.to(self.device, dtype=torch.float16, non_blocking=True)
            else:
                batch_t = batch_t.to(self.device)

            logits = self.model(batch_t)
            probs = F.softmax(logits.float(), dim=1)
            top_vals, top_idxs = torch.topk(probs, k=k_top, dim=1)
            all_vals_gpu.append(top_vals)
            all_idxs_gpu.append(top_idxs)

        vals_cpu = torch.cat(all_vals_gpu, dim=0).cpu().tolist()
        idxs_cpu = torch.cat(all_idxs_gpu, dim=0).cpu().tolist()

        if self.use_cuda:
            torch.cuda.empty_cache()

        predictions = []
        for vals_row, idxs_row in zip(vals_cpu, idxs_cpu):
            conf = float(vals_row[0])
            idx = int(idxs_row[0])
            top3 = [
                {"variety": self.class_names[int(i)], "prob": round(float(v), 4)}
                for v, i in zip(vals_row, idxs_row)
            ]
            predictions.append({
                "predicted_class": self.class_names[idx],
                "confidence": round(conf, 4),
                "low_confidence": bool(conf < LOW_CONFIDENCE_THRESHOLD),
                "top3": top3,
            })

        t2 = time.perf_counter()
        vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if self.use_cuda else 0
        print(
            f"[TIMING] Device: {self.device} ({INPUT_SIZE}px, FP16, Peak VRAM: {vram_mb} MB) | "
            f"Grains: {len(images)} | Transforms: {t1 - t0:.2f}s | Forward: {t2 - t1:.2f}s"
        )
        return predictions

    def classify_image(
        self,
        image_path: str | Path,
        crops_save_dir: Path | None = None,
        dpi: float = DEFAULT_DPI,
    ) -> Dict[str, Any]:
        if INFERENCE_MODE == "whole_image":
            img = Image.open(image_path).convert("RGB")
            pred = self._predict_batch([img])[0]
            return {
                "mode": "whole_image",
                "status": "PURE",
                "total_grains": 1,
                "dominant_variety": pred["predicted_class"],
                "dominant_percentage": round(pred["confidence"] * 100, 1),
                "breakdown": [{
                    "variety": pred["predicted_class"],
                    "count": 1,
                    "percentage": round(pred["confidence"] * 100, 1),
                }],
                "metrics": {
                    "avg_confidence": round(pred["confidence"] * 100, 1),
                    "avg_lw_ratio": 0.0,
                    "avg_length_px": 0.0,
                    "avg_width_px": 0.0,
                    "avg_length_mm": 0.0,
                    "avg_width_mm": 0.0,
                    "ref_length_px": 0.0,
                    "head_count": 1,
                    "large_broken_count": 0,
                    "small_broken_count": 0,
                    "broken_count": 0,
                    "broken_percentage": 0.0,
                    "chalky_count": 0,
                    "chalky_percentage": 0.0,
                    "discolored_count": 0,
                    "discolored_percentage": 0.0,
                    "low_conf_count": int(pred["low_confidence"]),
                    "image_width": img.width,
                    "image_height": img.height,
                    "dpi": float(dpi),
                },
                "grains": [{
                    "grain_id": 1,
                    "crop_path": None,
                    "bbox_norm": [0.0, 0.0, 1.0, 1.0],
                    "length_px": 0.0,
                    "width_px": 0.0,
                    "lw_ratio": 0.0,
                    "chalkiness_pct": 0.0,
                    "discolored": False,
                    "size_class": "HEAD",
                    "is_broken": False,
                    "audited_class": None,
                    "excluded": False,
                    "changed": False,
                    **pred,
                }],
            }

        t_cv0 = time.perf_counter()
        extracted, (img_w, img_h) = extract_oriented_grains(image_path, save_dir=crops_save_dir)
        t_cv1 = time.perf_counter()
        print(f"[TIMING] OpenCV + Morphometrics: {t_cv1 - t_cv0:.2f}s")

        if not extracted:
            return {
                "mode": "per_grain",
                "status": "NO_GRAINS",
                "total_grains": 0,
                "dominant_variety": "None",
                "dominant_percentage": 0.0,
                "breakdown": [],
                "metrics": {
                    "avg_confidence": 0.0,
                    "avg_lw_ratio": 0.0,
                    "avg_length_px": 0.0,
                    "avg_width_px": 0.0,
                    "avg_length_mm": 0.0,
                    "avg_width_mm": 0.0,
                    "ref_length_px": 0.0,
                    "head_count": 0,
                    "large_broken_count": 0,
                    "small_broken_count": 0,
                    "broken_count": 0,
                    "broken_percentage": 0.0,
                    "chalky_count": 0,
                    "chalky_percentage": 0.0,
                    "discolored_count": 0,
                    "discolored_percentage": 0.0,
                    "low_conf_count": 0,
                    "image_width": img_w,
                    "image_height": img_h,
                    "dpi": float(dpi),
                },
                "grains": [],
            }

        pil_crops = [item["pil_crop"] for item in extracted]
        preds = self._predict_batch(pil_crops)

        mm_per_px = 25.4 / max(float(dpi), 1.0)
        grains = []
        counts = Counter()
        head_count = 0
        large_broken_count = 0
        small_broken_count = 0
        chalky_count = 0
        discolored_count = 0
        low_conf_count = 0

        for i, (pred, item) in enumerate(zip(preds, extracted), start=1):
            counts[pred["predicted_class"]] += 1
            sc = item["size_class"]
            if sc == "HEAD":
                head_count += 1
            elif sc == "LARGE_BROKEN":
                large_broken_count += 1
            else:
                small_broken_count += 1

            if item["chalkiness_pct"] >= 25.0:
                chalky_count += 1
            if item["discolored"]:
                discolored_count += 1
            if pred["low_confidence"]:
                low_conf_count += 1

            grains.append({
                "grain_id": i,
                "crop_path": item["crop_path"],
                "bbox_norm": item["bbox_norm"],
                "length_px": item["length_px"],
                "width_px": item["width_px"],
                "lw_ratio": item["lw_ratio"],
                "chalkiness_pct": item["chalkiness_pct"],
                "discolored": item["discolored"],
                "size_class": sc,
                "is_broken": item["is_broken"],
                "audited_class": None,
                "excluded": False,
                "changed": False,
                **pred,
            })

        total = len(grains)
        breakdown = [
            {
                "variety": variety,
                "count": count,
                "percentage": round((count / total) * 100, 1),
            }
            for variety, count in counts.most_common()
        ]

        dominant = breakdown[0]
        status = "PURE" if dominant["percentage"] >= PURE_THRESHOLD else "BLENDED"

        avg_conf = round(sum(g["confidence"] for g in grains) / total * 100.0, 1)
        avg_lw = round(sum(g["lw_ratio"] for g in grains) / total, 2)
        avg_l_px = round(sum(g["length_px"] for g in grains) / total, 1)
        avg_w_px = round(sum(g["width_px"] for g in grains) / total, 1)
        broken_total = large_broken_count + small_broken_count

        metrics = {
            "avg_confidence": avg_conf,
            "avg_lw_ratio": avg_lw,
            "avg_length_px": avg_l_px,
            "avg_width_px": avg_w_px,
            "avg_length_mm": round(avg_l_px * mm_per_px, 2),
            "avg_width_mm": round(avg_w_px * mm_per_px, 2),
            "ref_length_px": extracted[0].get("ref_length_px", avg_l_px),
            "head_count": head_count,
            "large_broken_count": large_broken_count,
            "small_broken_count": small_broken_count,
            "broken_count": broken_total,
            "broken_percentage": round((broken_total / total) * 100.0, 1),
            "chalky_count": chalky_count,
            "chalky_percentage": round((chalky_count / total) * 100.0, 1),
            "discolored_count": discolored_count,
            "discolored_percentage": round((discolored_count / total) * 100.0, 1),
            "low_conf_count": low_conf_count,
            "image_width": img_w,
            "image_height": img_h,
            "dpi": float(dpi),
        }

        return {
            "mode": "per_grain",
            "status": status,
            "total_grains": total,
            "dominant_variety": dominant["variety"],
            "dominant_percentage": dominant["percentage"],
            "breakdown": breakdown,
            "metrics": metrics,
            "grains": grains,
        }