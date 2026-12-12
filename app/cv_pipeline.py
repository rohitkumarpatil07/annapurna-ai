from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from PIL import Image

from app.config import MIN_GRAIN_AREA_RATIO, MAX_GRAIN_AREA_RATIO, CROP_PADDING

_IO_POOL = ThreadPoolExecutor(max_workers=8)


def _save_crop_bgr(out_file: str, crop_bgr: np.ndarray) -> None:
    cv2.imwrite(out_file, crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])


def extract_oriented_grains(
    image_path: str | Path,
    save_dir: Path | None = None,
) -> Tuple[List[Dict[str, Any]], Tuple[int, int]]:
    """
    Fast per-grain segmentation, vertical orientation alignment,
    normalized bounding boxes, and physical morphometrics (L/W, ISO 7301 broken grading,
    CIE L*a*b* chalkiness & discoloration).
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    img_h, img_w = img_bgr.shape[:2]
    total_pixels = img_h * img_w
    min_area = max(150, int(total_pixels * MIN_GRAIN_AREA_RATIO))
    max_area = max(50000, int(total_pixels * MAX_GRAIN_AREA_RATIO))

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    save_futures = []
    grain_idx = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        rect = cv2.minAreaRect(cnt)
        (cx, cy), (w, h), angle = rect
        if w < 10 or h < 10:
            continue

        # Ensure vertical orientation (height >= width)
        if w > h:
            angle += 90.0
            w, h = h, w

        # Axis-aligned bounding box normalized to [0..1] for canvas overlay
        bx, by, bw, bh = cv2.boundingRect(cnt)
        bbox_norm = [
            round(float(bx) / img_w, 5),
            round(float(by) / img_h, 5),
            round(float(bx + bw) / img_w, 5),
            round(float(by + bh) / img_h, 5),
        ]

        # Extract a local square patch around the grain before rotating
        patch_half = int(max(w, h) * 0.75) + CROP_PADDING + 10
        px1 = max(int(cx) - patch_half, 0)
        py1 = max(int(cy) - patch_half, 0)
        px2 = min(int(cx) + patch_half, img_w)
        py2 = min(int(cy) + patch_half, img_h)

        patch_bgr = img_bgr[py1:py2, px1:px2]
        patch_mask = binary[py1:py2, px1:px2]
        local_cx = cx - px1
        local_cy = cy - py1
        ph, pw = patch_bgr.shape[:2]

        rot_mat = cv2.getRotationMatrix2D((local_cx, local_cy), angle, 1.0)
        rot_bgr = cv2.warpAffine(
            patch_bgr, rot_mat, (pw, ph),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        rot_mask = cv2.warpAffine(
            patch_mask, rot_mat, (pw, ph),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        x1 = max(int(local_cx - w / 2) - CROP_PADDING, 0)
        y1 = max(int(local_cy - h / 2) - CROP_PADDING, 0)
        x2 = min(int(local_cx + w / 2) + CROP_PADDING, pw)
        y2 = min(int(local_cy + h / 2) + CROP_PADDING, ph)

        crop_bgr = rot_bgr[y1:y2, x1:x2]
        crop_mask = rot_mask[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            continue

        # CIE L*a*b* chalkiness & discoloration estimation inside grain mask
        mask_bool = crop_mask > 0
        mask_pixels = int(np.count_nonzero(mask_bool))
        chalkiness_pct = 0.0
        discolored = False
        if mask_pixels > 20:
            lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
            L = lab[:, :, 0][mask_bool]
            A = lab[:, :, 1][mask_bool].astype(np.int16) - 128
            B = lab[:, :, 2][mask_bool].astype(np.int16) - 128
            chalky_mask = (L > 202) & (np.abs(A) < 12) & (np.abs(B) < 18)
            chalkiness_pct = round(float(np.count_nonzero(chalky_mask) / mask_pixels * 100.0), 1)
            dark_ratio = float(np.count_nonzero(L < 85) / mask_pixels)
            mean_b = float(np.mean(B))
            discolored = bool(mean_b > 22.0 or dark_ratio > 0.18)

        crop_bgr = cv2.bitwise_and(crop_bgr, crop_bgr, mask=crop_mask)
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_crop = Image.fromarray(crop_rgb)

        saved_path = None
        if save_dir is not None:
            out_file = save_dir / f"grain_{grain_idx:03d}.jpg"
            saved_path = str(out_file)
            save_futures.append(_IO_POOL.submit(_save_crop_bgr, saved_path, crop_bgr))

        length_px = round(float(h), 2)
        width_px = round(float(w), 2)
        lw_ratio = round(float(h / max(w, 1e-5)), 2)

        results.append({
            "pil_crop": pil_crop,
            "crop_path": saved_path,
            "bbox_norm": bbox_norm,
            "length_px": length_px,
            "width_px": width_px,
            "lw_ratio": lw_ratio,
            "chalkiness_pct": chalkiness_pct,
            "discolored": discolored,
        })
        grain_idx += 1

    # Ensure all crop files finish writing before returning
    for fut in save_futures:
        fut.result()

    # ISO 7301 Head vs. Broken grain grading using 75th-percentile reference whole-grain length R
    if results:
        lengths = np.array([g["length_px"] for g in results], dtype=np.float32)
        ref_len = float(np.percentile(lengths, 75))
        for g in results:
            ratio_r = g["length_px"] / max(ref_len, 1e-5)
            if ratio_r >= 0.75:
                g["size_class"] = "HEAD"
                g["is_broken"] = False
            elif ratio_r >= 0.50:
                g["size_class"] = "LARGE_BROKEN"
                g["is_broken"] = True
            else:
                g["size_class"] = "SMALL_BROKEN"
                g["is_broken"] = True
            g["ref_length_px"] = round(ref_len, 2)

    return results, (int(img_w), int(img_h))