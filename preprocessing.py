"""
preprocessing.py
----------------
Helper functions to load CAD images, real photographs, segmentation masks,
and JSON part-name mappings, plus standard OpenCV preprocessing (CLAHE,
gradient maps, and Canny edge maps).
"""

import json
from typing import Dict, List, Tuple, Any
import cv2
import numpy as np
from PIL import Image


def load_image_bgr(file_or_path: Any) -> np.ndarray:
    """
    Load an image from a file path or Streamlit UploadedFile into an OpenCV BGR array.
    Handles grayscale, RGB, and RGBA inputs cleanly.
    """
    if isinstance(file_or_path, str):
        img = cv2.imread(file_or_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not read image from path: {file_or_path}")
    else:
        pil_img = Image.open(file_or_path)
        img = np.array(pil_img)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def load_mask_array(file_or_path: Any) -> np.ndarray:
    """
    Load a segmentation mask image as a raw array without altering pixel IDs.
    """
    if isinstance(file_or_path, str):
        mask = cv2.imread(file_or_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise ValueError(f"Could not read mask from path: {file_or_path}")
        return mask

    pil_mask = Image.open(file_or_path)
    arr = np.array(pil_mask)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        # Convert RGB/RGBA to BGR/BGRA to match OpenCV channel ordering
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr


def parse_part_mapping(json_file_or_path: Any) -> List[Dict[str, Any]]:
    """
    Parse the JSON part-name-to-pixel-value mapping file.

    Supports both:
    1. VizExperts format:
       { "Mask_00_00.bmp": [ {"NodeId": 0, "Name": "box", "StencilValue": 2}, ... ] }
    2. Flat dictionary format:
       { "box": 2, "bolt_1": 3, ... }
    """
    if isinstance(json_file_or_path, str):
        with open(json_file_or_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        if hasattr(json_file_or_path, "seek"):
            json_file_or_path.seek(0)
        data = json.load(json_file_or_path)

    parts: List[Dict[str, Any]] = []

    if isinstance(data, dict):
        first_val = next(iter(data.values()), None)
        if isinstance(first_val, list):
            # VizExperts format: first key points to list of dicts
            for item in first_val:
                if "Name" in item and "StencilValue" in item:
                    parts.append({
                        "name": str(item["Name"]),
                        "pixel_value": int(item["StencilValue"]),
                    })
        else:
            # Simple {"part_name": pixel_value} format
            for part_name, val in data.items():
                if isinstance(val, (int, float)):
                    parts.append({
                        "name": str(part_name),
                        "pixel_value": int(val),
                    })
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "Name" in item and "StencilValue" in item:
                parts.append({
                    "name": str(item["Name"]),
                    "pixel_value": int(item["StencilValue"]),
                })

    if not parts:
        raise ValueError("No valid part name -> pixel value entries found in JSON.")
    return parts


def extract_label_map(mask_raw: np.ndarray, expected_values: List[int]) -> np.ndarray:
    """
    Extract a clean 2D integer label map (H x W) from the mask image.

    In 24-bit BMP stencil masks (such as VizExperts Mask_00_00.bmp), stencil IDs
    may be stored in a single RGB channel (e.g., Red channel -> BGR channel 2)
    while the other two channels are zero. This function automatically selects
    the channel with the best match to expected_values.
    """
    if mask_raw.ndim == 2:
        return mask_raw.astype(np.int32)

    expected_set = set(expected_values)
    best_channel = 0
    best_overlap = -1
    best_unique_count = -1

    for ch in range(min(3, mask_raw.shape[2])):
        unique_vals = set(np.unique(mask_raw[:, :, ch]).tolist())
        overlap = len(unique_vals.intersection(expected_set))
        if overlap > best_overlap or (
            overlap == best_overlap and len(unique_vals) > best_unique_count
        ):
            best_overlap = overlap
            best_unique_count = len(unique_vals)
            best_channel = ch

    return mask_raw[:, :, best_channel].astype(np.int32)


def extract_visible_components(
    label_map: np.ndarray,
    parts_mapping: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extract individual component masks from the 2D label map.

    Filters out:
    - Occluded components (0 pixels in the mask)
    - 1-pixel anti-aliasing border artifacts along boundaries (0 pixels left
      after a 3x3 morphological erosion).

    Returns:
        visible_components: list of dicts with name, pixel_value, mask, bbox, area
        occluded_components: list of dicts with name, pixel_value (not visible in CAD view)
    """
    kernel_3 = np.ones((3, 3), dtype=np.uint8)
    visible: List[Dict[str, Any]] = []
    occluded: List[Dict[str, Any]] = []

    for part in parts_mapping:
        sv = part["pixel_value"]
        binary = (label_map == sv).astype(np.uint8)
        raw_area = int(binary.sum())

        if raw_area == 0:
            occluded.append({"name": part["name"], "pixel_value": sv, "reason": "Occluded / zero pixels"})
            continue

        # Check if component survives a 1-pixel erosion (removes 1px anti-aliasing seams)
        eroded = cv2.erode(binary, kernel_3, iterations=1)
        if int(eroded.sum()) == 0:
            occluded.append({"name": part["name"], "pixel_value": sv, "reason": "Edge artifact only"})
            continue

        # Strip stray anti-aliasing speckles far from the main component body
        num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        if num_cc > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_cc = int(areas.max())
            min_keep = max(25, int(0.02 * max_cc))
            clean_bin = np.zeros_like(binary)
            for lbl in range(1, num_cc):
                if stats[lbl, cv2.CC_STAT_AREA] >= min_keep:
                    clean_bin[cc_labels == lbl] = 1
            if int(clean_bin.sum()) > 0:
                binary = clean_bin
                # Update label_map in place so warped masks stay speckle-free too
                label_map[(label_map == sv) & (binary == 0)] = 0

        ys, xs = np.where(binary > 0)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        visible.append({
            "name": part["name"],
            "pixel_value": sv,
            "mask": binary,
            "area": int(binary.sum()),
            "bbox": bbox,
        })

    return visible, occluded


def preprocess_gray_clahe(bgr_img: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to grayscale and normalize local lighting using CLAHE.
    """
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def compute_gradient_magnitude(gray_img: np.ndarray, blur_ksize: int = 0) -> np.ndarray:
    """
    Compute Sobel gradient magnitude map (float32). Optionally smooth with Gaussian blur.
    """
    gx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    if blur_ksize >= 3:
        mag = cv2.GaussianBlur(mag, (blur_ksize, blur_ksize), 0)
    return mag
