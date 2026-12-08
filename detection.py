"""
detection.py
------------
Image registration (CAD-to-Real alignment) and component-wise visual
presence/absence inspection using classical OpenCV computer vision.

Pipeline:
1. Feature matching (SIFT/ORB + RANSAC) and Phase Correlation provide initial
   alignment candidates alongside Identity.
2. Coarse-to-fine Gradient Enhanced Correlation Coefficient (ECC) refines
   the alignment from Affine -> Homography using edge/gradient maps so it
   handles lighting and material color differences between CAD and real metal.
3. Alignment quality gate checks if registration is reliable; if not, parts
   are flagged as Uncertain rather than producing fake results.
4. Component-wise inspection compares CAD edges, gradient structure, local
   3D relief/contrast, and interior texture at each aligned mask region.
"""

from typing import Dict, List, Tuple, Any, Optional
import cv2
import numpy as np

from preprocessing import (
    preprocess_gray_clahe,
    compute_gradient_magnitude,
)


def _is_valid_homography(H: Optional[np.ndarray], img_shape: Tuple[int, int]) -> bool:
    """
    Sanity-check a 3x3 homography matrix so degenerate warps are rejected.
    """
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return False
    if abs(H[2, 2]) < 1e-6:
        return False

    Hn = H / H[2, 2]
    A = Hn[:2, :2]
    det = float(np.linalg.det(A))
    if det < 0.15 or det > 6.0:
        return False

    # Check singular values to avoid extreme shearing/collapse
    svals = np.linalg.svd(A, compute_uv=False)
    if svals[1] < 1e-4 or (svals[0] / svals[1]) > 4.0:
        return False

    # Keep projective distortion within realistic camera bounds
    if abs(Hn[2, 0]) > 2e-3 or abs(Hn[2, 1]) > 2e-3:
        return False

    # Check translation doesn't throw the object completely off-screen
    h, w = img_shape
    if abs(Hn[0, 2]) > w * 0.9 or abs(Hn[1, 2]) > h * 0.9:
        return False
    return True


def _try_feature_homography(
    cad_eq: np.ndarray,
    real_eq: np.ndarray,
    fg_mask: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Attempt SIFT (then ORB fallback) feature matching with Lowe's ratio test
    and RANSAC homography estimation. Returns 3x3 H or None.
    """
    detectors = [
        ("SIFT", cv2.SIFT_create(nfeatures=2000), cv2.NORM_L2),
        ("ORB", cv2.ORB_create(nfeatures=2500), cv2.NORM_HAMMING),
    ]

    for _, detector, norm_type in detectors:
        kp1, des1 = detector.detectAndCompute(cad_eq, fg_mask)
        kp2, des2 = detector.detectAndCompute(real_eq, None)
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            continue

        matcher = cv2.BFMatcher(norm_type)
        knn = matcher.knnMatch(des1, des2, k=2)
        good = [m_n[0] for m_n in knn if len(m_n) == 2 and m_n[0].distance < 0.75 * m_n[1].distance]
        if len(good) < 10:
            continue

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
        if inliers >= 10 and _is_valid_homography(H, real_eq.shape[:2]):
            return H.astype(np.float32)

    return None


def _normalized_gradient_corr(
    grad_cad: np.ndarray,
    grad_real: np.ndarray,
    H: np.ndarray,
    fg_mask: np.ndarray,
) -> float:
    """
    Evaluate how well a candidate homography H aligns CAD gradients to Real gradients.
    """
    h, w = grad_real.shape[:2]
    warped_cad = cv2.warpPerspective(grad_cad, H, (w, h))
    warped_mask = cv2.warpPerspective(fg_mask, H, (w, h), flags=cv2.INTER_NEAREST) > 0
    if int(warped_mask.sum()) < 50:
        return -1.0

    v1 = warped_cad[warped_mask]
    v2 = grad_real[warped_mask]
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def align_cad_to_real(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    fg_mask: np.ndarray,
    min_ecc_threshold: float = 0.30,
) -> Dict[str, Any]:
    """
    Align the CAD image (and its segmentation mask) onto the Real photograph.

    Returns a dict with:
        homography: 3x3 float32 matrix mapping CAD -> Real coordinates
        aligned: bool indicating whether alignment succeeded reliably
        alignment_score: ECC correlation score (0.0 to 1.0)
        method: description of the registration path used
        message: human-readable status message
    """
    cad_h, cad_w = cad_bgr.shape[:2]
    real_h, real_w = real_bgr.shape[:2]

    # Work at ~800px max dimension for fast, scale-consistent registration
    scale_c = 800.0 / max(cad_h, cad_w)
    scale_r = 800.0 / max(real_h, real_w)

    cad_s = cv2.resize(cad_bgr, None, fx=scale_c, fy=scale_c, interpolation=cv2.INTER_AREA)
    real_s = cv2.resize(real_bgr, None, fx=scale_r, fy=scale_r, interpolation=cv2.INTER_AREA)
    fg_s = cv2.resize(
        fg_mask.astype(np.uint8),
        (cad_s.shape[1], cad_s.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

    # Dilate foreground mask slightly so outer silhouette edges are included
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fg_dil = cv2.dilate(fg_s, dil_kernel)

    cad_eq = preprocess_gray_clahe(cad_s)
    real_eq = preprocess_gray_clahe(real_s)

    grad_cad_coarse = compute_gradient_magnitude(cad_eq, blur_ksize=15)
    grad_real_coarse = compute_gradient_magnitude(real_eq, blur_ksize=15)
    grad_cad_coarse /= (grad_cad_coarse.max() + 1e-6)
    grad_real_coarse /= (grad_real_coarse.max() + 1e-6)

    grad_cad_fine = compute_gradient_magnitude(cad_eq, blur_ksize=5)
    grad_real_fine = compute_gradient_magnitude(real_eq, blur_ksize=5)
    grad_cad_fine /= (grad_cad_fine.max() + 1e-6)
    grad_real_fine /= (grad_real_fine.max() + 1e-6)

    # Build candidate initial transforms (in small-image coordinates)
    candidates: List[Tuple[str, np.ndarray]] = [("Identity", np.eye(3, dtype=np.float32))]

    # Candidate 2: Phase correlation for large shifts (if same small shape)
    if grad_cad_coarse.shape == grad_real_coarse.shape:
        shift, _ = cv2.phaseCorrelate(
            (grad_cad_coarse * fg_dil).astype(np.float32),
            grad_real_coarse.astype(np.float32),
        )
        H_shift = np.array(
            [[1.0, 0.0, float(shift[0])], [0.0, 1.0, float(shift[1])], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        if _is_valid_homography(H_shift, real_s.shape[:2]):
            candidates.append(("Phase Correlation", H_shift))

    # Candidate 3: Feature matching (SIFT/ORB + RANSAC)
    H_feat = _try_feature_homography(cad_eq, real_eq, fg_dil)
    if H_feat is not None:
        candidates.append(("Feature Matching (RANSAC)", H_feat))

    # Pick candidate with best initial gradient correlation
    best_name, best_H_init = max(
        candidates,
        key=lambda c: _normalized_gradient_corr(grad_cad_coarse, grad_real_coarse, c[1], fg_dil),
    )

    # Coarse-to-fine Gradient ECC refinement
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)
    warp_aff = best_H_init[:2, :].astype(np.float32).copy()
    ecc_score = 0.0
    warp_hom = best_H_init.copy()

    try:
        _, warp_aff = cv2.findTransformECC(
            grad_cad_coarse,
            grad_real_coarse,
            warp_aff,
            cv2.MOTION_AFFINE,
            criteria,
            inputMask=fg_dil,
        )
        warp_hom = np.vstack([warp_aff, [0.0, 0.0, 1.0]]).astype(np.float32)
        ecc_score, warp_hom = cv2.findTransformECC(
            grad_cad_fine,
            grad_real_fine,
            warp_hom,
            cv2.MOTION_HOMOGRAPHY,
            criteria,
            inputMask=fg_dil,
        )
        method_used = f"{best_name} + Coarse-to-Fine Gradient ECC"
    except cv2.error:
        # Fallback: evaluate best initial transform directly if ECC diverges
        ecc_score = _normalized_gradient_corr(grad_cad_fine, grad_real_fine, best_H_init, fg_dil)
        warp_hom = best_H_init
        method_used = f"{best_name} (ECC did not converge)"

    # Map small-image homography back to full-resolution CAD -> Real coordinates
    S_c = np.diag([scale_c, scale_c, 1.0]).astype(np.float32)
    S_r_inv = np.diag([1.0 / scale_r, 1.0 / scale_r, 1.0]).astype(np.float32)
    H_full = (S_r_inv @ warp_hom @ S_c).astype(np.float32)

    valid_geom = _is_valid_homography(H_full, (real_h, real_w))
    aligned = bool(valid_geom and ecc_score >= min_ecc_threshold)

    if aligned:
        msg = f"Reliable alignment achieved (ECC score: {ecc_score:.3f})."
    elif not valid_geom:
        msg = (
            "Alignment failed: geometric transformation became unstable. "
            "Ensure the real photo shows the same object side/view as the CAD image."
        )
    else:
        msg = (
            f"Low alignment confidence (ECC score: {ecc_score:.3f} < {min_ecc_threshold:.2f}). "
            "The real photograph may be from a very different angle, heavily occluded, "
            "or an unrelated scene. Reporting components as Uncertain instead of guessing."
        )

    return {
        "homography": H_full,
        "aligned": aligned,
        "alignment_score": float(max(0.0, ecc_score)),
        "method": method_used,
        "message": msg,
    }


def inspect_components(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    label_map: np.ndarray,
    visible_components: List[Dict[str, Any]],
    alignment: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Compare each visible CAD component against the aligned region in the Real photo.

    Returns:
        results: list of per-component inspection dicts:
            name, pixel_value, status ('Present'|'Absent'|'Uncertain'),
            confidence (0..100 float), edge_recall, grad_similarity, reason, real_bbox
        warped_label_map: CAD label map projected into Real image coordinates
    """
    real_h, real_w = real_bgr.shape[:2]
    H = alignment["homography"]

    # If alignment failed, do not generate fake detections
    if not alignment["aligned"]:
        fallback_mask = cv2.resize(label_map.astype(np.int32), (real_w, real_h), interpolation=cv2.INTER_NEAREST)
        results = []
        for comp in visible_components:
            results.append({
                "name": comp["name"],
                "pixel_value": comp["pixel_value"],
                "status": "Uncertain",
                "confidence": round(alignment["alignment_score"] * 100.0, 1),
                "edge_recall": 0.0,
                "grad_similarity": 0.0,
                "reason": "Reliable CAD-to-Real alignment could not be established.",
                "cad_bbox": comp["bbox"],
                "real_bbox": None,
            })
        return results, fallback_mask

    # Warp CAD image and segmentation mask into Real photograph space
    cad_warped = cv2.warpPerspective(cad_bgr, H, (real_w, real_h))
    warped_label_map = cv2.warpPerspective(
        label_map.astype(np.int32),
        H,
        (real_w, real_h),
        flags=cv2.INTER_NEAREST,
    )

    # Analyze at <=1600px max dimension for consistent edge/kernel scaling and speed
    an_scale = min(1.0, 1600.0 / max(real_h, real_w))
    cad_a = cv2.resize(cad_warped, None, fx=an_scale, fy=an_scale, interpolation=cv2.INTER_AREA)
    real_a = cv2.resize(real_bgr, None, fx=an_scale, fy=an_scale, interpolation=cv2.INTER_AREA)
    mask_a = cv2.resize(
        warped_label_map,
        (real_a.shape[1], real_a.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

    c_raw_gray = cv2.cvtColor(cad_a, cv2.COLOR_BGR2GRAY)
    r_raw_gray = cv2.cvtColor(real_a, cv2.COLOR_BGR2GRAY)
    c_clahe = preprocess_gray_clahe(cad_a)
    r_clahe = preprocess_gray_clahe(real_a)

    c_grad = compute_gradient_magnitude(c_clahe)
    r_grad = compute_gradient_magnitude(r_clahe)

    c_edges = cv2.Canny(c_clahe, 40, 120)
    r_edges = cv2.Canny(r_clahe, 40, 120)
    # Small 3px tolerance around real edges to absorb minor CAD-vs-Real perspective residuals
    r_edges_tol = cv2.dilate(r_edges, np.ones((7, 7), dtype=np.uint8))

    total_fg_area = max(1, int((mask_a > 0).sum()))
    dil_7 = np.ones((7, 7), dtype=np.uint8)

    results: List[Dict[str, Any]] = []
    for comp in visible_components:
        sv = comp["pixel_value"]
        comp_bin = (mask_a == sv).astype(np.uint8)
        comp_area = int(comp_bin.sum())

        if comp_area < 10:
            results.append({
                "name": comp["name"],
                "pixel_value": sv,
                "status": "Uncertain",
                "confidence": 0.0,
                "edge_recall": 0.0,
                "grad_similarity": 0.0,
                "reason": "Component fell outside visible frame after alignment.",
                "cad_bbox": comp["bbox"],
                "real_bbox": None,
            })
            continue

        comp_mask = comp_bin > 0
        comp_dil = cv2.dilate(comp_bin, dil_7) > 0

        # 1. Edge recall: how many CAD edges appear in the Real image nearby
        cad_edge_roi = (c_edges > 0) & comp_dil
        edge_recall = (
            float((r_edges_tol[cad_edge_roi] > 0).mean())
            if int(cad_edge_roi.sum()) > 0
            else 0.0
        )

        # 2. Gradient magnitude cosine similarity
        c_vec = c_grad[comp_dil]
        r_vec = r_grad[comp_dil]
        denom = float(np.linalg.norm(c_vec) * np.linalg.norm(r_vec))
        cos_g = float(np.dot(c_vec, r_vec) / denom) if denom > 1e-6 else 0.0
        cos_norm = float(np.clip((cos_g - 0.14) / 0.28, 0.0, 1.0))

        area_ratio = comp_area / total_fg_area
        if area_ratio > 0.05:
            # Large structural panels (box, side cover): flat interiors, verified by contours
            conf = 0.55 * edge_recall + 0.45 * cos_norm
            reason_detail = f"Boundary edge recall {edge_recall:.0%}, gradient match {cos_g:.2f}"
        else:
            # Fasteners & small parts: verify edges, gradient match, 3D relief & interior
            vals = r_raw_gray[comp_mask]
            spread = float(np.percentile(vals, 95) - np.percentile(vals, 5))
            std_val = float(vals.std())
            r_grad_mean = float(r_grad[comp_mask].mean())

            relief_score = float(np.clip(0.5 * (spread / 60.0) + 0.5 * (std_val / 22.0), 0.0, 1.0))
            grad_score = float(np.clip(r_grad_mean / 35.0, 0.0, 1.0))

            # Check interior body separately for solid compact parts (catches empty bolt holes)
            ys, xs = np.where(comp_mask)
            bw, bh = int(xs.max() - xs.min()), int(ys.max() - ys.min())
            er_r = max(2, min(8, int(0.18 * min(bw, bh))))
            b_in = cv2.erode(comp_bin, np.ones((2 * er_r + 1, 2 * er_r + 1), dtype=np.uint8)) > 0

            if int(b_in.sum()) >= 150:
                in_edge_density = float((r_edges[b_in] > 0).mean())
                in_grad_mean = float(r_grad[b_in].mean())
                in_score = float(np.clip(0.5 * (in_grad_mean / 45.0) + 0.5 * (in_edge_density / 0.10), 0.0, 1.0))
                appearance = 0.40 * relief_score + 0.25 * grad_score + 0.35 * in_score
            else:
                appearance = 0.55 * relief_score + 0.45 * grad_score

            conf = 0.35 * edge_recall + 0.30 * cos_norm + 0.35 * appearance

            # Nearly featureless flat surface (painted over / completely absent)
            if r_grad_mean < 10.0:
                conf = min(conf, 0.22)

            reason_detail = (
                f"Edge recall {edge_recall:.0%}, gradient match {cos_g:.2f}, "
                f"local relief {spread:.0f}"
            )

        conf = float(np.clip(conf, 0.0, 1.0))
        if conf >= 0.62:
            status = "Present"
        elif conf < 0.45:
            status = "Absent"
        else:
            status = "Uncertain"

        # Full-resolution bounding box on Real image
        ys_full, xs_full = np.where(warped_label_map == sv)
        real_bbox = (
            (int(xs_full.min()), int(ys_full.min()), int(xs_full.max()), int(ys_full.max()))
            if len(xs_full) > 0
            else None
        )

        results.append({
            "name": comp["name"],
            "pixel_value": sv,
            "status": status,
            "confidence": round(conf * 100.0, 1),
            "edge_recall": round(edge_recall, 3),
            "grad_similarity": round(cos_g, 3),
            "reason": reason_detail,
            "cad_bbox": comp["bbox"],
            "real_bbox": real_bbox,
        })

    return results, warped_label_map
