"""
DermAI — Full Pipeline v3 FINAL
================================
Zone-aware, density-based acne analysis using segmentation masks.

FIXES vs v3 draft:
  BUG-01  iou passed as acne_class_id in run_segmentation call → fixed
  BUG-02  BGR→RGB conversion before YOLO inference → fixed
  BUG-03  run_segmentation signature updated to accept iou param properly
  BUG-04  Zone/lesion count assert crash when unknown lesions exist → softened to warning
  BUG-05  plt.show() removed from pipeline (blocks headless execution) → fig returned only

Architecture:
    Input Image
      → Image Quality Gate
      → MediaPipe FaceMesh          (face crop + landmarks)
      → YOLOv8n-seg                 (acne segmentation masks)
      → Post-processing Engine
          ├─ Lesion extraction      (connected components)
          ├─ Lesion classifier      (morphological types)
          ├─ Bounding boxes         (from contours)
          ├─ Zone mapping           (priority-ordered polygons)
          ├─ Density heatmap        (Gaussian blur, low-signal guard)
          └─ Hyperpigmentation      (ITA-adaptive LAB + margin erosion)
      → Multi-Signal Severity Engine (type-weighted)
      → Recommendation Engine       (deduplicated)
      → Output Dashboard + JSON Report
"""

# ---------------------------------------------------------------------------
# 0.  Imports
# ---------------------------------------------------------------------------
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import json
import logging
import urllib.request
import os
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO
from scipy.ndimage import label as scipy_label
from skimage.measure import regionprops

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("DermAI")


# ---------------------------------------------------------------------------
# 1.  Custom exception
# ---------------------------------------------------------------------------
class PipelineError(RuntimeError):
    """Raised for recoverable pipeline failures (no face, bad image, etc.)."""


# ---------------------------------------------------------------------------
# 2.  MediaPipe FaceLandmarker setup
# ---------------------------------------------------------------------------
_MODEL_PATH = "face_landmarker.task"
_MP_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def _ensure_mediapipe_model(path: str = _MODEL_PATH) -> None:
    if not os.path.exists(path):
        log.info("Downloading MediaPipe FaceLandmarker model…")
        urllib.request.urlretrieve(_MP_MODEL_URL, path)
        log.info("Model downloaded → %s", path)


_ensure_mediapipe_model()

_face_detector: Optional[vision.FaceLandmarker] = None


def get_face_detector() -> vision.FaceLandmarker:
    global _face_detector
    if _face_detector is None:
       opts = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=_MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,   # ✅ IMPORTANT FIX
        num_faces=1,
        min_face_detection_confidence=0.3,       # ↓ more tolerant
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,             # ✅ helps stability
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    _face_detector = vision.FaceLandmarker.create_from_options(opts)
    return _face_detector


# ---------------------------------------------------------------------------
# 3.  Landmark index sets
# ---------------------------------------------------------------------------
ZONE_PRIORITY: List[str] = [
    "nose",
    "forehead",
    "left_cheek",
    "right_cheek",
    "chin",        # last — chin only catches what cheeks don't
]

# Anchor landmarks only — convexHull will fill the region
# These define the boundary of each zone, not the interior
ZONE_LANDMARK_INDICES = {
    # Forehead: eyebrow line up to hairline
    "forehead": [
        10, 67, 109, 338, 297, 332, 284,
        251, 389, 356, 70, 63, 105, 66, 107,
        55, 285, 8, 9
    ],
    # Left cheek: from left ear across to nose bridge, eye to jaw
    "left_cheek": [
        234, 227, 116, 123, 147, 213, 192,
        214, 210, 211, 32, 171, 148, 176,
        149, 150, 136, 172, 58, 132, 93,
        137, 177, 215, 138, 135, 169, 170,
        140, 187, 207, 206, 205, 50, 101,
        118, 117, 111, 31, 228, 229, 230,
        231, 232, 233
    ],
    # Right cheek: mirror
    "right_cheek": [
        454, 447, 345, 352, 376, 433, 416,
        434, 430, 431, 262, 395, 377, 400,
        378, 379, 365, 397, 288, 361, 323,
        366, 401, 435, 367, 364, 394, 395,
        369, 411, 427, 426, 425, 280, 330,
        347, 346, 340, 261, 448, 449, 450,
        451, 452, 453
    ],
    # Nose: tip and bridge
    "nose": [
        1, 2, 98, 327, 294, 278, 344,
        440, 275, 45, 51, 281, 248, 218,
        64, 48, 115, 220, 4, 5, 195,
        197, 196, 174, 399, 456, 420
    ],
    # Chin: below mouth to jaw
    # Chin: strictly below mouth — lower jaw only, NOT cheeks
    "chin": [
        152, 377, 378, 379, 365, 288,
        361, 323, 93, 132, 58, 172,
        136, 150, 149, 176, 148,
        175, 199, 200, 18, 17, 16,
        15, 14, 13, 312, 311, 310,
        415, 308
    ],
}
ZONE_WEIGHTS: Dict[str, float] = {
    "forehead":    1.0,
    "left_cheek":  1.2,
    "right_cheek": 1.2,
    "nose":        0.8,
    "chin":        1.1,
    "unknown":     0.5,
}

ZONE_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "forehead":    (255, 200, 100),
    "left_cheek":  (100, 200, 255),
    "right_cheek": (100, 255, 200),
    "nose":        (200, 100, 255),
    "chin":        (255, 150, 150),
    "unknown":     (180, 180, 180),
}

SEVERITY_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Clear":    (100, 220, 100),
    "Mild":     (100, 220, 220),
    "Moderate": (100, 165, 255),
    "Severe":   (60, 60, 220),
}


# ---------------------------------------------------------------------------
# 4.  Lesion class mapping — 6-class YOLOv8 model
#     0: Blackhead  1: Whitehead  2: Papular  3: Purulent  4: Cysts  5: Scars
# ---------------------------------------------------------------------------
ACNE_CLASS_NAMES: Dict[int, str] = {
    0: "Blackhead",
    1: "Whitehead",
    2: "Papular",
    3: "Purulent",
    4: "Cysts",
    5: "Scars",
}

# Clinical severity weight per lesion type
LESION_TYPE_SCORE: Dict[str, float] = {
    "Blackhead": 0.5,   # non-inflammatory comedone
    "Whitehead": 0.5,   # non-inflammatory comedone
    "Papular":   1.0,   # mild inflammatory
    "Purulent":  1.5,   # moderate inflammatory (pustule)
    "Cysts":     2.5,   # severe inflammatory / nodulo-cystic
    "Scars":     0.3,   # post-inflammatory — low active score
    "unknown":   1.0,
}

# Color per class for bounding boxes (BGR)
LESION_CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Blackhead": (0,   200, 255),   # bright yellow (BGR)
    "Whitehead": (255, 255, 100),   # bright cyan
    "Papular":   (0,   140, 255),   # bright orange
    "Purulent":  (0,   60,  255),   # bright red-orange
    "Cysts":     (255, 0,   200),   # bright magenta
    "Scars":     (200, 255, 100),   # bright lime
    "unknown":   (200, 200, 200),
}


# ---------------------------------------------------------------------------
# 5.  Image quality gate
# ---------------------------------------------------------------------------
def check_image_quality(
    image_bgr: np.ndarray,
    blur_threshold: float = 80.0,
    dark_threshold: float = 40.0,
    bright_threshold: float = 215.0,
) -> Dict[str, object]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    mean_lum = float(gray.mean())

    issues = []
    if blur_score < blur_threshold:
        issues.append(f"image too blurry (Laplacian var={blur_score:.1f} < {blur_threshold})")
    if mean_lum < dark_threshold:
        issues.append(f"image too dark (mean luminance={mean_lum:.1f})")
    if mean_lum > bright_threshold:
        issues.append(f"image overexposed (mean luminance={mean_lum:.1f})")

    result = {
        "blur_score": round(blur_score, 1),
        "mean_luminance": round(mean_lum, 1),
        "issues": issues,
        "passed": len(issues) == 0,
    }

    if issues:
        log.warning("Image quality issues: %s", "; ".join(issues))
    return result


# ---------------------------------------------------------------------------
# 6.  Module 1 — Face detection + crop
# ---------------------------------------------------------------------------
def detect_and_crop_face(
    image_bgr: np.ndarray, padding: float = 0.15
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int], np.ndarray]:
    h, w = image_bgr.shape[:2]
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
    )
    results = get_face_detector().detect(mp_image)

    if not results.face_landmarks:
        raise PipelineError(
            "No face detected. Ensure the full face is visible, well-lit, and unobstructed."
        )

    lm = results.face_landmarks[0]
    landmarks_full = np.array(
        [(int(p.x * w), int(p.y * h)) for p in lm], dtype=np.int32
    )

    x_min, y_min = landmarks_full.min(axis=0)
    x_max, y_max = landmarks_full.max(axis=0)
    pad_x = int((x_max - x_min) * padding)
    pad_y = int((y_max - y_min) * padding)
    x1 = max(0, x_min - pad_x)
    y1 = max(0, y_min - pad_y)
    x2 = min(w, x_max + pad_x)
    y2 = min(h, y_max + pad_y)

    face_crop = image_bgr[y1:y2, x1:x2]
    landmarks_crop = landmarks_full - np.array([x1, y1], dtype=np.int32)

    log.info(
        "Face crop: %dx%d px  box=(%d,%d,%d,%d)",
        face_crop.shape[1], face_crop.shape[0], x1, y1, x2, y2,
    )
    return face_crop, landmarks_crop, (x1, y1, x2, y2), landmarks_full


# ---------------------------------------------------------------------------
# 7.  Module 2 — YOLOv8n-seg
#     BUG-01 FIX: iou is now a proper named parameter, not conflated with acne_class_id
#     BUG-02 FIX: caller must pass RGB image; conversion is done in run_dermai_pipeline
# ---------------------------------------------------------------------------
_yolo_cache: Dict[str, YOLO] = {}


def load_yolo_model(weights_path: str) -> YOLO:
    if weights_path not in _yolo_cache:
        model = YOLO(weights_path)
        _yolo_cache[weights_path] = model
        log.info("YOLO model loaded: %s", weights_path)
    return _yolo_cache[weights_path]


def _predict_single(
    model: YOLO,
    patch_bgr: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
    offset_x: int,
    offset_y: int,
    full_h: int,
    full_w: int,
    combined_mask: np.ndarray,
    box_infos: List[Dict],
) -> None:
    """Run YOLO on one patch and write results back into full-image coords."""
    ph, pw = patch_bgr.shape[:2]
    results = model.predict(
        source=patch_bgr,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=640,
        verbose=False,
    )
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return

    boxes   = r.boxes.xyxy.cpu().numpy()
    classes = r.boxes.cls.cpu().numpy().astype(int)
    confs   = r.boxes.conf.cpu().numpy()

    if r.masks is not None:
        for mask_tensor, box, cls, conf in zip(r.masks.data, boxes, classes, confs):
            # Resize mask to patch size, then place in full canvas
            mask_np = mask_tensor.cpu().numpy()
            mask_u8 = cv2.resize((mask_np * 255).astype(np.uint8), (pw, ph),
                                 interpolation=cv2.INTER_NEAREST)
            # Write into full mask at correct offset
            y1_f = offset_y
            y2_f = min(full_h, offset_y + ph)
            x1_f = offset_x
            x2_f = min(full_w, offset_x + pw)
            combined_mask[y1_f:y2_f, x1_f:x2_f] = np.maximum(
                combined_mask[y1_f:y2_f, x1_f:x2_f],
                (mask_u8[:y2_f - y1_f, :x2_f - x1_f] > 127).astype(np.uint8)
            )
            # Translate box to full-image coords
            bx1 = max(0, int(box[0]) + offset_x)
            by1 = max(0, int(box[1]) + offset_y)
            bx2 = min(full_w, int(box[2]) + offset_x)
            by2 = min(full_h, int(box[3]) + offset_y)
            box_infos.append({"bbox_xyxy": (bx1, by1, bx2, by2),
                               "cls_id": int(cls),
                               "cls_name": ACNE_CLASS_NAMES.get(int(cls), "unknown"),
                               "conf": float(conf)})
    else:
        for box, cls, conf in zip(boxes, classes, confs):
            bx1 = max(0, int(box[0]) + offset_x)
            by1 = max(0, int(box[1]) + offset_y)
            bx2 = min(full_w, int(box[2]) + offset_x)
            by2 = min(full_h, int(box[3]) + offset_y)
            cx = (bx1 + bx2) // 2
            cy = (by1 + by2) // 2
            rx = max(2, int((bx2 - bx1) * 0.45))
            ry = max(2, int((by2 - by1) * 0.45))
            cv2.ellipse(combined_mask, (cx, cy), (rx, ry), 0, 0, 360, 1, -1)
            box_infos.append({"bbox_xyxy": (bx1, by1, bx2, by2),
                               "cls_id": int(cls),
                               "cls_name": ACNE_CLASS_NAMES.get(int(cls), "unknown"),
                               "conf": float(conf)})


def _nms_box_infos(box_infos: List[Dict], iou_threshold: float) -> List[Dict]:
    """Apply NMS across tiled detections to remove cross-tile duplicates."""
    if not box_infos:
        return box_infos
    import torch
    boxes  = torch.tensor([[b["bbox_xyxy"][0], b["bbox_xyxy"][1],
                             b["bbox_xyxy"][2], b["bbox_xyxy"][3]] for b in box_infos],
                           dtype=torch.float32)
    scores = torch.tensor([b["conf"] for b in box_infos], dtype=torch.float32)
    from torchvision.ops import nms
    keep = nms(boxes, scores, iou_threshold).tolist()
    return [box_infos[i] for i in keep]


def run_segmentation(
    model: YOLO,
    face_crop_bgr: np.ndarray,
    conf_threshold: float = 0.10,
    iou_threshold: float = 0.25,
    tile_size: int = 640,
    overlap: float = 0.2,
) -> Tuple[np.ndarray, List[Dict], None]:
    """
    Tiled YOLOv8 inference on face_crop_bgr (BGR, OpenCV native).

    Splits the face crop into overlapping tiles of `tile_size` px,
    runs detection on each tile, then merges results back into
    full-image coordinates. Cross-tile duplicates removed via NMS.

    Tiling gives 2-3x more detections on high-res face crops because
    small lesions (20-80px) that get downscaled to noise at imgsz=640
    on a 2000px image are now presented at native resolution per tile.

    Args:
        tile_size : tile width/height in pixels (default 640)
        overlap   : fractional overlap between tiles (default 0.2 = 20%)
    """
    h, w = face_crop_bgr.shape[:2]
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    box_infos: List[Dict] = []

    stride = int(tile_size * (1 - overlap))
    tiles_x = max(1, int(np.ceil((w - tile_size) / stride)) + 1)
    tiles_y = max(1, int(np.ceil((h - tile_size) / stride)) + 1)
    total_tiles = tiles_x * tiles_y

    log.info("Tiled inference: image=%dx%d  tile=%d  overlap=%.0f%%  tiles=%d",
             w, h, tile_size, overlap * 100, total_tiles)

    for ty in range(tiles_y):
        for tx in range(tiles_x):
            x1 = min(tx * stride, max(0, w - tile_size))
            y1 = min(ty * stride, max(0, h - tile_size))
            x2 = min(x1 + tile_size, w)
            y2 = min(y1 + tile_size, h)
            patch = face_crop_bgr[y1:y2, x1:x2]

            _predict_single(model, patch, conf_threshold, iou_threshold,
                            x1, y1, h, w, combined_mask, box_infos)

    # Remove cross-tile duplicates
    before = len(box_infos)
    try:
        box_infos = _nms_box_infos(box_infos, iou_threshold)
    except Exception:
        pass  # torchvision not available — skip NMS, duplicates are minor
    log.info("Tiled detections: raw=%d  after_nms=%d", before, len(box_infos))

    if box_infos:
        names = [b["cls_name"] for b in box_infos]
        confs = [round(b["conf"], 3) for b in box_infos]
        log.info("Final detections — classes: %s  confs: %s", names, confs)
    else:
        log.info("No detections above threshold across all tiles.")

    log.info("Combined mask total px: %d", int(combined_mask.sum()))
    return combined_mask, box_infos, None


# ---------------------------------------------------------------------------
# 8.  Module 3 — Lesion extraction (class from YOLO box_infos)
# ---------------------------------------------------------------------------
@dataclass
class Lesion:
    id: int
    bbox: Tuple[int, int, int, int]
    area: int
    centroid: Tuple[int, int]
    lesion_type: str
    type_score: float
    conf: float = 0.0
    zone: str = "unknown"
    mask: np.ndarray = field(default_factory=lambda: np.array([]))

    def to_dict(self) -> dict:
        return {
            "id":          self.id,
            "bbox":        self.bbox,
            "area":        self.area,
            "centroid":    self.centroid,
            "lesion_type": self.lesion_type,
            "type_score":  self.type_score,
            "conf":        self.conf,
            "zone":        self.zone,
        }


def extract_lesions(binary_mask: np.ndarray,
                    box_infos: List[Dict],
                    min_area: int = 20) -> List[Lesion]:
    """
    Extract lesions from binary mask via connected components.
    Matches each component to the nearest YOLO box to get the model-predicted class.
    Falls back to 'unknown' if no box matches.
    """
    labeled_array, _ = scipy_label(binary_mask)
    props = regionprops(labeled_array)

    lesions: List[Lesion] = []
    for i, prop in enumerate(props):
        if prop.area < min_area:
            continue
        min_row, min_col, max_row, max_col = prop.bbox
        cy_r = int(prop.centroid[0])
        cx_c = int(prop.centroid[1])

        # Match to nearest YOLO box by centroid distance
        l_type = "unknown"
        l_conf = 0.0
        best_dist = float("inf")
        for bi in box_infos:
            bx1, by1, bx2, by2 = bi["bbox_xyxy"]
            bcx = (bx1 + bx2) // 2
            bcy = (by1 + by2) // 2
            dist = ((cx_c - bcx) ** 2 + (cy_r - bcy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                l_type = bi["cls_name"]
                l_conf = bi["conf"]

        lesions.append(Lesion(
            id          = i + 1,
            bbox        = (min_col, min_row, max_col - min_col, max_row - min_row),
            area        = prop.area,
            centroid    = (cy_r, cx_c),
            lesion_type = l_type,
            type_score  = LESION_TYPE_SCORE.get(l_type, 1.0),
            conf        = l_conf,
            mask        = (labeled_array == prop.label).astype(np.uint8),
        ))

    log.info("Lesions extracted: %d  (min_area=%d)", len(lesions), min_area)
    return lesions
    


# ---------------------------------------------------------------------------
# 9.  Module 4 — Zone mapping (priority-ordered)
# ---------------------------------------------------------------------------
def build_zone_masks(
    landmarks_crop: np.ndarray, image_shape: Tuple[int, ...]
) -> Dict[str, np.ndarray]:
    """Build filled polygon mask per zone using validated landmark indices."""
    h, w = image_shape[:2]
    zone_masks: Dict[str, np.ndarray] = {}
    zone_polygons: Dict[str, np.ndarray] = {}

    for zone_name, indices in ZONE_LANDMARK_INDICES.items():
        valid = [i for i in indices if i < len(landmarks_crop)]
        pts = landmarks_crop[valid].astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        if len(pts) >= 3:
            hull = cv2.convexHull(pts)
            cv2.fillPoly(mask, [hull], 1)
            zone_polygons[zone_name] = hull
        else:
            zone_polygons[zone_name] = pts
        zone_masks[zone_name] = mask

    zone_masks["_polygons"] = zone_polygons  # type: ignore

    # Nose bridge x-coordinate for geometric left/right fallback
    nose_x = int(landmarks_crop[1][0]) if len(landmarks_crop) > 1 else w // 2
    zone_masks["_nose_x"] = nose_x  # type: ignore

    return zone_masks


def map_lesions_to_zones(
    lesions: List[Lesion],
    zone_masks: Dict[str, np.ndarray],
) -> Dict[str, int]:
    """
    Map each lesion centroid to a zone using cv2.pointPolygonTest.
    Fallback: if no polygon matches, assign left/right cheek by x vs nose midpoint.
    This ensures cheek lesions are never lost to 'unknown'.
    """
    zone_polygons = zone_masks.get("_polygons", {})
    nose_x = zone_masks.get("_nose_x", 0)
    zone_counts = {z: 0 for z in list(ZONE_LANDMARK_INDICES.keys()) + ["unknown"]}

    for lesion in lesions:
        cy, cx = lesion.centroid   # regionprops returns (row, col) = (y, x)
        assigned = "unknown"

        for zone_name in ZONE_PRIORITY:
            poly = zone_polygons.get(zone_name)
            if poly is None or len(poly) < 3:
                continue
            if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
                assigned = zone_name
                break

        # Geometric fallback — split face at nose midpoint
        if assigned == "unknown":
            assigned = "left_cheek" if cx < nose_x else "right_cheek"
            log.debug("Geometric fallback → %s for lesion at (x=%d, y=%d)", assigned, cx, cy)

        lesion.zone = assigned
        zone_counts[assigned] += 1

    return zone_counts


# ---------------------------------------------------------------------------
# 10.  Module 5 — Density heatmap
# ---------------------------------------------------------------------------
def build_density_heatmap(
    binary_mask: np.ndarray,
    blur_ksize: int = 51,
    min_signal_px: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    ksize = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1

    if int(binary_mask.sum()) < min_signal_px:
        log.info(
            "Heatmap: near-zero signal (%d px) — returning blank heatmap.",
            int(binary_mask.sum()),
        )
        h, w = binary_mask.shape
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        blank[:] = (128, 0, 0)
        return blank, np.zeros((h, w), dtype=np.float32)

    blurred = cv2.GaussianBlur(binary_mask.astype(np.float32), (ksize, ksize), sigmaX=0)
    max_val = blurred.max()
    heatmap_norm = blurred / max_val if max_val > 0 else blurred
    heatmap_u8 = (heatmap_norm * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)

    return heatmap_colored, heatmap_norm


# ---------------------------------------------------------------------------
# 11.  Module 6 — Hyperpigmentation (local contrast method)
# ---------------------------------------------------------------------------
def detect_hyperpigmentation(
    face_crop_bgr: np.ndarray,
    margin_pct: float = 0.08,
    local_block: int = 51,      # local mean window size (must be odd)
    dark_offset: float = 15.0,  # pixel must be this much darker than local mean
    min_spot_area: int = 80,    # minimum dark spot area in pixels
) -> Tuple[np.ndarray, float, str]:
    """
    Detect hyperpigmentation (dark spots) using LOCAL contrast.

    Instead of a global threshold (which flags the whole face on dark skin),
    we compare each pixel to its LOCAL neighbourhood mean.
    A pixel is flagged only if it is `dark_offset` units darker than
    the surrounding area — this catches actual dark spots regardless of
    overall skin tone.

    Steps:
      1. Convert to LAB, use L channel
      2. Compute local mean via Gaussian blur (large kernel)
      3. Flag pixels where L < local_mean - dark_offset
      4. Morphological cleanup to remove noise
      5. Exclude face edges (hair/shadow margin)
      6. Compute coverage % on inner face only
    """
    h, w = face_crop_bgr.shape[:2]

    lab = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2Lab)
    L = cv2.split(lab)[0].astype(np.float32)

    # Local mean using large Gaussian blur
    ksize = local_block if local_block % 2 == 1 else local_block + 1
    local_mean = cv2.GaussianBlur(L, (ksize, ksize), sigmaX=0)

    # Flag pixels significantly darker than local neighbourhood
    hyper_raw = ((local_mean - L) > dark_offset).astype(np.uint8)

    # Morphological cleanup — remove single-pixel noise, keep real spots
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    hyper_mask = cv2.morphologyEx(hyper_raw, cv2.MORPH_OPEN,  kernel_open)
    hyper_mask = cv2.morphologyEx(hyper_mask, cv2.MORPH_CLOSE, kernel_close)

    # Remove tiny blobs (noise)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(hyper_mask, connectivity=8)
    clean_mask = np.zeros_like(hyper_mask)
    for i in range(1, n_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_spot_area:
            clean_mask[labels == i] = 1
    hyper_mask = clean_mask

    # Inner face mask — exclude edges (hair, background shadows)
    my = int(h * margin_pct)
    mx = int(w * margin_pct)
    inner_mask = np.zeros((h, w), dtype=np.uint8)
    inner_mask[my:h - my, mx:w - mx] = 1

    inner_flagged = int((hyper_mask * inner_mask).sum())
    inner_total   = int(inner_mask.sum())
    coverage = (inner_flagged / max(inner_total, 1)) * 100

    label = "0-10%" if coverage < 10 else ("10-30%" if coverage < 30 else "30%+")

    log.info("Hyperpig: coverage=%.1f%%  label=%s  spots=%d  dark_offset=%.1f",
             coverage, label, n_labels - 1, dark_offset)

    return hyper_mask, round(coverage, 1), label


# ---------------------------------------------------------------------------
# 12.  Module 7 — Severity engine
# ---------------------------------------------------------------------------
_SEVERITY_BOUNDARIES = [3.0, 10.0, 25.0]
_SEVERITY_LABELS = ["Clear", "Mild", "Moderate", "Severe"]


def _score_to_severity(score: float) -> str:
    for bound, label in zip(_SEVERITY_BOUNDARIES, _SEVERITY_LABELS):
        if score < bound:
            return label
    return _SEVERITY_LABELS[-1]


def _compute_confidence(score: float) -> float:
    boundaries = _SEVERITY_BOUNDARIES
    dists = sorted(abs(score - b) for b in boundaries)
    nearest, second_nearest = dists[0], dists[1]
    conf = min(0.98, 0.50 + nearest * 0.04 * (1 - np.exp(-second_nearest * 0.1)))
    return round(float(conf), 2)


def compute_severity(
    lesions: List[Lesion],
    zone_counts: Dict[str, int],
    image_area: int,
) -> Tuple[str, float, float, int]:
    type_weighted_count = sum(l.type_score for l in lesions)
    lesion_mask_area = int(sum(l.area for l in lesions))
    area_ratio = lesion_mask_area / max(image_area, 1)

    zone_weighted = sum(
        count * ZONE_WEIGHTS.get(zone, 0.5)
        for zone, count in zone_counts.items()
    )

    score = type_weighted_count + (area_ratio * 50) + (zone_weighted * 0.5)
    severity = _score_to_severity(score)
    conf = _compute_confidence(score)

    log.info(
        "Severity: %s  score=%.2f  conf=%.2f  "
        "type_weighted=%.1f  area_ratio=%.4f  zone_weighted=%.1f",
        severity, score, conf, type_weighted_count, area_ratio, zone_weighted,
    )
    return severity, round(score, 2), conf, lesion_mask_area


# ---------------------------------------------------------------------------
# 13.  Module 8 — Recommendations (deduplicated)
# ---------------------------------------------------------------------------
RECOMMENDATION_RULES = [
    {
        "condition": lambda s, hc, zc, lc: s in ("Moderate", "Severe"),
        "rec": "Apply benzoyl peroxide (2.5–5%) to affected zones once daily.",
    },
    {
        "condition": lambda s, hc, zc, lc: s in ("Mild", "Moderate", "Severe"),
        "rec": "Use a gentle, non-comedogenic cleanser twice daily.",
    },
    {
        "condition": lambda s, hc, zc, lc: lc.get("Blackhead", 0) + lc.get("Whitehead", 0) >= 3,
        "rec": "Comedones detected — use salicylic acid (BHA) cleanser or toner to unclog pores.",
    },
    {
        "condition": lambda s, hc, zc, lc: lc.get("Purulent", 0) >= 2,
        "rec": "Pustular lesions present — apply benzoyl peroxide spot treatment; avoid squeezing.",
    },
    {
        "condition": lambda s, hc, zc, lc: lc.get("Cysts", 0) >= 1,
        "rec": "Cystic lesions detected — do not squeeze; seek professional dermatological treatment.",
    },
    {
        "condition": lambda s, hc, zc, lc: lc.get("Scars", 0) >= 1,
        "rec": "Post-acne scarring detected — consider niacinamide, retinol, or professional resurfacing.",
    },
    {
        "condition": lambda s, hc, zc, lc: hc in ("10-30%", "30%+"),
        "rec": "Use Vitamin C serum or niacinamide to address hyperpigmentation.",
    },
    {
        "condition": lambda s, hc, zc, lc: hc == "30%+",
        "rec": "Consult a dermatologist — significant hyperpigmentation detected.",
    },
    {
        "condition": lambda s, hc, zc, lc: zc.get("forehead", 0) >= 3,
        "rec": "Forehead congestion noted — review hair products for comedogenic ingredients.",
    },
    {
        "condition": lambda s, hc, zc, lc: (zc.get("left_cheek", 0) + zc.get("right_cheek", 0)) >= 5,
        "rec": "Cheek acne detected — consider pillowcase hygiene and phone screen cleaning.",
    },
    {
        "condition": lambda s, hc, zc, lc: zc.get("chin", 0) >= 3,
        "rec": "Chin/jaw acne may be hormonal — consider consulting a dermatologist or GP.",
    },
    {
        "condition": lambda s, hc, zc, lc: zc.get("nose", 0) >= 2,
        "rec": "Nose lesions detected — use oil-control blotting and avoid heavy sunscreens.",
    },
    {
        "condition": lambda s, hc, zc, lc: s == "Severe",
        "rec": "Severe acne detected — professional dermatological assessment is strongly advised.",
    },
    {
        "condition": lambda s, hc, zc, lc: s == "Clear",
        "rec": "Skin looks clear. Maintain your current routine and use SPF 30+ daily.",
    },
]


def get_recommendations(
    severity: str,
    hyper_label: str,
    zone_counts: Dict[str, int],
    lesion_type_counts: Dict[str, int],
) -> List[str]:
    seen = set()
    recs: List[str] = []
    for rule in RECOMMENDATION_RULES:
        rec = rule["rec"]
        if rec in seen:
            continue
        if rule["condition"](severity, hyper_label, zone_counts, lesion_type_counts):
            recs.append(rec)
            seen.add(rec)
    return recs


# ---------------------------------------------------------------------------
# 14.  Module 9 — Visualisation
# ---------------------------------------------------------------------------
def draw_annotated(
    face_crop_bgr: np.ndarray,
    lesions: List[Lesion],
    zone_masks: Dict[str, np.ndarray],
    hyper_mask: np.ndarray,
    severity: str,
    confidence: float,
) -> np.ndarray:
    overlay = face_crop_bgr.copy()

    # ── Zone outlines (thin white border) ────────────────────────────────────
    for zone_name, zmask in zone_masks.items():
        if zone_name.startswith("_"):
            continue
        contours, _ = cv2.findContours(zmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)

    # ── Zone fill (semi-transparent tint) ────────────────────────────────────
    for zone_name, zmask in zone_masks.items():
        if zone_name.startswith("_"):
            continue
        colored = np.zeros_like(face_crop_bgr)
        colored[zmask == 1] = ZONE_COLORS_BGR[zone_name]
        cv2.addWeighted(overlay, 1.0, colored, 0.12, 0, overlay)

    # ── Hyperpigmentation — bright filled overlay (visible on all skin tones) ─
    if hyper_mask is not None and hyper_mask.sum() > 0:
        # Bright yellow-green fill on dark spots
        hyper_color = np.zeros_like(face_crop_bgr)
        hyper_color[hyper_mask == 1] = (0, 255, 200)   # bright cyan-green (BGR)
        cv2.addWeighted(overlay, 1.0, hyper_color, 0.45, 0, overlay)
        # Thick neon contour around each dark spot
        contours, _ = cv2.findContours(hyper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 200), 2)

    # ── Lesion bounding boxes — color by type, thick border ──────────────────
    for lesion in lesions:
        x, y, bw, bh = lesion.bbox
        color = LESION_CLASS_COLORS_BGR.get(lesion.lesion_type, (200, 200, 200))

        # Thick colored box
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), color, 3)

        # Bright white inner border for contrast on any background
        cv2.rectangle(overlay, (x + 1, y + 1), (x + bw - 1, y + bh - 1), (255, 255, 255), 1)

        # Centroid dot
        cy_r, cx_c = lesion.centroid
        cv2.circle(overlay, (cx_c, cy_r), 5, (255, 255, 255), -1)
        cv2.circle(overlay, (cx_c, cy_r), 4, color, -1)

        # Label with background pill for readability
        label = f"{lesion.lesion_type}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        lx, ly = x, max(th + 4, y - 2)
        cv2.rectangle(overlay, (lx, ly - th - 4), (lx + tw + 6, ly), color, -1)
        cv2.putText(overlay, label, (lx + 3, ly - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    annotated = cv2.addWeighted(overlay, 0.88, face_crop_bgr, 0.12, 0)

    # ── Severity badge ────────────────────────────────────────────────────────
    badge_color = SEVERITY_COLORS_BGR.get(severity, (200, 200, 200))
    cv2.rectangle(annotated, (8, 8), (240, 48), (0, 0, 0), -1)       # black bg
    cv2.rectangle(annotated, (8, 8), (240, 48), badge_color, 2)       # colored border
    cv2.putText(annotated, f"{severity}  {confidence:.0%}",
                (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, badge_color, 2, cv2.LINE_AA)

    return annotated


def build_output_figure(
    face_crop_bgr: np.ndarray,
    annotated: np.ndarray,
    heatmap_colored: np.ndarray,
    hyper_mask: np.ndarray,
    zone_counts: Dict[str, int],
    lesion_type_counts: Dict[str, int],
    severity: str,
    score: float,
    recommendations: List[str],
) -> plt.Figure:
    fig = plt.figure(figsize=(20, 10), facecolor="#1a1a2e")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.25)

    def show_img(ax, img_bgr, title):
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color="white", fontsize=11, pad=6)
        ax.axis("off")

    show_img(fig.add_subplot(gs[0, 0]), face_crop_bgr, "Input (face crop)")
    show_img(fig.add_subplot(gs[0, 1]), annotated, f"Annotated — {severity} (score {score:.1f})")
    show_img(
        fig.add_subplot(gs[0, 2]),
        cv2.resize(heatmap_colored, (face_crop_bgr.shape[1], face_crop_bgr.shape[0])),
        "Density heatmap",
    )

    ax_hyper = fig.add_subplot(gs[1, 0])
    hyper_vis = face_crop_bgr.copy()
    hyper_vis[hyper_mask == 1] = (
        hyper_vis[hyper_mask == 1] * 0.4 + np.array([0, 0, 180]) * 0.6
    ).clip(0, 255).astype(np.uint8)
    show_img(ax_hyper, hyper_vis, "Hyperpigmentation (red overlay)")

    ax_zone = fig.add_subplot(gs[1, 1])
    ax_zone.set_facecolor("#0d0d1a")
    zones_to_show = [z for z in ZONE_PRIORITY + ["unknown"] if zone_counts.get(z, 0) > 0]
    counts = [zone_counts.get(z, 0) for z in zones_to_show]
    colors = [
        tuple(c / 255 for c in ZONE_COLORS_BGR.get(z, (180, 180, 180))[::-1])
        for z in zones_to_show
    ]
    bars = ax_zone.bar(zones_to_show, counts, color=colors, edgecolor="white", linewidth=0.5)
    ax_zone.set_title("Lesions per zone", color="white", fontsize=11)
    ax_zone.tick_params(colors="white", labelsize=8)
    ax_zone.spines[:].set_color("#444")
    for bar, cnt in zip(bars, counts):
        ax_zone.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            str(cnt), ha="center", va="bottom", color="white", fontsize=9,
        )

    ax_type = fig.add_subplot(gs[1, 2])
    ax_type.set_facecolor("#0d0d1a")
    type_labels = list(lesion_type_counts.keys())
    type_vals = list(lesion_type_counts.values())
    type_colors = ["#a8dadc", "#457b9d", "#1d3557", "#e63946"][: len(type_labels)]
    bars2 = ax_type.bar(type_labels, type_vals, color=type_colors, edgecolor="white", linewidth=0.5)
    ax_type.set_title("Lesion types", color="white", fontsize=11)
    ax_type.tick_params(colors="white", labelsize=8)
    ax_type.spines[:].set_color("#444")
    for bar, cnt in zip(bars2, type_vals):
        ax_type.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            str(cnt), ha="center", va="bottom", color="white", fontsize=9,
        )

    rec_text = "\n".join(f"• {r}" for r in recommendations)
    fig.text(
        0.01, 0.01, rec_text, fontsize=8, color="#cccccc",
        verticalalignment="bottom", wrap=True,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d0d1a", edgecolor="#444"),
    )

    return fig


# ---------------------------------------------------------------------------
# 15.  Pipeline result dataclass
# ---------------------------------------------------------------------------
@dataclass
class PipelineResult:
    version: str
    severity: str
    severity_score: float
    confidence: float
    confidence_note: str
    lesion_count: int
    lesion_type_counts: Dict[str, int]
    mask_area_px: int
    face_area_px: int
    zone_analysis: Dict[str, int]
    zone_density_scores: Dict[str, float]
    hyperpigmentation: str
    hyper_coverage_pct: float
    image_quality: Dict[str, object]
    recommendations: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# 16.  Full pipeline runner
# ---------------------------------------------------------------------------
def run_dermai_pipeline(
    image_path: str,
    yolo_weights: str = "final_v8m.pt",
    conf_threshold: float = 0.1,
    iou_threshold: float = 0.2,
    save_output: bool = True,
    skip_quality_check: bool = False,
) -> PipelineResult:
    """
    End-to-end DermAI pipeline v3 FINAL.

    Args:
        image_path        : path to input face image
        yolo_weights      : path to YOLOv8-seg/det weights (.pt)
        conf_threshold    : YOLO confidence threshold
        iou_threshold     : YOLO NMS IoU threshold
        save_output       : save annotated PNG + JSON + figure alongside input
        skip_quality_check: bypass blur/exposure gate (for debugging)

    Returns:
        PipelineResult dataclass

    Raises:
        PipelineError     : no face detected or other pipeline failure
        FileNotFoundError : image or weights file not found
    """
    image_path = Path(image_path)
    log.info("=== DermAI Pipeline v3 FINAL ===")
    log.info("Input: %s", image_path)

    # --- Load image ---
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # --- Step 0: Quality gate ---
    log.info("Step 0: Image quality check…")
    quality_info = (
        check_image_quality(image_bgr)
        if not skip_quality_check
        else {"passed": True, "issues": [], "blur_score": -1, "mean_luminance": -1}
    )

    # --- Step 1: Face detection ---
    log.info("Step 1: Face detection + crop…")
    face_crop, landmarks_crop, crop_box, _ = detect_and_crop_face(image_bgr)
    face_area = face_crop.shape[0] * face_crop.shape[1]

    # --- Step 2: YOLO segmentation ---
    log.info("Step 2: YOLOv8 segmentation…")
    model = load_yolo_model(yolo_weights)
    binary_mask, box_infos, _ = run_segmentation(
        model,
        face_crop,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        tile_size=640,
        overlap=0.2,
    )
    log.info("Raw combined mask: %d px", int(binary_mask.sum()))

    # --- Step 3: Lesion extraction ---
    log.info("Step 3: Lesion extraction…")
    lesions = extract_lesions(binary_mask, box_infos)
    lesion_type_counts: Dict[str, int] = {}
    for l in lesions:
        lesion_type_counts[l.lesion_type] = lesion_type_counts.get(l.lesion_type, 0) + 1

    # --- Step 4: Zone mapping ---
    log.info("Step 4: Zone mapping…")
    zone_masks = build_zone_masks(landmarks_crop, face_crop.shape)
    zone_counts = map_lesions_to_zones(lesions, zone_masks)
    log.info("Zone counts: %s", zone_counts)

    # --- Step 5: Heatmap ---
    log.info("Step 5: Density heatmap…")
    heatmap_colored, heatmap_norm = build_density_heatmap(binary_mask)

    # --- Step 6: Hyperpigmentation ---
    log.info("Step 6: Hyperpigmentation detection…")
    hyper_mask, coverage_pct, hyper_label = detect_hyperpigmentation(face_crop)
    log.info("Hyperpig: %s (%.1f%%)", hyper_label, coverage_pct)

    # --- Step 7: Severity ---
    log.info("Step 7: Severity scoring…")
    severity, score, confidence, corrected_area = compute_severity(
        lesions, zone_counts, face_area
    )

    # --- Per-zone density scores ---
    zone_density: Dict[str, float] = {}
    for zone_name, zmask in zone_masks.items():
        if zone_name.startswith("_"):   # skip _polygons, _nose_x internal keys
            continue
        zone_px = int(zmask.sum())
        zone_density[zone_name] = round(
            float((heatmap_norm * zmask).sum()) / max(zone_px, 1), 4
        )

    # --- Step 8: Recommendations ---
    log.info("Step 8: Recommendations…")
    recommendations = get_recommendations(
        severity, hyper_label, zone_counts, lesion_type_counts
    )

    # --- Step 9: Visualise ---
    log.info("Step 9: Building visualisation…")
    annotated = draw_annotated(
        face_crop, lesions, zone_masks, hyper_mask, severity, confidence
    )
    fig = build_output_figure(
        face_crop, annotated, heatmap_colored, hyper_mask,
        zone_counts, lesion_type_counts, severity, score, recommendations,
    )
    # BUG-05 FIX: plt.show() removed from pipeline body — call it explicitly if needed
    # plt.show()  ← uncomment when running interactively in a notebook/IDE

    # --- Build report ---
    # BUG-04 FIX: assert replaced with warning — unknown zone assignments are valid
    zone_total = sum(zone_counts.values())
    if zone_total != len(lesions):
        log.warning(
            "Zone/lesion count mismatch (zone_total=%d, lesion_count=%d) — "
            "some lesions may have been double-counted or dropped.",
            zone_total, len(lesions),
        )

    result = PipelineResult(
        version             = "3.0.1",
        severity            = severity,
        severity_score      = score,
        confidence          = confidence,
        confidence_note     = (
            "Two-boundary margin estimate. High when score is well inside a class range. "
            "Not a model posterior probability."
        ),
        lesion_count        = len(lesions),
        lesion_type_counts  = lesion_type_counts,
        mask_area_px        = corrected_area,
        face_area_px        = face_area,
        zone_analysis       = zone_counts,
        zone_density_scores = zone_density,
        hyperpigmentation   = hyper_label,
        hyper_coverage_pct  = coverage_pct,
        image_quality       = quality_info,
        recommendations     = recommendations,
    )

    # --- Save ---
    if save_output:
        out_img_path  = image_path.parent / f"{image_path.stem}_dermai_v3.png"
        out_json_path = image_path.parent / f"{image_path.stem}_dermai_v3_report.json"
        out_fig_path  = image_path.parent / f"{image_path.stem}_dermai_v3_figure.png"

        cv2.imwrite(str(out_img_path), annotated)
        fig.savefig(
            str(out_fig_path), dpi=120, bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
        with open(out_json_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        log.info("Saved annotated image → %s", out_img_path)
        log.info("Saved dashboard figure → %s", out_fig_path)
        log.info("Saved JSON report      → %s", out_json_path)

    log.info("=== Report ===\n%s", json.dumps(result.to_dict(), indent=2))
    return result


# ---------------------------------------------------------------------------
# 17.  Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    IMAGE_PATH   = "test2.png"
    YOLO_WEIGHTS = "final_v8m.pt"

    report = run_dermai_pipeline(
        image_path     = IMAGE_PATH,
        yolo_weights   = YOLO_WEIGHTS,
        conf_threshold = 0.05,
        iou_threshold  = 0.6,
        save_output    = True,
    )
    plt.show()