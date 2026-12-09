from ultralytics import YOLO
import cv2
import os
import numpy as np

from temporal_mask_kalman import TemporalMaskKalmanTracker


# =====================================================
# Config
# =====================================================

MODEL_PATH = r"D:\Program_Files\ultralytics-8.3.182\runs\segment\fire_euroc_alpha_onefire_finetune\weights\best.pt"

# A very low threshold such as 0.05 easily sends background false positives
# into ORB-SLAM3. Start from 0.30 and tune on the validation/SLAM sequence.
CONF_THRES = 0.30
MASK_THRES = 0.50
IMGSZ = 1280
USE_GRAYSCALE_INPUT = False

# Remove tiny isolated predictions, then slightly expand the mask so ORB
# keypoints on the flame boundary are also removed.
MIN_MASK_AREA = 80
MAX_MASK_AREA_RATIO = 0.08
MIN_COMPONENT_AREA = 50
MORPH_KERNEL_SIZE = 5
DILATE_ITERATIONS = 0

# Temporal stabilization. Kalman predicts the flame bbox; when YOLO misses a
# short interval, the last reliable mask is shifted/scaled to the predicted box.
USE_KALMAN = True
KALMAN_MODE = "adaptive_r"  # fixed, adaptive_q, adaptive_r, or adaptive
MAX_MISSED_FRAMES = 3
KALMAN_PROCESS_NOISE = 1e-2#过程噪声 Q 的系数
KALMAN_MEASUREMENT_NOISE = 8e-2#观测噪声 R 的系数
VIS_DEBUG_BBOX = True


# =====================================================
# Model
# =====================================================

model = YOLO(MODEL_PATH)


# =====================================================
# Input / output
# =====================================================

input_dirs = {
    "cam0": r"D:\Program_Files\ultralytics-8.3.182\datasets\FireEuRoC\0_1",
    "cam1": r"D:\Program_Files\ultralytics-8.3.182\datasets\FireEuRoC\1_1",
}

output_dirs = {
    "cam0": r"D:\Program_Files\ultralytics-8.3.182\datasets\FireEuRoC\masks0_1",
    "cam1": r"D:\Program_Files\ultralytics-8.3.182\datasets\FireEuRoC\masks1_1",
}

raw_output_dirs = {
    "cam0": r"D:\Program_Files\ultralytics-8.3.182\datasets\FireEuRoC\raw_masks0_1",
    "cam1": r"D:\Program_Files\ultralytics-8.3.182\datasets\FireEuRoC\raw_masks1_1",
}

vis_dirs = {
    "cam0": r"D:\Program_Files\ultralytics-8.3.182\datasets\FireEuRoC\vis0_1",
    "cam1": r"D:\Program_Files\ultralytics-8.3.182\datasets\FireEuRoC\vis1_1",
}


# Keep both names to tolerate different dataset yaml orders/names.
dynamic_classes = {"flame", "fire"}


def mask_to_bbox(mask: np.ndarray):
    """Return bbox as (x, y, w, h), or None when mask is empty."""
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    return cv2.boundingRect(points)


def draw_bbox(image: np.ndarray, bbox, color, label: str):
    if bbox is None:
        return
    x, y, w, h = bbox
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    cv2.putText(
        image,
        label,
        (x, max(18, y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Keep connected mask components whose area is large enough."""
    if min_area <= 0 or np.count_nonzero(mask) == 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)

    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned[labels == label_id] = 255

    return cleaned


def postprocess_mask(mask: np.ndarray) -> np.ndarray:
    """Denoise and expand the flame mask before sending it to SLAM."""
    mask_area = np.count_nonzero(mask)
    image_area = mask.shape[0] * mask.shape[1]

    if mask_area < MIN_MASK_AREA:
        return np.zeros_like(mask)

    if mask_area / image_area > MAX_MASK_AREA_RATIO:
        return np.zeros_like(mask)

    mask = remove_small_components(mask, MIN_COMPONENT_AREA)
    if np.count_nonzero(mask) == 0:
        return mask

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if DILATE_ITERATIONS > 0:
        mask = cv2.dilate(mask, kernel, iterations=DILATE_ITERATIONS)

    return mask


# =====================================================
# Main
# =====================================================

for cam_name in input_dirs:
    input_dir = input_dirs[cam_name]
    output_dir = output_dirs[cam_name]
    raw_output_dir = raw_output_dirs[cam_name]
    vis_dir = vis_dirs[cam_name]

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(raw_output_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    tracker = TemporalMaskKalmanTracker(
        process_noise=KALMAN_PROCESS_NOISE,
        measurement_noise=KALMAN_MEASUREMENT_NOISE,
        max_missed_frames=MAX_MISSED_FRAMES,
        mode=KALMAN_MODE,
        postprocess_fn=postprocess_mask,
    )

    print("\n========================")
    print(f"Start processing {cam_name}")
    print("========================\n")

    for img_name in sorted(os.listdir(input_dir)):
        if not img_name.lower().endswith(".png"):
            continue

        img_path = os.path.join(input_dir, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"Skip unreadable image: {img_path}")
            continue

        height, width = img.shape[:2]
        infer_img = img
        if USE_GRAYSCALE_INPUT:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            infer_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        results = model(
            infer_img,
            conf=CONF_THRES,
            imgsz=IMGSZ,
            retina_masks=True,
            verbose=False,
        )

        result = results[0]
        raw_mask = np.zeros((height, width), dtype=np.uint8)
        detect_num = 0
        max_dynamic_confidence = None

        print(f"\n{cam_name}: {img_name}")

        if len(result.boxes) > 0:
            classes = result.boxes.cls.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            for cls_id, conf in zip(classes, confs):
                class_name = model.names[int(cls_id)]
                print(f"  {class_name:<10} conf={conf:.3f}")
        else:
            print("  No detection")

        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()

            for i, cls_id in enumerate(classes):
                class_name = model.names[int(cls_id)]
                if class_name not in dynamic_classes:
                    continue

                mask = (masks[i] > MASK_THRES).astype(np.uint8) * 255

                if mask.shape != (height, width):
                    mask = cv2.resize(
                        mask,
                        (width, height),
                        interpolation=cv2.INTER_NEAREST,
                    )

                mask = postprocess_mask(mask)
                if np.count_nonzero(mask) == 0:
                    continue

                detect_num += 1
                raw_mask = cv2.bitwise_or(raw_mask, mask)
                confidence = float(confidences[i])
                max_dynamic_confidence = (
                    confidence
                    if max_dynamic_confidence is None
                    else max(max_dynamic_confidence, confidence)
                )

        if USE_KALMAN:
            final_mask, track_state, kalman_debug = tracker.update(
                raw_mask,
                detection_confidence=max_dynamic_confidence,
            )
        else:
            final_mask, track_state = raw_mask, "disabled"
            kalman_debug = {
                "detection_bbox": mask_to_bbox(raw_mask),
                "kalman_bbox": None,
                "predicted_bbox": None,
                "missed": 0,
            }

        cv2.imwrite(os.path.join(raw_output_dir, img_name), raw_mask)
        pixel_num = np.count_nonzero(final_mask)
        print(f"  fire_pixels={pixel_num}")

        mask_path = os.path.join(output_dir, img_name)
        cv2.imwrite(mask_path, final_mask)

        vis = img.copy()
        vis[final_mask > 0] = (
            0.5 * vis[final_mask > 0] + 0.5 * np.array([0, 0, 255])
        ).astype(np.uint8)

        if VIS_DEBUG_BBOX:
            draw_bbox(vis, kalman_debug["detection_bbox"], (0, 255, 0), "YOLO mask bbox")
            draw_bbox(vis, kalman_debug["kalman_bbox"], (0, 255, 255), "Kalman corrected")
            draw_bbox(vis, kalman_debug["predicted_bbox"], (255, 0, 0), "Kalman predicted")
            cv2.putText(
                vis,
                f"state={track_state} missed={kalman_debug['missed']}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                f"Qx={kalman_debug.get('q_scale', 1.0):.2f} Rx={kalman_debug.get('r_scale', 1.0):.2f} "
                f"rho={kalman_debug.get('reliability', 0.0):.2f}",
                (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        vis_path = os.path.join(vis_dir, img_name)
        cv2.imwrite(vis_path, vis)

        print(f"  detections={detect_num}")
        print(f"  kalman={track_state}")
        print(f"  yolo_bbox={kalman_debug['detection_bbox']}")
        print(f"  kalman_bbox={kalman_debug['kalman_bbox']}")
        print(f"  predicted_bbox={kalman_debug['predicted_bbox']}")

print("\nAll done")
