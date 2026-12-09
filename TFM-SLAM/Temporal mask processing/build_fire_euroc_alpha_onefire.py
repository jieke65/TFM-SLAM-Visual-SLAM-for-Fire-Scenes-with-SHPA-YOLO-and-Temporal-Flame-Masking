import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(r"D:\Program_Files\ultralytics-8.3.182")
EUROC_ROOT = ROOT / "datasets" / "EuRoC" / "MH_01_easy" / "mav0"
LEFT_DIR = EUROC_ROOT / "cam0" / "data"
RIGHT_DIR = EUROC_ROOT / "cam1" / "data"
FIRE_DIR = ROOT / "datasets" / "fire" / "crop"

OUT_ROOT = ROOT / "datasets" / "FireEuRoC_alpha_onefire"

# Keep this modest for fast YOLO fine-tuning and ORB-SLAM3 testing.
MAX_FRAMES = 600
FRAME_STRIDE = 2
TRAIN_RATIO = 0.85
SEED = 42

# EuRoC stereo parameters for MH_01_easy.
FX = 458.654
BASELINE = 0.110074
FIRE_DEPTH_MIN = 2.5
FIRE_DEPTH_MAX = 6.0

# Use one alpha fire per frame. Keep scale moderate so SLAM initialization
# still has enough static ORB features.
FIRE_SCALE_MIN = 0.55
FIRE_SCALE_MAX = 1.15
ALPHA_LABEL_THRES = 20
MIN_CONTOUR_AREA = 30

# Use a smooth trajectory rather than random jumps; this is friendlier for
# later Kalman tracking experiments and closer to a dynamic target sequence.
POS_MARGIN = 35
VELOCITY_X = 2.5
VELOCITY_Y = 1.2
FIRE_SEQUENCE_OFFSET = 0

NEGATIVE_SOURCE_ROOT = ROOT / "datasets" / "fire_datasets"
MAX_NEGATIVE_IMAGES = 300


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def make_dirs() -> None:
    for rel in [
        "slam/cam0",
        "slam/cam1",
        "slam/masks0_gt",
        "slam/masks1_gt",
        "slam/labels0",
        "slam/labels1",
        "yolo/train/images",
        "yolo/train/labels",
        "yolo/val/images",
        "yolo/val/labels",
    ]:
        (OUT_ROOT / rel).mkdir(parents=True, exist_ok=True)


def overlay_png(background, png, x, y):
    h, w = png.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(background.shape[1], x + w)
    y2 = min(background.shape[0], y + h)

    if x1 >= x2 or y1 >= y2:
        return background, None

    png_x1 = x1 - x
    png_y1 = y1 - y
    png_x2 = png_x1 + (x2 - x1)
    png_y2 = png_y1 + (y2 - y1)

    roi = background[y1:y2, x1:x2]
    png_crop = png[png_y1:png_y2, png_x1:png_x2]

    # double-layer alpha: core (alpha>=0.65) boosted for strong texture,
    # edge (0.10<alpha<0.65) preserved for realistic contour
    alpha_raw = png_crop[:, :, 3].astype(np.float32) / 255.0
    alpha_adjusted = alpha_raw.copy()
    core = alpha_raw >= 0.65
    edge = (alpha_raw > 0.10) & (alpha_raw < 0.65)

    # Core: boost to >=0.90 for strong opaque fire centre texture
    alpha_adjusted[core] = np.maximum(alpha_adjusted[core], 0.90)

    # Edge: slight boost to help ORB feature detection at fire boundary
    alpha_adjusted[edge] = np.maximum(alpha_adjusted[edge], 0.25)

    alpha = alpha_adjusted

    for c in range(3):
        blended = alpha * png_crop[:, :, c].astype(np.float32) + (1.0 - alpha) * roi[:, :, c].astype(np.float32)
        roi[:, :, c] = np.clip(blended, 0, 255).astype(np.uint8)

    background[y1:y2, x1:x2] = roi
    return background, {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "alpha": png_crop[:, :, 3]}


def alpha_to_full_mask(alpha: np.ndarray, x_offset: int, y_offset: int, img_w: int, img_h: int) -> np.ndarray:
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    _, binary = cv2.threshold(alpha, ALPHA_LABEL_THRES, 255, cv2.THRESH_BINARY)
    h, w = binary.shape[:2]
    mask[y_offset : y_offset + h, x_offset : x_offset + w] = binary
    return mask


def mask_to_yolo_segments(mask, cls_id=0):
    img_h, img_w = mask.shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []

    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA or len(contour) < 3:
            continue

        epsilon = 0.0015 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(approx) < 3:
            continue

        coords = []
        for x, y in approx:
            coords.append(f"{x / img_w:.6f}")
            coords.append(f"{y / img_h:.6f}")
        lines.append(f"{cls_id} " + " ".join(coords))

    return lines


def write_yolo_sample(image, labels, split, name):
    image_path = OUT_ROOT / "yolo" / split / "images" / name
    label_path = OUT_ROOT / "yolo" / split / "labels" / f"{Path(name).stem}.txt"
    cv2.imwrite(str(image_path), image)
    label_path.write_text("\n".join(labels), encoding="utf-8")


def collect_empty_label_negatives():
    negatives = []
    for split_name in ["train", "val", "test"]:
        image_dir = NEGATIVE_SOURCE_ROOT / split_name / "images"
        label_dir = NEGATIVE_SOURCE_ROOT / split_name / "labels"
        if not image_dir.exists() or not label_dir.exists():
            continue

        for image_path in sorted(image_dir.glob("*.*")):
            if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.exists() and not label_path.read_text(errors="ignore").strip():
                negatives.append(image_path)

    random.shuffle(negatives)
    return negatives[:MAX_NEGATIVE_IMAGES]


def add_negative_samples() -> int:
    count = 0
    negatives = collect_empty_label_negatives()
    train_cut = int(len(negatives) * TRAIN_RATIO)

    for i, image_path in enumerate(negatives):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue

        split = "train" if i < train_cut else "val"
        name = f"neg_{image_path.stem}.png"
        write_yolo_sample(image, [], split, name)
        count += 1

    return count


def read_euroc_pairs():
    left_images = {p.name: p for p in LEFT_DIR.glob("*.png")}
    right_images = {p.name: p for p in RIGHT_DIR.glob("*.png")}
    names = sorted(set(left_images) & set(right_images))
    names = names[::FRAME_STRIDE][:MAX_FRAMES]
    return [(left_images[name], right_images[name]) for name in names]


def main() -> None:
    random.seed(SEED)
    ensure_clean_dir(OUT_ROOT)
    make_dirs()

    fire_images = sorted(FIRE_DIR.glob("*.png"))
    pairs = read_euroc_pairs()
    if not fire_images:
        raise FileNotFoundError(f"No alpha fire PNGs found in {FIRE_DIR}")
    if not pairs:
        raise FileNotFoundError(f"No stereo pairs found in {LEFT_DIR} and {RIGHT_DIR}")

    first = cv2.imread(str(pairs[0][0]), cv2.IMREAD_COLOR)
    img_h, img_w = first.shape[:2]

    pos_x = img_w * 0.62
    pos_y = img_h * 0.48
    vel_x = VELOCITY_X
    vel_y = VELOCITY_Y
    current_scale = 1.0
    current_depth = 4.0

    yolo_positive = 0
    timestamps = []
    train_cut = int(len(pairs) * TRAIN_RATIO)

    for i, (left_path, right_path) in enumerate(pairs):
        left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
        right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
        if left is None or right is None:
            continue

        total_fire = len(fire_images)
        period = total_fire * 2 - 2
        if period < 1:
            period = 1
        t = (i + FIRE_SEQUENCE_OFFSET) % period
        fire_idx = t if t < total_fire else (period - t)

        fire_path = fire_images[fire_idx]
        current_fire = cv2.imread(str(fire_path), cv2.IMREAD_UNCHANGED)
        if current_fire is None or current_fire.ndim != 3 or current_fire.shape[2] != 4:
            continue

        # Keep size/depth stable for a short window, while the flame texture
        # changes every frame in sequence. This simulates flame flow without
        # creating abrupt geometric jumps that would hurt SLAM initialization.
        if i % 20 == 0:
            current_scale = random.uniform(FIRE_SCALE_MIN, FIRE_SCALE_MAX)
            current_depth = random.uniform(FIRE_DEPTH_MIN, FIRE_DEPTH_MAX)

        new_w = max(8, int(current_fire.shape[1] * current_scale))
        new_h = max(8, int(current_fire.shape[0] * current_scale))
        fire_resized = cv2.resize(current_fire, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        max_x = img_w - new_w - POS_MARGIN
        max_y = img_h - new_h - POS_MARGIN
        min_x = POS_MARGIN
        min_y = POS_MARGIN

        pos_x += vel_x
        pos_y += vel_y
        if pos_x < min_x or pos_x > max_x:
            vel_x *= -1
            pos_x = min(max(pos_x, min_x), max_x)
        if pos_y < min_y or pos_y > max_y:
            vel_y *= -1
            pos_y = min(max(pos_y, min_y), max_y)

        left_x = int(pos_x)
        left_y = int(pos_y)
        disparity = int(FX * BASELINE / current_depth)
        right_x = left_x - disparity
        right_y = left_y

        left, left_info = overlay_png(left, fire_resized, left_x, left_y)
        right, right_info = overlay_png(right, fire_resized, right_x, right_y)
        if left_info is None or right_info is None:
            continue

        mask_left = alpha_to_full_mask(left_info["alpha"], left_info["x1"], left_info["y1"], img_w, img_h)
        mask_right = alpha_to_full_mask(right_info["alpha"], right_info["x1"], right_info["y1"], img_w, img_h)
        labels_left = mask_to_yolo_segments(mask_left)
        labels_right = mask_to_yolo_segments(mask_right)

        if not labels_left or not labels_right:
            continue

        name = left_path.name
        stem = left_path.stem
        cv2.imwrite(str(OUT_ROOT / "slam" / "cam0" / name), left)
        cv2.imwrite(str(OUT_ROOT / "slam" / "cam1" / name), right)
        cv2.imwrite(str(OUT_ROOT / "slam" / "masks0_gt" / name), mask_left)
        cv2.imwrite(str(OUT_ROOT / "slam" / "masks1_gt" / name), mask_right)
        (OUT_ROOT / "slam" / "labels0" / f"{stem}.txt").write_text("\n".join(labels_left), encoding="utf-8")
        (OUT_ROOT / "slam" / "labels1" / f"{stem}.txt").write_text("\n".join(labels_right), encoding="utf-8")

        split = "train" if i < train_cut else "val"
        write_yolo_sample(left, labels_left, split, f"cam0_{name}")
        write_yolo_sample(right, labels_right, split, f"cam1_{name}")
        yolo_positive += 2
        timestamps.append(name)

    neg_count = add_negative_samples()

    with (OUT_ROOT / "slam" / "timestamps.txt").open("w", encoding="utf-8") as f:
        for name in timestamps:
            f.write(f"{Path(name).stem}\n")

    with (OUT_ROOT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        writer.writerow(["output_root", str(OUT_ROOT)])
        writer.writerow(["stereo_frames", len(timestamps)])
        writer.writerow(["yolo_positive_images", yolo_positive])
        writer.writerow(["negative_images", neg_count])
        writer.writerow(["seed", SEED])
        writer.writerow(["frame_stride", FRAME_STRIDE])
        writer.writerow(["max_frames", MAX_FRAMES])
        writer.writerow(["fire_sequence", "back_and_forth"])
        writer.writerow(["fire_sequence_offset", FIRE_SEQUENCE_OFFSET])

    print(f"Output: {OUT_ROOT}")
    print(f"Stereo frames: {len(timestamps)}")
    print(f"YOLO positive images: {yolo_positive}")
    print(f"Negative images: {neg_count}")


if __name__ == "__main__":
    main()

