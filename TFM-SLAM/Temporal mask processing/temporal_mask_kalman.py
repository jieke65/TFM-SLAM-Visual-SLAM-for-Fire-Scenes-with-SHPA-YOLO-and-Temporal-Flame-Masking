import cv2
import numpy as np


def mask_to_bbox(mask: np.ndarray):
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    return cv2.boundingRect(points)


def bbox_to_measurement(bbox) -> np.ndarray:
    x, y, width, height = bbox
    return np.array(
        [[x + width / 2.0], [y + height / 2.0], [float(width)], [float(height)]],
        dtype=np.float32,
    )


def measurement_to_bbox(measurement: np.ndarray, image_shape):
    image_height, image_width = image_shape[:2]
    center_x, center_y, width, height = measurement.flatten()[:4]
    width = max(2.0, min(float(width), image_width))
    height = max(2.0, min(float(height), image_height))
    x = int(round(center_x - width / 2.0))
    y = int(round(center_y - height / 2.0))
    x = max(0, min(x, image_width - 1))
    y = max(0, min(y, image_height - 1))
    width = int(round(min(width, image_width - x)))
    height = int(round(min(height, image_height - y)))
    return x, y, max(1, width), max(1, height)


def bbox_iou(first_bbox, second_bbox) -> float:
    if first_bbox is None or second_bbox is None:
        return 0.0
    first_x, first_y, first_width, first_height = first_bbox
    second_x, second_y, second_width, second_height = second_bbox
    intersection_x1 = max(first_x, second_x)
    intersection_y1 = max(first_y, second_y)
    intersection_x2 = min(first_x + first_width, second_x + second_width)
    intersection_y2 = min(first_y + first_height, second_y + second_height)
    intersection_width = max(0, intersection_x2 - intersection_x1)
    intersection_height = max(0, intersection_y2 - intersection_y1)
    intersection = intersection_width * intersection_height
    union = first_width * first_height + second_width * second_height - intersection
    return float(intersection / union) if union > 0 else 0.0


def warp_mask_to_bbox(mask: np.ndarray, source_bbox, target_bbox, image_shape) -> np.ndarray:
    source_x, source_y, source_width, source_height = source_bbox
    target_x, target_y, target_width, target_height = target_bbox
    image_height, image_width = image_shape[:2]

    source_x2 = min(source_x + source_width, image_width)
    source_y2 = min(source_y + source_height, image_height)
    if source_x >= source_x2 or source_y >= source_y2 or target_width <= 0 or target_height <= 0:
        return np.zeros((image_height, image_width), dtype=np.uint8)

    crop = mask[source_y:source_y2, source_x:source_x2]
    if np.count_nonzero(crop) == 0:
        return np.zeros((image_height, image_width), dtype=np.uint8)

    resized = cv2.resize(crop, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
    output = np.zeros((image_height, image_width), dtype=np.uint8)
    target_x2 = min(target_x + target_width, image_width)
    target_y2 = min(target_y + target_height, image_height)
    output[target_y:target_y2, target_x:target_x2] = resized[
        : target_y2 - target_y,
        : target_x2 - target_x,
    ]
    return output


class TemporalMaskKalmanTracker:
    """Track one flame mask with fixed or reliability-adaptive Q and R."""

    def __init__(
        self,
        process_noise=1e-2,
        measurement_noise=8e-2,
        max_missed_frames=3,
        mode="adaptive",
        postprocess_fn=None,
        reliability_gate=0.20,
    ):
        if mode not in {"fixed", "adaptive_q", "adaptive_r", "adaptive"}:
            raise ValueError("mode must be 'fixed', 'adaptive_q', 'adaptive_r', or 'adaptive'")

        self.mode = mode
        self.max_missed_frames = max_missed_frames
        self.postprocess_fn = postprocess_fn
        self.reliability_gate = reliability_gate
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        self.base_process_noise = np.eye(8, dtype=np.float32) * float(process_noise)
        self.base_measurement_noise = np.eye(4, dtype=np.float32) * float(measurement_noise)
        self.kf.processNoiseCov = self.base_process_noise.copy()
        self.kf.measurementNoiseCov = self.base_measurement_noise.copy()
        self.kf.errorCovPost = np.eye(8, dtype=np.float32)

        self.initialized = False
        self.missed = 0
        self.last_reliable_mask = None
        self.last_reliable_bbox = None
        self.previous_confidence = 1.0
        self.previous_iou = 1.0
        self.previous_nis = 0.0

    def _initialize(self, bbox):
        measurement = bbox_to_measurement(bbox)
        self.kf.statePost = np.vstack([measurement, np.zeros((4, 1), dtype=np.float32)])
        self.kf.errorCovPost = np.eye(8, dtype=np.float32)
        self.initialized = True
        self.missed = 0

    def _set_process_noise(self) -> float:
        if self.mode not in {"adaptive_q", "adaptive"}:
            scale = 1.0
        else:
            iou_term = 0.75 * self.previous_confidence * (1.0 - self.previous_iou)
            nis_term = 0.10 * self.previous_confidence * max(self.previous_nis / 9.49 - 1.0, 0.0)
            missed_term = 0.25 * self.missed
            scale = float(np.clip(1.0 + iou_term + nis_term + missed_term, 1.0, 8.0))
        self.kf.processNoiseCov = self.base_process_noise * scale
        return scale

    def _set_measurement_noise(self, confidence, overlap, area_change) -> tuple[float, float]:
        confidence = float(np.clip(confidence, 0.01, 1.0))
        mismatch_weight = 1.0 - confidence
        reliability = (
            confidence
            * np.exp(-2.0 * mismatch_weight * (1.0 - overlap))
            * np.exp(-1.5 * mismatch_weight * area_change)
        )
        reliability = float(np.clip(reliability, 0.0, 1.0))
        if self.mode not in {"adaptive_r", "adaptive"}:
            scale = 1.0
        else:
            scale = float(np.clip(np.exp(3.0 * (1.0 - reliability)), 1.0, 20.0))
        self.kf.measurementNoiseCov = self.base_measurement_noise * scale
        return scale, reliability

    def _innovation_nis(self, measurement) -> float:
        innovation = measurement - self.kf.measurementMatrix @ self.kf.statePre
        innovation_covariance = (
            self.kf.measurementMatrix
            @ self.kf.errorCovPre
            @ self.kf.measurementMatrix.T
            + self.kf.measurementNoiseCov
        )
        nis = innovation.T @ np.linalg.pinv(innovation_covariance) @ innovation
        return float(nis.item())

    def update(self, detection_mask: np.ndarray, detection_confidence=None):
        detection_bbox = mask_to_bbox(detection_mask)
        debug_info = {
            "detection_bbox": detection_bbox,
            "kalman_bbox": None,
            "predicted_bbox": None,
            "missed": self.missed,
            "q_scale": 1.0,
            "r_scale": 1.0,
            "reliability": 0.0,
            "iou": 0.0,
            "nis": 0.0,
        }

        if detection_bbox is not None:
            confidence = 1.0 if detection_confidence is None else float(detection_confidence)
            if not self.initialized:
                self._initialize(detection_bbox)
                predicted_bbox = detection_bbox
                overlap = 1.0
                area_change = 0.0
                nis = 0.0
                q_scale = 1.0
                r_scale, reliability = self._set_measurement_noise(confidence, overlap, area_change)
            else:
                q_scale = self._set_process_noise()
                prediction = self.kf.predict()
                predicted_bbox = measurement_to_bbox(prediction, detection_mask.shape)
                overlap = bbox_iou(predicted_bbox, detection_bbox)
                predicted_area = max(predicted_bbox[2] * predicted_bbox[3], 1)
                detection_area = max(detection_bbox[2] * detection_bbox[3], 1)
                area_change = abs(float(np.log(detection_area / predicted_area)))
                r_scale, reliability = self._set_measurement_noise(
                    confidence,
                    overlap,
                    area_change,
                )
                measurement = bbox_to_measurement(detection_bbox)
                nis = self._innovation_nis(measurement)
                if self.mode in {"adaptive_r", "adaptive"} and reliability < self.reliability_gate:
                    self.previous_confidence = float(np.clip(confidence, 0.0, 1.0))
                    self.previous_iou = overlap
                    self.previous_nis = nis
                    self.missed += 1
                    predicted_mask = warp_mask_to_bbox(
                        self.last_reliable_mask,
                        self.last_reliable_bbox,
                        predicted_bbox,
                        detection_mask.shape,
                    )
                    if self.postprocess_fn is not None:
                        predicted_mask = self.postprocess_fn(predicted_mask)
                    debug_info.update(
                        {
                            "kalman_bbox": predicted_bbox,
                            "predicted_bbox": predicted_bbox,
                            "missed": self.missed,
                            "q_scale": q_scale,
                            "r_scale": r_scale,
                            "reliability": reliability,
                            "iou": overlap,
                            "nis": nis,
                        }
                    )
                    return predicted_mask, "rejected", debug_info
                self.kf.correct(measurement)

            self.previous_confidence = float(np.clip(confidence, 0.0, 1.0))
            self.previous_iou = overlap
            self.previous_nis = nis
            self.last_reliable_mask = detection_mask.copy()
            self.last_reliable_bbox = detection_bbox
            self.missed = 0

            debug_info.update(
                {
                    "kalman_bbox": measurement_to_bbox(self.kf.statePost, detection_mask.shape),
                    "predicted_bbox": predicted_bbox,
                    "missed": 0,
                    "q_scale": q_scale,
                    "r_scale": r_scale,
                    "reliability": reliability,
                    "iou": overlap,
                    "nis": nis,
                }
            )
            return detection_mask, "detected", debug_info

        if not self.initialized or self.last_reliable_mask is None or self.last_reliable_bbox is None:
            return detection_mask, "empty", debug_info

        self.missed += 1
        if self.missed > self.max_missed_frames:
            self.initialized = False
            self.last_reliable_mask = None
            self.last_reliable_bbox = None
            debug_info["missed"] = self.missed
            return detection_mask, "lost", debug_info

        q_scale = self._set_process_noise()
        prediction = self.kf.predict()
        predicted_bbox = measurement_to_bbox(prediction, detection_mask.shape)
        predicted_mask = warp_mask_to_bbox(
            self.last_reliable_mask,
            self.last_reliable_bbox,
            predicted_bbox,
            detection_mask.shape,
        )
        if self.postprocess_fn is not None:
            predicted_mask = self.postprocess_fn(predicted_mask)

        debug_info.update(
            {
                "predicted_bbox": predicted_bbox,
                "missed": self.missed,
                "q_scale": q_scale,
                "r_scale": float(self.kf.measurementNoiseCov[0, 0] / self.base_measurement_noise[0, 0]),
                "reliability": self.previous_confidence,
                "iou": self.previous_iou,
                "nis": self.previous_nis,
            }
        )
        return predicted_mask, "predicted", debug_info
