import cv2
import numpy as np
from ultralytics import YOLO


class CarColourDetector:
    """
    Detects vehicles and people using YOLOv8, then classifies each vehicle's
    dominant colour using HSV analysis.  Supports nine colour categories.
    """

    # COCO class IDs: 0 = person, 2 = car, 5 = bus, 7 = truck
    PERSON_CLASS_ID = 0
    VEHICLE_CLASS_IDS = {2: "Car", 5: "Bus", 7: "Truck"}

    # ── Colour definitions ──────────────────────────────────────────────
    #   Each entry: (friendly name, BGR colour for drawing)
    #   Resolved in _classify_colour() via HSV logic.
    COLOUR_PALETTE = {
        "Red":    (60,  60,  220),
        "Orange": (50,  140, 240),
        "Yellow": (30,  220, 250),
        "Green":  (80,  190, 60),
        "Blue":   (210, 150, 50),
        "Purple": (180, 60,  180),
        "White":  (220, 220, 220),
        "Black":  (90,  90,  90),
        "Silver": (170, 170, 170),
    }

    # BGR colour for person bounding boxes
    PERSON_COLOUR = (80, 230, 120)

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.35):
        """Load (or auto-download) the YOLOv8 model."""
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    # ── Colour classification ───────────────────────────────────────────

    @staticmethod
    def _classify_colour(cropped_bgr: np.ndarray) -> str:
        """
        Classify the dominant colour of a cropped vehicle ROI.

        Uses HSV colour-space analysis.  Achromatic pixels (white, black,
        silver/grey) are handled separately by saturation and value ranges
        before falling through to chromatic hue-based classification.
        """
        if cropped_bgr is None or cropped_bgr.size == 0:
            return "Silver"  # safe fallback for tiny / empty crops

        hsv = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        total_pixels = float(hsv.shape[0] * hsv.shape[1])
        if total_pixels == 0:
            return "Silver"

        # ── Achromatic classification (low saturation) ──────────────
        achromatic_mask = s < 45
        achromatic_count = np.count_nonzero(achromatic_mask)

        if achromatic_count / total_pixels >= 0.50:
            # Majority of pixels are unsaturated → decide by brightness
            mean_v = np.mean(v[achromatic_mask]) if achromatic_count else 0
            if mean_v > 180:
                return "White"
            elif mean_v < 60:
                return "Black"
            else:
                return "Silver"

        # ── Chromatic classification (saturated pixels only) ────────
        colour_mask = (s >= 45) & (v >= 40)
        colour_pixels = np.count_nonzero(colour_mask)
        if colour_pixels == 0:
            return "Silver"

        hue_values = h[colour_mask]

        # Count pixels in each hue range
        hue_bins = {
            "Red":    np.count_nonzero(((hue_values >= 0) & (hue_values <= 10)) |
                                       ((hue_values >= 170) & (hue_values <= 180))),
            "Orange": np.count_nonzero((hue_values > 10) & (hue_values <= 25)),
            "Yellow": np.count_nonzero((hue_values > 25) & (hue_values <= 35)),
            "Green":  np.count_nonzero((hue_values > 35) & (hue_values <= 85)),
            "Blue":   np.count_nonzero((hue_values > 85) & (hue_values <= 130)),
            "Purple": np.count_nonzero((hue_values > 130) & (hue_values < 170)),
        }

        best_colour = max(hue_bins, key=hue_bins.get)
        best_ratio = hue_bins[best_colour] / float(colour_pixels)

        # Require at least 25 % dominance to call it that colour
        if best_ratio >= 0.25:
            return best_colour

        return "Silver"  # inconclusive → neutral fallback

    # ── Main detection entry-points ─────────────────────────────────────

    def detect(self, image_path: str, conf_override: float | None = None):
        """
        Run detection on an image file.

        Returns (annotated_img, counts, details).
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image at path: {image_path}")
        return self.detect_frame(img, conf_override)

    def detect_frame(self, img: np.ndarray, conf_override: float | None = None):
        """
        Run detection on a BGR numpy array (e.g. a webcam frame).

        Returns
        -------
        annotated_img : np.ndarray  (BGR)
        counts : dict
        details : list[dict]
        """
        conf = conf_override if conf_override is not None else self.conf_threshold

        results = self.model(img, conf=conf)[0]
        annotated_img = img.copy()

        # Initialise per-colour counts
        counts: dict[str, int] = {"People": 0}
        for colour_name in self.COLOUR_PALETTE:
            counts[colour_name] = 0

        details: list[dict] = []

        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # ── Person ──────────────────────────────────────────────
            if cls_id == self.PERSON_CLASS_ID:
                counts["People"] += 1
                self._draw_box(annotated_img, (x1, y1, x2, y2),
                               "Person", confidence, self.PERSON_COLOUR)
                details.append({
                    "label": "Person", "colour": None,
                    "confidence": confidence, "bbox": (x1, y1, x2, y2),
                })
                continue

            # ── Vehicle ─────────────────────────────────────────────
            if cls_id not in self.VEHICLE_CLASS_IDS:
                continue

            vehicle_type = self.VEHICLE_CLASS_IDS[cls_id]
            crop = img[y1:y2, x1:x2]
            colour_name = self._classify_colour(crop)

            counts[colour_name] = counts.get(colour_name, 0) + 1

            box_colour = self.COLOUR_PALETTE.get(colour_name, (200, 200, 200))
            label = f"{colour_name} {vehicle_type}"
            self._draw_box(annotated_img, (x1, y1, x2, y2),
                           label, confidence, box_colour)

            details.append({
                "label": label, "colour": colour_name,
                "confidence": confidence, "bbox": (x1, y1, x2, y2),
            })

        return annotated_img, counts, details

    # ── Drawing helpers ─────────────────────────────────────────────────

    @staticmethod
    def _draw_box(img, bbox, label, confidence, colour):
        """Draw a styled bounding box with a label banner."""
        x1, y1, x2, y2 = bbox
        conf_text = f"{label} {confidence * 100:.0f}%"

        # Semi-transparent filled rectangle behind the text
        (tw, th), baseline = cv2.getTextSize(
            conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(img, (x1, max(0, y1 - th - 10)),
                      (x1 + tw + 8, y1), colour, cv2.FILLED)

        # White text on the coloured banner
        cv2.putText(img, conf_text, (x1 + 4, max(th + 4, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Bounding box outline
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)