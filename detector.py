import cv2
import numpy as np
from ultralytics import YOLO

class CarColourDetector:
    # COCO class IDs: 0 = person, 2 = car, 5 = bus, 7 = truck
    PERSON_CLASS_ID = 0
    VEHICLE_CLASS_IDS = {2: "car", 5: "bus", 7: "truck"}

    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.35):
        # Downloads weights automatically on first instantiation
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def _is_blue(self, cropped_bgr: np.ndarray) -> bool:
        """
        Evaluates whether a cropped vehicle ROI is predominantly blue using HSV space.
        """
        if cropped_bgr is None or cropped_bgr.size == 0:
            return False

        hsv = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        # Filter out non-colorful pixels (greys, whites, blacks) & dark areas
        color_mask = (s > 40) & (v > 40)
        color_pixels = np.count_nonzero(color_mask)

        if color_pixels == 0:
            return False

        # OpenCV Hue range for blue is roughly 100 to 130 (out of 180)
        blue_mask = (h >= 100) & (h <= 130) & color_mask
        blue_pixels = np.count_nonzero(blue_mask)

        # Ratio of blue pixels against all 'colorful' pixels
        blue_ratio = blue_pixels / float(color_pixels)
        return blue_ratio >= 0.35

    def detect(self, image_path: str):
        """
        Runs detection, classifies vehicle colors, and returns annotated image + counts.
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image at path: {image_path}")

        results = self.model(img, conf=self.conf_threshold)[0]
        annotated_img = img.copy()

        counts = {"blue_cars": 0, "other_cars": 0, "people": 0}

        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # Person Detection
            if cls_id == self.PERSON_CLASS_ID:
                counts["people"] += 1
                # Green rectangle for persons (BGR format)
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_img, "Person", (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Vehicle Detection (Car, Bus, Truck)
            elif cls_id in self.VEHICLE_CLASS_IDS:
                crop = img[y1:y2, x1:x2]
                is_blue = self._is_blue(crop)

                if is_blue:
                    counts["blue_cars"] += 1
                    color = (0, 0, 255)  # Red rectangle for blue cars
                    label = "Blue Vehicle"
                else:
                    counts["other_cars"] += 1
                    color = (255, 0, 0)  # Blue rectangle for non-blue vehicles
                    label = "Other Vehicle"

                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated_img, label, (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return annotated_img, counts