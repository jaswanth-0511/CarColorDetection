# Car Colour Detection & People Counter

A desktop GUI application that detects cars in a traffic image, classifies
each one as **blue** or **not blue**, counts people, and displays everything
with colour-coded bounding boxes.

## What it does

- Detects cars (and buses/trucks) and people in an uploaded image
- Classifies each car as **blue** or **other colour**
- Draws a **red** rectangle around blue cars
- Draws a **blue** rectangle around all other cars
- Draws a **green** rectangle around each detected person
- Shows live counts: total cars, blue cars, other cars, people
- Lets you save the annotated result image

## How it works

1. **Object detection** — [YOLOv8n](https://docs.ultralytics.com), a small
   pretrained model (trained on the COCO dataset), detects cars, buses,
   trucks, and people in the image. The model weights (`yolov8n.pt`, ~6 MB)
   download automatically the first time the app runs.
2. **Colour classification** — each car's bounding box is cropped and
   converted from RGB to **HSV colour space**. HSV separates the actual
   colour (Hue) from brightness/lighting, so a blue car photographed in sun
   or shade is still reliably detected as blue (Hue roughly 100-130).
   Grey/black/white/silver pixels (low saturation) are ignored so they don't
   get miscounted as any colour. If more than 35% of a car's "colourful"
   pixels fall in the blue hue range, it's classified as blue.
3. **GUI** — built with Tkinter. Detection runs on a background thread so
   the window never freezes while the model is working.

## Setup

```bash
pip install -r requirements.txt
python main.py
```

The first run automatically downloads `yolov8n.pt` (~6 MB) into the project
folder.

## Using the app

1. Click **📁 Load Image** and select a traffic photo (jpg/png).
2. Click **▶ Detect** to run the model. The annotated result appears with
   colour-coded boxes and live counts.
3. Click **💾 Save Result** to export the annotated image.

## Files

| File | Purpose |
|---|---|
| `main.py` | Tkinter GUI — image loading, preview, buttons, live stats |
| `detector.py` | Detection + colour-classification logic (works standalone/headless too) |
| `requirements.txt` | Python dependencies |
| `yolov8n.pt` | Pretrained model weights (auto-downloaded, not tracked in git) |

## Notes

- "Car" count includes buses and trucks, since COCO (the dataset YOLOv8n
  was trained on) doesn't have a finer-grained vehicle taxonomy. This can be
  restricted to strictly `car` by editing `CAR_LIKE_CLASS_IDS` in
  `detector.py`.
- Detection confidence threshold is set to 0.35 in `detector.py`
  (`CarColourDetector(conf_threshold=...)`) — raise it to reduce false
  positives, lower it if real cars are being missed.
- Currently classifies blue vs. other only, per the task requirement. The
  `_is_blue` method in `detector.py` could be extended to a full colour
  palette (red/white/black/silver/etc.) by adding more HSV hue ranges.
- Built for single images. The same `detector.detect()` function works
  frame-by-frame, so this could be extended to video/webcam input similarly
  to how the Sign Language Detection project's live tab works.