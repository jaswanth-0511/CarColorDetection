# 🚗 Car Colour Detection & People Counter

A premium desktop application that detects vehicles and people in traffic
images, classifies each vehicle's colour into **9 categories**, and presents
everything in a sleek **dark-themed dashboard** with live statistics.

## ✨ Features

- **9-colour vehicle classification** — Red, Orange, Yellow, Green, Blue,
  Purple, White, Black, Silver
- **Vehicle type differentiation** — Car, Bus, Truck labels
- **Confidence scores** on every bounding box (e.g. `Blue Car 87%`)
- **Person detection** with separate count
- **Dark glassmorphic UI** with coloured stat cards and accent styling
- **Adjustable confidence threshold** via real-time slider
- **Keyboard shortcuts** — `Ctrl+O` open, `Ctrl+D` detect, `Ctrl+S` save
- **Drag & drop** image loading (when TkDnD is installed)
- **Responsive layout** — images scale smoothly with window resize
- **Stats export** — saves a `_stats.txt` summary alongside every result

## How it works

1. **Object detection** — [YOLOv8n](https://docs.ultralytics.com), a compact
   COCO-pretrained model, detects cars, buses, trucks, and people.
2. **Colour classification** — each vehicle's bounding box is cropped and
   analysed in **HSV colour space**:
   - Achromatic pixels (low saturation) → White / Black / Silver by brightness
   - Chromatic pixels → classified into Red, Orange, Yellow, Green, Blue, or
     Purple by hue range, requiring ≥ 25 % dominance
3. **GUI** — built with Tkinter using a custom dark theme. Detection runs on
   a background thread so the window never freezes.

## Setup

```bash
pip install -r requirements.txt
python main.py
```

The first run automatically downloads `yolov8n.pt` (~6 MB) into the project
folder.

## Using the app

1. Click **📁 Open Image** (or `Ctrl+O`) and select a traffic photo.
2. Adjust the **confidence slider** in the sidebar if needed.
3. Click **▶ Detect** (or `Ctrl+D`) to run detection. Coloured bounding
   boxes and live stats appear instantly.
4. Click **💾 Save** (or `Ctrl+S`) to export the annotated image and a
   stats summary text file.

## Files

| File | Purpose |
|---|---|
| `main.py` | Dark-themed Tkinter GUI — dashboard, preview panels, controls |
| `detector.py` | YOLOv8 detection + 9-colour HSV classification engine |
| `requirements.txt` | Python dependencies (minimal) |
| `yolov8n.pt` | Pretrained model weights (auto-downloaded, not in git) |

## Notes

- "Vehicle" count includes cars, buses, and trucks (COCO taxonomy). Restrict
  to strictly `car` by editing `VEHICLE_CLASS_IDS` in `detector.py`.
- The confidence threshold defaults to **0.35** and can be adjusted via the
  sidebar slider between 10 % and 90 %.
- The `_classify_colour` method uses majority-vote HSV analysis with
  achromatic fallback — reliable across varying lighting conditions.