"""
Car Colour Detection & People Counter — Premium Dark-Themed GUI
================================================================
A polished desktop application built with Tkinter that detects vehicles and
people in images OR live webcam feed, classifies each vehicle's colour, and
presents results in a sleek dark dashboard.

Features:
  • Dark glassmorphic theme with accent-coloured stat cards
  • 9-colour vehicle classification with confidence scores
  • **Live webcam detection** with real-time bounding boxes
  • Static image detection with side-by-side preview
  • Adjustable confidence threshold slider
  • Keyboard shortcuts: Ctrl+O (open), Ctrl+D (detect), Ctrl+S (save), Ctrl+L (live)
  • Drag-and-drop image loading (via TkDnD when available)
  • Responsive layout
"""

import os
import time
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk

from detector import CarColourDetector

# ── Colour / theme constants ────────────────────────────────────────────
BG_DARK       = "#0f1117"
BG_PANEL      = "#1a1d27"
BG_CARD       = "#242836"
BG_CARD_HOVER = "#2e3347"
BG_INPUT      = "#2a2e3d"
ACCENT        = "#6c63ff"
ACCENT_HOVER  = "#8b83ff"
TEXT_PRIMARY   = "#e8e8f0"
TEXT_SECONDARY = "#9498a8"
TEXT_DIM       = "#5c6070"
BORDER_SUBTLE  = "#2e3240"
SUCCESS_GREEN  = "#34d399"
WARNING_AMBER  = "#fbbf24"
LIVE_RED       = "#ef4444"
LIVE_RED_DIM   = "#991b1b"

# Mapping of colour names → hex codes for the stat cards
COLOUR_HEX = {
    "Red":    "#dc3c3c",
    "Orange": "#f09030",
    "Yellow": "#f0e040",
    "Green":  "#3cbe50",
    "Blue":   "#3296e6",
    "Purple": "#b450b4",
    "White":  "#dcdcdc",
    "Black":  "#5a5a5a",
    "Silver": "#aaaaaa",
    "People": "#50e696",
}


# ════════════════════════════════════════════════════════════════════════
#  Application
# ════════════════════════════════════════════════════════════════════════
class App(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("🚗  Car Colour Detector")
        self.geometry("1280x780")
        self.minsize(960, 600)
        self.configure(bg=BG_DARK)

        # State
        self.detector = None
        self.current_file = None
        self.annotated_bgr = None
        self.details = []
        self._img_orig_tk = None     # prevent GC
        self._img_res_tk = None
        self._live_photo = None      # prevent GC for live feed

        # Webcam state
        self._cap = None             # cv2.VideoCapture
        self._live_running = False
        self._live_thread = None
        self._fps_time = 0

        # Current mode: "image" or "live"
        self._mode = "image"

        self._build_ui()
        self._bind_shortcuts()

        # Load YOLO model in background
        threading.Thread(target=self._init_detector, daemon=True).start()

        # Clean up webcam on close
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── Model init ──────────────────────────────────────────────────────
    def _init_detector(self):
        self.detector = CarColourDetector()
        self.after(0, lambda: self._set_status("✅ Model loaded — ready!", SUCCESS_GREEN))

    def _on_close(self):
        """Release webcam and destroy the window."""
        self._live_running = False
        if self._cap is not None:
            self._cap.release()
        self.destroy()

    # ── Keyboard shortcuts ──────────────────────────────────────────────
    def _bind_shortcuts(self):
        self.bind_all("<Control-o>", lambda e: self._load_image())
        self.bind_all("<Control-d>", lambda e: self._run_detection())
        self.bind_all("<Control-s>", lambda e: self._save_image())
        self.bind_all("<Control-l>", lambda e: self._toggle_live())

    # ════════════════════════════════════════════════════════════════════
    #  UI Construction
    # ════════════════════════════════════════════════════════════════════
    def _build_ui(self):
        # ── Header bar ──────────────────────────────────────────────
        header = tk.Frame(self, bg=BG_PANEL, height=60)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        tk.Label(
            header, text="🚗  Car Colour Detector",
            bg=BG_PANEL, fg=TEXT_PRIMARY,
            font=("Segoe UI Semibold", 16),
        ).pack(side=tk.LEFT, padx=20, pady=12)

        tk.Label(
            header, text="YOLOv8  ·  HSV Colour Analysis",
            bg=BG_PANEL, fg=TEXT_DIM,
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, padx=6, pady=12)

        # Buttons container (right side of header)
        btn_frame = tk.Frame(header, bg=BG_PANEL)
        btn_frame.pack(side=tk.RIGHT, padx=16, pady=10)

        self.btn_open = self._make_button(btn_frame, "📁  Open Image", ACCENT, self._load_image)
        self.btn_open.pack(side=tk.LEFT, padx=4)

        self.btn_detect = self._make_button(btn_frame, "▶  Detect", "#28a060", self._run_detection)
        self.btn_detect.pack(side=tk.LEFT, padx=4)
        self.btn_detect.configure(state=tk.DISABLED)

        self.btn_live = self._make_button(btn_frame, "📷  Live Webcam", LIVE_RED, self._toggle_live)
        self.btn_live.pack(side=tk.LEFT, padx=4)

        self.btn_save = self._make_button(btn_frame, "💾  Save", "#2870b0", self._save_image)
        self.btn_save.pack(side=tk.LEFT, padx=4)
        self.btn_save.configure(state=tk.DISABLED)

        # Thin accent line under header
        tk.Frame(self, bg=ACCENT, height=2).pack(side=tk.TOP, fill=tk.X)

        # ── Status bar (pack BOTTOM first so it's always visible) ───
        status_bar = tk.Frame(self, bg=BG_PANEL, height=32)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        status_bar.pack_propagate(False)

        self.status_label = tk.Label(
            status_bar, text="⏳ Loading YOLOv8 model…",
            bg=BG_PANEL, fg=TEXT_SECONDARY,
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.status_label.pack(side=tk.LEFT, padx=14, pady=4)

        self.shortcut_label = tk.Label(
            status_bar, text="Ctrl+O Open  ·  Ctrl+D Detect  ·  Ctrl+L Live  ·  Ctrl+S Save",
            bg=BG_PANEL, fg=TEXT_DIM,
            font=("Segoe UI", 9),
            anchor="e",
        )
        self.shortcut_label.pack(side=tk.RIGHT, padx=14, pady=4)

        # Accent line above status bar
        tk.Frame(self, bg=BORDER_SUBTLE, height=1).pack(side=tk.BOTTOM, fill=tk.X)

        # ── Main content area (sidebar + panels) ────────────────────
        content = tk.Frame(self, bg=BG_DARK)
        content.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # ── Left sidebar (stats) ───────────────────────────────────
        self.sidebar = tk.Frame(content, bg=BG_PANEL, width=240)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)

        sidebar_title = tk.Label(
            self.sidebar, text="Detection Stats",
            bg=BG_PANEL, fg=TEXT_PRIMARY,
            font=("Segoe UI Semibold", 13),
            anchor="w",
        )
        sidebar_title.pack(fill=tk.X, padx=16, pady=(18, 4))

        tk.Frame(self.sidebar, bg=BORDER_SUBTLE, height=1).pack(fill=tk.X, padx=16, pady=(0, 8))

        # Stat cards (one per colour + people)
        self.stat_labels: dict[str, tk.Label] = {}
        for name, hex_col in COLOUR_HEX.items():
            self._add_stat_card(name, hex_col)

        # ── FPS indicator (for live mode) ──────────────────────────
        tk.Frame(self.sidebar, bg=BORDER_SUBTLE, height=1).pack(fill=tk.X, padx=16, pady=(10, 4))
        self.fps_label = tk.Label(
            self.sidebar, text="",
            bg=BG_PANEL, fg=WARNING_AMBER,
            font=("Segoe UI Semibold", 11),
            anchor="w",
        )
        self.fps_label.pack(fill=tk.X, padx=16)

        # ── Confidence slider ──────────────────────────────────────
        tk.Frame(self.sidebar, bg=BORDER_SUBTLE, height=1).pack(fill=tk.X, padx=16, pady=(10, 8))
        tk.Label(
            self.sidebar, text="Confidence Threshold",
            bg=BG_PANEL, fg=TEXT_SECONDARY,
            font=("Segoe UI", 10),
            anchor="w",
        ).pack(fill=tk.X, padx=16)

        self.conf_var = tk.DoubleVar(value=0.35)
        self.conf_label = tk.Label(
            self.sidebar, text="35 %",
            bg=BG_PANEL, fg=ACCENT,
            font=("Segoe UI Semibold", 11),
            anchor="w",
        )
        self.conf_label.pack(fill=tk.X, padx=16)

        slider = tk.Scale(
            self.sidebar,
            from_=0.10, to=0.90,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.conf_var,
            command=self._on_slider_change,
            bg=BG_PANEL, fg=TEXT_PRIMARY,
            highlightthickness=0,
            troughcolor=BG_INPUT,
            activebackground=ACCENT,
            sliderrelief=tk.FLAT,
            showvalue=False,
            length=190,
        )
        slider.pack(padx=16, pady=(2, 6))

        # ── Right content area (holds both modes) ──────────────────
        self.right_area = tk.Frame(content, bg=BG_DARK)
        self.right_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # === IMAGE MODE panels =====================================
        self.image_frame = tk.Frame(self.right_area, bg=BG_DARK)

        # Original image panel
        left_wrapper = tk.Frame(self.image_frame, bg=BG_DARK)
        left_wrapper.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        tk.Label(
            left_wrapper, text="ORIGINAL",
            bg=BG_DARK, fg=TEXT_DIM,
            font=("Segoe UI Semibold", 9),
            anchor="w",
        ).pack(fill=tk.X, padx=4, pady=(0, 4))

        self.canvas_orig = tk.Canvas(
            left_wrapper, bg=BG_CARD,
            highlightthickness=1, highlightbackground=BORDER_SUBTLE,
        )
        self.canvas_orig.pack(fill=tk.BOTH, expand=True)
        self._orig_text_id = self.canvas_orig.create_text(
            0, 0, text="Drop or open an image\nCtrl + O",
            fill=TEXT_DIM, font=("Segoe UI", 12), justify="center",
        )
        self.canvas_orig.bind("<Configure>", self._on_orig_resize)

        # Result image panel
        right_wrapper = tk.Frame(self.image_frame, bg=BG_DARK)
        right_wrapper.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        tk.Label(
            right_wrapper, text="DETECTION RESULT",
            bg=BG_DARK, fg=TEXT_DIM,
            font=("Segoe UI Semibold", 9),
            anchor="w",
        ).pack(fill=tk.X, padx=4, pady=(0, 4))

        self.canvas_res = tk.Canvas(
            right_wrapper, bg=BG_CARD,
            highlightthickness=1, highlightbackground=BORDER_SUBTLE,
        )
        self.canvas_res.pack(fill=tk.BOTH, expand=True)
        self._res_text_id = self.canvas_res.create_text(
            0, 0, text="Results will appear here\nCtrl + D to detect",
            fill=TEXT_DIM, font=("Segoe UI", 12), justify="center",
        )
        self.canvas_res.bind("<Configure>", self._on_res_resize)

        # === LIVE MODE panel =======================================
        self.live_frame = tk.Frame(self.right_area, bg=BG_DARK)

        tk.Label(
            self.live_frame, text="LIVE WEBCAM DETECTION",
            bg=BG_DARK, fg=TEXT_DIM,
            font=("Segoe UI Semibold", 9),
            anchor="w",
        ).pack(fill=tk.X, padx=4, pady=(0, 4))

        self.canvas_live = tk.Canvas(
            self.live_frame, bg=BG_CARD,
            highlightthickness=1, highlightbackground=BORDER_SUBTLE,
        )
        self.canvas_live.pack(fill=tk.BOTH, expand=True)
        self._live_text_id = self.canvas_live.create_text(
            0, 0, text="Click 📷 Live Webcam or press Ctrl+L\nto start live detection",
            fill=TEXT_DIM, font=("Segoe UI", 12), justify="center",
        )
        self.canvas_live.bind("<Configure>", self._on_live_resize)

        # ── Recording indicator for live mode ──────────────────────
        self.live_indicator = tk.Label(
            self.live_frame, text="",
            bg=BG_DARK, fg=LIVE_RED,
            font=("Segoe UI Semibold", 10),
            anchor="w",
        )
        self.live_indicator.pack(fill=tk.X, padx=4, pady=(4, 0))

        # Start in IMAGE mode
        self._show_mode("image")

        # Try to setup drag-and-drop (works if TkDnD is installed)
        self._setup_dnd()

    # ── Mode switching ──────────────────────────────────────────────────

    def _show_mode(self, mode):
        """Switch between 'image' and 'live' modes."""
        self._mode = mode
        if mode == "image":
            self.live_frame.pack_forget()
            self.image_frame.pack(fill=tk.BOTH, expand=True)
        else:
            self.image_frame.pack_forget()
            self.live_frame.pack(fill=tk.BOTH, expand=True)

    # ── Helpers ─────────────────────────────────────────────────────────

    def _make_button(self, parent, text, bg_colour, command):
        """Create a styled flat button with hover effect."""
        btn = tk.Label(
            parent, text=text,
            bg=bg_colour, fg="#ffffff",
            font=("Segoe UI Semibold", 10),
            padx=14, pady=5,
            cursor="hand2",
        )
        btn._disabled = False
        btn._base_bg = bg_colour
        btn._command = command

        def _click(e):
            if not btn._disabled:
                btn._command()

        btn.bind("<Button-1>", _click)

        # Hover effects
        def _enter(e):
            if not btn._disabled:
                btn.configure(bg=self._lighten_hex(bg_colour, 30))

        def _leave(e):
            if not btn._disabled:
                btn.configure(bg=btn._base_bg)

        btn.bind("<Enter>", _enter)
        btn.bind("<Leave>", _leave)

        # Monkey-patch configure to intercept state changes
        _orig_configure = btn.configure
        def _patched_configure(**kwargs):
            if "state" in kwargs:
                if kwargs["state"] == tk.DISABLED:
                    btn._disabled = True
                    kwargs.pop("state")
                    kwargs["bg"] = TEXT_DIM
                    kwargs["fg"] = "#888888"
                    kwargs["cursor"] = "arrow"
                elif kwargs["state"] == tk.NORMAL:
                    btn._disabled = False
                    kwargs.pop("state")
                    kwargs["bg"] = btn._base_bg
                    kwargs["fg"] = "#ffffff"
                    kwargs["cursor"] = "hand2"
            _orig_configure(**kwargs)
        btn.configure = _patched_configure
        btn.config = _patched_configure

        return btn

    @staticmethod
    def _lighten_hex(hex_colour, amount):
        """Lighten a hex colour by *amount*."""
        hex_colour = hex_colour.lstrip("#")
        r = min(255, int(hex_colour[0:2], 16) + amount)
        g = min(255, int(hex_colour[2:4], 16) + amount)
        b = min(255, int(hex_colour[4:6], 16) + amount)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _add_stat_card(self, name, hex_colour):
        """Add a coloured stat card to the sidebar."""
        card = tk.Frame(self.sidebar, bg=BG_CARD, padx=12, pady=6)
        card.pack(fill=tk.X, padx=12, pady=3)

        # Colour dot
        dot = tk.Canvas(card, width=12, height=12, bg=BG_CARD,
                        highlightthickness=0)
        dot.pack(side=tk.LEFT, padx=(0, 8))
        dot.create_oval(2, 2, 11, 11, fill=hex_colour, outline="")

        tk.Label(
            card, text=name,
            bg=BG_CARD, fg=TEXT_PRIMARY,
            font=("Segoe UI", 10),
            anchor="w",
        ).pack(side=tk.LEFT)

        count_lbl = tk.Label(
            card, text="0",
            bg=BG_CARD, fg=hex_colour,
            font=("Segoe UI Semibold", 12),
            anchor="e",
        )
        count_lbl.pack(side=tk.RIGHT)

        # Hover effect
        widgets = [card, dot, count_lbl]
        for w in card.winfo_children():
            widgets.append(w)

        def _card_enter(e):
            for w in widgets:
                try:
                    w.configure(bg=BG_CARD_HOVER)
                except tk.TclError:
                    pass

        def _card_leave(e):
            for w in widgets:
                try:
                    w.configure(bg=BG_CARD)
                except tk.TclError:
                    pass

        for w in widgets:
            w.bind("<Enter>", _card_enter)
            w.bind("<Leave>", _card_leave)

        self.stat_labels[name] = count_lbl

    def _center_placeholder(self, canvas, text_id):
        """Keep placeholder text centred when canvas resizes."""
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        canvas.coords(text_id, w // 2, h // 2)

    def _set_status(self, text, colour=TEXT_SECONDARY):
        self.status_label.configure(text=text, fg=colour)

    def _on_slider_change(self, value):
        pct = int(float(value) * 100)
        self.conf_label.configure(text=f"{pct} %")

    # ── Image display ───────────────────────────────────────────────────

    def _display_on_canvas(self, canvas, bgr_img):
        """Fit a BGR image into the canvas, preserving aspect ratio."""
        canvas.delete("img")
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 10 or ch < 10:
            return None

        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        scale = min(cw / iw, ch / ih, 1.0)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        photo = ImageTk.PhotoImage(Image.fromarray(resized))
        canvas.create_image(cw // 2, ch // 2, image=photo, anchor="center", tags="img")
        return photo  # prevent GC

    def _on_orig_resize(self, event):
        """Re-render original image when panel resizes."""
        self._center_placeholder(self.canvas_orig, self._orig_text_id)
        if self.current_file:
            bgr = cv2.imread(self.current_file)
            if bgr is not None:
                self._img_orig_tk = self._display_on_canvas(self.canvas_orig, bgr)

    def _on_res_resize(self, event):
        """Re-render result image when panel resizes."""
        self._center_placeholder(self.canvas_res, self._res_text_id)
        if self.annotated_bgr is not None:
            self._img_res_tk = self._display_on_canvas(self.canvas_res, self.annotated_bgr)

    def _on_live_resize(self, event):
        """Keep live placeholder centred."""
        self._center_placeholder(self.canvas_live, self._live_text_id)

    # ── Drag & drop setup ───────────────────────────────────────────────

    def _setup_dnd(self):
        """Register drag-and-drop if TkDnD is available (fails silently)."""
        try:
            self.tk.eval('package require tkdnd')
            self.tk.call('tkdnd::drop_target', 'register', self.canvas_orig, ('DND_Files',))
            self.canvas_orig.bind('<<Drop>>', self._on_drop)
        except tk.TclError:
            pass  # TkDnD not installed — file dialog still works

    def _on_drop(self, event):
        path = event.data.strip().strip("{}")
        if os.path.isfile(path) and path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            self._stop_live()
            self._open_path(path)

    # ════════════════════════════════════════════════════════════════════
    #  IMAGE MODE — Core actions
    # ════════════════════════════════════════════════════════════════════

    def _load_image(self):
        self._stop_live()
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if path:
            self._open_path(path)

    def _open_path(self, path):
        self._show_mode("image")
        self.current_file = path
        bgr = cv2.imread(path)
        if bgr is None:
            messagebox.showerror("Error", f"Could not open:\n{path}")
            return

        # Show on original canvas
        self._img_orig_tk = self._display_on_canvas(self.canvas_orig, bgr)
        # Hide placeholder
        self.canvas_orig.itemconfigure(self._orig_text_id, text="")

        # Enable detect button
        self.btn_detect.configure(state=tk.NORMAL)
        filename = os.path.basename(path)
        self._set_status(f"📂 Loaded: {filename}")

    def _run_detection(self):
        if not self.detector:
            messagebox.showwarning("Please wait", "Model is still loading…")
            return
        if not self.current_file:
            return

        self._stop_live()
        self._show_mode("image")
        self._set_status("🔍 Running detection…", WARNING_AMBER)
        self.btn_detect.configure(state=tk.DISABLED)

        conf = self.conf_var.get()

        def task():
            try:
                annotated_bgr, counts, details = self.detector.detect(
                    self.current_file, conf_override=conf)
                self.after(0, self._update_results, annotated_bgr, counts, details)
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Detection Error", str(exc)))
                self.after(0, lambda: self._set_status("❌ Detection failed.", "#ef4444"))

        threading.Thread(target=task, daemon=True).start()

    def _update_results(self, annotated_bgr, counts, details):
        self.annotated_bgr = annotated_bgr
        self.details = details

        # Display result image
        self._img_res_tk = self._display_on_canvas(self.canvas_res, annotated_bgr)
        self.canvas_res.itemconfigure(self._res_text_id, text="")

        # Update stat cards
        self._update_stat_cards(counts)

        total_vehicles = sum(v for k, v in counts.items() if k != "People")
        total_people = counts.get("People", 0)
        self._set_status(
            f"✅ Detection complete — {total_vehicles} vehicle(s), {total_people} person(s)",
            SUCCESS_GREEN,
        )
        self.btn_detect.configure(state=tk.NORMAL)
        self.btn_save.configure(state=tk.NORMAL)

    def _update_stat_cards(self, counts):
        """Update all stat card labels from a counts dict."""
        for name, lbl in self.stat_labels.items():
            count = counts.get(name, 0)
            lbl.configure(text=str(count))

    def _save_image(self):
        if self.annotated_bgr is None:
            return

        save_path = filedialog.asksaveasfilename(
            title="Save annotated image",
            defaultextension=".jpg",
            filetypes=[("JPEG Image", "*.jpg"), ("PNG Image", "*.png")],
        )
        if not save_path:
            return

        cv2.imwrite(save_path, self.annotated_bgr)

        # Also save a stats summary text file alongside
        stats_path = os.path.splitext(save_path)[0] + "_stats.txt"
        with open(stats_path, "w", encoding="utf-8") as f:
            f.write("Car Colour Detection — Summary\n")
            f.write("=" * 40 + "\n\n")
            for det in self.details:
                conf_pct = f"{det['confidence'] * 100:.1f}%"
                f.write(f"  {det['label']:20s}  {conf_pct:>6s}  "
                        f"bbox={det['bbox']}\n")
            f.write("\n" + "-" * 40 + "\n")
            for name, lbl in self.stat_labels.items():
                f.write(f"  {name:10s}: {lbl.cget('text')}\n")

        self._set_status(f"💾 Saved to: {os.path.basename(save_path)}", SUCCESS_GREEN)

    # ════════════════════════════════════════════════════════════════════
    #  LIVE WEBCAM MODE
    # ════════════════════════════════════════════════════════════════════

    def _toggle_live(self):
        """Start or stop the live webcam feed."""
        if self._live_running:
            self._stop_live()
        else:
            self._start_live()

    def _start_live(self):
        """Open the webcam and begin real-time detection."""
        if not self.detector:
            messagebox.showwarning("Please wait", "Model is still loading…")
            return

        # Switch to live mode UI
        self._show_mode("live")
        self.canvas_live.itemconfigure(self._live_text_id, text="")

        # Open webcam
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            messagebox.showerror("Webcam Error",
                                 "Could not open webcam (index 0).\n"
                                 "Make sure a camera is connected and not in use.")
            self._show_mode("image")
            return

        self._live_running = True
        self._fps_time = time.time()

        # Update button appearance
        self.btn_live._base_bg = LIVE_RED_DIM
        self.btn_live._disabled = False
        tk.Label.configure(self.btn_live, bg=LIVE_RED_DIM, text="⏹  Stop Live", fg="#ffffff")

        self.live_indicator.configure(text="🔴  LIVE")
        self._set_status("📷 Live webcam detection running…", LIVE_RED)

        # Disable image-mode buttons while live
        self.btn_open.configure(state=tk.DISABLED)
        self.btn_detect.configure(state=tk.DISABLED)

        # Start the capture+detection loop
        self._live_thread = threading.Thread(target=self._live_loop, daemon=True)
        self._live_thread.start()

    def _stop_live(self):
        """Stop the webcam feed and release resources."""
        if not self._live_running:
            return

        self._live_running = False

        # Release the webcam (the thread will also stop)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

        # Restore button appearance
        self.btn_live._base_bg = LIVE_RED
        tk.Label.configure(self.btn_live, bg=LIVE_RED, text="📷  Live Webcam", fg="#ffffff")

        self.live_indicator.configure(text="")
        self.fps_label.configure(text="")
        self._set_status("✅ Live feed stopped.", SUCCESS_GREEN)

        # Re-enable image-mode buttons
        self.btn_open.configure(state=tk.NORMAL)
        if self.current_file:
            self.btn_detect.configure(state=tk.NORMAL)

    def _live_loop(self):
        """Background thread: capture frames, run detection, push to UI."""
        while self._live_running:
            if self._cap is None or not self._cap.isOpened():
                break

            ret, frame = self._cap.read()
            if not ret:
                continue

            conf = self.conf_var.get()

            try:
                annotated, counts, details = self.detector.detect_frame(frame, conf_override=conf)
            except Exception:
                annotated = frame
                counts = {}
                details = []

            # Calculate FPS
            now = time.time()
            fps = 1.0 / max(now - self._fps_time, 0.001)
            self._fps_time = now

            # Schedule UI update on main thread
            if self._live_running:
                self.after(0, self._update_live_frame, annotated, counts, fps)

        # Thread exiting — clean up
        self.after(0, lambda: self.live_indicator.configure(text=""))

    def _update_live_frame(self, annotated_bgr, counts, fps):
        """Update the live canvas and stats (called on main thread)."""
        if not self._live_running:
            return

        # Store for potential saving
        self.annotated_bgr = annotated_bgr

        # Display on the live canvas
        self._live_photo = self._display_on_canvas(self.canvas_live, annotated_bgr)

        # Update stat cards
        self._update_stat_cards(counts)

        # Update FPS
        self.fps_label.configure(text=f"⚡ {fps:.1f} FPS")

        # Enable save button (user can save current frame)
        self.btn_save.configure(state=tk.NORMAL)


# ════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.mainloop()