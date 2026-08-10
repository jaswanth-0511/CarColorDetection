import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
from PIL import Image, ImageTk

from detector import CarColourDetector


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Car Colour Detection & People Counter")
        self.geometry("1100x700")

        self.detector = None
        self.current_file = None
        self.annotated_bgr = None

        self._build_ui()
        # Initialize detector in background to avoid delaying window startup
        threading.Thread(target=self._init_detector, daemon=True).start()

    def _init_detector(self):
        self.detector = CarColourDetector()
        self.status_var.set("Model loaded and ready.")

    def _build_ui(self):
        # Top Controls Frame
        top_bar = ttk.Frame(self, padding=10)
        top_bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top_bar, text="📁 Load Image", command=self._load_image).pack(side=tk.LEFT, padx=5)
        self.btn_detect = ttk.Button(top_bar, text="▶ Detect", command=self._run_detection, state=tk.DISABLED)
        self.btn_detect.pack(side=tk.LEFT, padx=5)
        self.btn_save = ttk.Button(top_bar, text="💾 Save Result", command=self._save_image, state=tk.DISABLED)
        self.btn_save.pack(side=tk.LEFT, padx=5)

        # Center Preview Frame (Side-by-Side)
        preview_frame = ttk.Frame(self, padding=10)
        preview_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.lbl_orig = ttk.Label(preview_frame, text="Load an image to start...", anchor="center", background="#2b2b2b", foreground="#ffffff")
        self.lbl_orig.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.lbl_res = ttk.Label(preview_frame, text="Detection result will appear here...", anchor="center", background="#2b2b2b", foreground="#ffffff")
        self.lbl_res.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        # Bottom Stats Bar
        stats_frame = ttk.Frame(self, padding=10)
        stats_frame.pack(side=tk.BOTTOM, fill=tk.X)

        self.val_blue = tk.StringVar(value="Blue Vehicles: 0")
        self.val_other = tk.StringVar(value="Other Vehicles: 0")
        self.val_people = tk.StringVar(value="People: 0")
        self.status_var = tk.StringVar(value="Loading YOLOv8 model in background...")

        ttk.Label(stats_frame, textvariable=self.val_blue, font=("Helvetica", 12, "bold"), foreground="red").pack(side=tk.LEFT, padx=20)
        ttk.Label(stats_frame, textvariable=self.val_other, font=("Helvetica", 12, "bold"), foreground="blue").pack(side=tk.LEFT, padx=20)
        ttk.Label(stats_frame, textvariable=self.val_people, font=("Helvetica", 12, "bold"), foreground="green").pack(side=tk.LEFT, padx=20)

        # Status Bar at lowest point
        lbl_status = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor="w", padding=3)
        lbl_status.pack(side=tk.BOTTOM, fill=tk.X)

    def _resize_to_canvas(self, bgr_img, target_width=500, target_height=500):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        scale = min(target_width / w, target_height / h)
        nw, nh = int(w * scale), int(h * scale)

        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        return ImageTk.PhotoImage(Image.fromarray(resized))

    def _load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return

        self.current_file = path
        bgr = cv2.imread(path)
        self.img_orig_tk = self._resize_to_canvas(bgr)
        self.lbl_orig.configure(image=self.img_orig_tk, text="")
        self.btn_detect.configure(state=tk.NORMAL)
        self.status_var.set(f"Loaded: {path}")

    def _run_detection(self):
        if not self.detector:
            messagebox.showwarning("Please wait", "Model is still loading...")
            return

        self.status_var.set("Running detection...")
        self.btn_detect.configure(state=tk.DISABLED)

        def task():
            try:
                annotated_bgr, counts = self.detector.detect(self.current_file)
                self.annotated_bgr = annotated_bgr

                # UI updates must be scheduled on the main thread
                self.after(0, self._update_results, annotated_bgr, counts)
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Error", str(e)))
                self.after(0, lambda: self.status_var.set("Detection failed."))

        threading.Thread(target=task, daemon=True).start()

    def _update_results(self, annotated_bgr, counts):
        self.img_res_tk = self._resize_to_canvas(annotated_bgr)
        self.lbl_res.configure(image=self.img_res_tk, text="")

        self.val_blue.set(f"Blue Vehicles: {counts['blue_cars']}")
        self.val_other.set(f"Other Vehicles: {counts['other_cars']}")
        self.val_people.set(f"People: {counts['people']}")

        self.btn_save.configure(state=tk.NORMAL)
        self.btn_detect.configure(state=tk.NORMAL)
        self.status_var.set("Detection complete.")

    def _save_image(self):
        if self.annotated_bgr is None:
            return

        save_path = filedialog.asksaveasfilename(defaultextension=".jpg",
                                                 filetypes=[("JPEG Image", "*.jpg"), ("PNG Image", "*.png")])
        if save_path:
            cv2.imwrite(save_path, self.annotated_bgr)
            self.status_var.set(f"Saved result to: {save_path}")


if __name__ == "__main__":
    app = App()
    app.mainloop()