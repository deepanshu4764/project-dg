"""Tkinter GUI for interactive frequency-domain image processing."""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from compression import dct_compress
from filters import high_pass_dct, low_pass_dct
from metrics import evaluate_quality
from segmentation import overlay_segmentation, segment_by_frequency
from utils import load_image, resize_with_aspect


class ImageProcessingGUI:
    """Desktop interface for loading image and applying frequency-domain operations."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Frequency Domain Based Image Processing System")
        self.root.geometry("980x680")
        self.root.minsize(900, 620)

        self.original_image = None
        self.processed_image = None
        self.original_photo = None
        self.processed_photo = None
        self.current_path = ""

        self.operation_var = tk.StringVar(value="Smooth")
        self.param_var = tk.DoubleVar(value=20.0)
        self.metrics_var = tk.StringVar(value="Load an image to begin.")
        self.param_label_var = tk.StringVar(value="Keep Fraction (%)")

        self._build_layout()
        self._set_default_image()
        self._sync_parameter_ui()

    def _build_layout(self) -> None:
        controls = ttk.Frame(self.root, padding=10)
        controls.pack(fill=tk.X)

        ttk.Button(controls, text="Upload Image", command=self.upload_image).pack(
            side=tk.LEFT, padx=4
        )

        ttk.Label(controls, text="Operation:").pack(side=tk.LEFT, padx=(14, 4))
        self.operation_box = ttk.Combobox(
            controls,
            textvariable=self.operation_var,
            values=["Smooth", "Sharpen", "Compress", "Segment"],
            width=12,
            state="readonly",
        )
        self.operation_box.pack(side=tk.LEFT)
        self.operation_box.bind("<<ComboboxSelected>>", self._on_operation_changed)

        ttk.Label(controls, textvariable=self.param_label_var).pack(
            side=tk.LEFT, padx=(14, 6)
        )
        self.param_scale = ttk.Scale(
            controls, variable=self.param_var, from_=5.0, to=80.0, length=220
        )
        self.param_scale.pack(side=tk.LEFT)
        self.param_value_label = ttk.Label(controls, text="")
        self.param_value_label.pack(side=tk.LEFT, padx=(8, 14))

        ttk.Button(controls, text="Process", command=self.process_image).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(controls, text="Save Result", command=self.save_result).pack(
            side=tk.LEFT, padx=4
        )

        self.param_var.trace_add("write", self._update_param_value_text)

        images_frame = ttk.Frame(self.root, padding=10)
        images_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.LabelFrame(images_frame, text="Original", padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        right_frame = ttk.LabelFrame(images_frame, text="Processed", padding=10)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))

        self.original_label = ttk.Label(left_frame, anchor="center")
        self.original_label.pack(fill=tk.BOTH, expand=True)

        self.processed_label = ttk.Label(right_frame, anchor="center")
        self.processed_label.pack(fill=tk.BOTH, expand=True)

        metrics_panel = ttk.LabelFrame(self.root, text="Metrics / Status", padding=10)
        metrics_panel.pack(fill=tk.X, padx=10, pady=(0, 10))
        ttk.Label(
            metrics_panel, textvariable=self.metrics_var, justify=tk.LEFT, anchor="w"
        ).pack(fill=tk.X)

    def _set_default_image(self) -> None:
        sample_path = os.path.join("sample_images", "sample.jpg")
        if os.path.exists(sample_path):
            try:
                self.original_image = load_image(sample_path, grayscale=False)
                self.current_path = sample_path
                self._show_original(self.original_image)
                self.metrics_var.set(
                    f"Loaded default sample: {sample_path}\nChoose an operation and click Process."
                )
            except Exception as exc:
                self.metrics_var.set(f"Could not load default sample image: {exc}")

    def _on_operation_changed(self, _event=None) -> None:
        self._sync_parameter_ui()

    def _sync_parameter_ui(self) -> None:
        operation = self.operation_var.get()
        if operation == "Smooth":
            self.param_label_var.set("Keep Fraction (%)")
            self.param_scale.configure(from_=5.0, to=80.0)
            self.param_var.set(20.0)
        elif operation == "Sharpen":
            self.param_label_var.set("Sharpen Alpha (x10)")
            self.param_scale.configure(from_=0.0, to=30.0)
            self.param_var.set(12.0)
        elif operation == "Compress":
            self.param_label_var.set("DCT Threshold")
            self.param_scale.configure(from_=0.0, to=80.0)
            self.param_var.set(12.0)
        elif operation == "Segment":
            self.param_label_var.set("Energy Percentile")
            self.param_scale.configure(from_=50.0, to=95.0)
            self.param_var.set(75.0)
        self._update_param_value_text()

    def _update_param_value_text(self, *_args) -> None:
        self.param_value_label.config(text=f"{self.param_var.get():.1f}")

    def _numpy_to_photo(self, image: np.ndarray) -> ImageTk.PhotoImage:
        display = resize_with_aspect(image, (420, 420))
        if display.ndim == 2:
            pil_image = Image.fromarray(display)
        else:
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
        return ImageTk.PhotoImage(pil_image)

    def _show_original(self, image: np.ndarray) -> None:
        self.original_photo = self._numpy_to_photo(image)
        self.original_label.configure(image=self.original_photo)

    def _show_processed(self, image: np.ndarray) -> None:
        self.processed_photo = self._numpy_to_photo(image)
        self.processed_label.configure(image=self.processed_photo)

    def upload_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        try:
            self.original_image = load_image(path, grayscale=False)
            self.current_path = path
            self.processed_image = None
            self._show_original(self.original_image)
            self.processed_label.configure(image="")
            self.metrics_var.set(
                f"Loaded: {path}\nChoose an operation and click Process."
            )
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))

    def process_image(self) -> None:
        if self.original_image is None:
            messagebox.showwarning("No Image", "Please upload an image first.")
            return

        operation = self.operation_var.get()
        value = float(self.param_var.get())

        try:
            if operation == "Smooth":
                keep_fraction = value / 100.0
                output = low_pass_dct(self.original_image, keep_fraction=keep_fraction)
                ref = self.original_image[: output.shape[0], : output.shape[1]]
                quality = evaluate_quality(ref, output)
                text = (
                    f"Operation: Smooth (Low-Pass DCT, Color)\n"
                    f"Keep Fraction: {value:.1f}%\n"
                    f"MSE: {quality['mse']:.4f} | PSNR: {quality['psnr']:.2f} dB"
                )
            elif operation == "Sharpen":
                alpha = value / 10.0
                output = high_pass_dct(self.original_image, keep_fraction=0.20, alpha=alpha)
                ref = self.original_image[: output.shape[0], : output.shape[1]]
                quality = evaluate_quality(ref, output)
                text = (
                    f"Operation: Sharpen (High-Frequency Boost, Color)\n"
                    f"Alpha: {alpha:.2f}\n"
                    f"MSE: {quality['mse']:.4f} | PSNR: {quality['psnr']:.2f} dB"
                )
            elif operation == "Compress":
                output, _coeff, ratio, retained = dct_compress(self.original_image, threshold=value)
                ref = self.original_image[: output.shape[0], : output.shape[1]]
                quality = evaluate_quality(ref, output)
                text = (
                    f"Operation: Compress (DCT Thresholding, Color)\n"
                    f"Threshold: {value:.1f}\n"
                    f"Compression Ratio: {ratio:.2f}:1 | Retained Coefficients: {retained:.2f}%\n"
                    f"MSE: {quality['mse']:.4f} | PSNR: {quality['psnr']:.2f} dB"
                )
            else:
                mask = segment_by_frequency(
                    self.original_image, block_size=16, energy_percentile=value
                )
                output = overlay_segmentation(self.original_image, mask)
                white_fraction = 100.0 * float(np.count_nonzero(mask)) / float(mask.size)
                text = (
                    f"Operation: Segment (Color Overlay)\n"
                    f"Energy Percentile: {value:.1f}\n"
                    f"Foreground Area: {white_fraction:.2f}%"
                )

            self.processed_image = output
            self._show_processed(output)
            self.metrics_var.set(text)
        except Exception as exc:
            messagebox.showerror("Processing Error", str(exc))

    def save_result(self) -> None:
        if self.processed_image is None:
            messagebox.showwarning("No Result", "Process an image before saving.")
            return

        path = filedialog.asksaveasfilename(
            title="Save processed image",
            defaultextension=".png",
            filetypes=[
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("Bitmap", "*.bmp"),
            ],
        )
        if not path:
            return

        if cv2.imwrite(path, self.processed_image):
            self.metrics_var.set(self.metrics_var.get() + f"\nSaved result: {path}")
        else:
            messagebox.showerror("Save Error", "Could not save output image.")


def run_gui() -> None:
    root = tk.Tk()
    ImageProcessingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    run_gui()
