from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from cnn_tester import find_project_root, predict_single_image


IMAGE_FILE_TYPES = [
    ("Image files", "*.jpg *.jpeg *.png *.bmp"),
    ("JPEG", "*.jpg *.jpeg"),
    ("PNG", "*.png"),
    ("Bitmap", "*.bmp"),
]


class UploadImageApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.project_root = find_project_root()
        self.classifier_checkpoint = self.project_root / "models" / "cnn_classifier.pth"
        self.restoration_checkpoint = self.project_root / "models" / "restoration_model.pth"
        self.restored_output = self.project_root / "results" / "gui_restored_upload.png"
        self.annotated_output = self.project_root / "results" / "gui_detected_upload.png"

        self.selected_path = tk.StringVar()
        self.result_text = tk.StringVar(value="Select an image, then click Analyze.")
        self.status_text = tk.StringVar(value="Ready")
        self.original_photo = None
        self.restored_photo = None
        self.detected_photo = None

        self.root.title("Niku Image Upload")
        self.root.geometry("1180x680")
        self.root.minsize(980, 600)

        self._build_layout()

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=20)
        container.pack(fill="both", expand=True)

        title = ttk.Label(container, text="Upload an image for grilled meat analysis", font=("Segoe UI", 16, "bold"))
        title.pack(anchor="w")

        description = ttk.Label(
            container,
            text="The app restores the image first, then predicts whether it is undercooked, well_cooked, or overcooked.",
            wraplength=780,
        )
        description.pack(anchor="w", pady=(6, 18))

        input_row = ttk.Frame(container)
        input_row.pack(fill="x")

        entry = ttk.Entry(input_row, textvariable=self.selected_path)
        entry.pack(side="left", fill="x", expand=True)

        browse_button = ttk.Button(input_row, text="Choose Image", command=self.choose_image)
        browse_button.pack(side="left", padx=(10, 0))

        analyze_button = ttk.Button(input_row, text="Analyze", command=self.analyze_image)
        analyze_button.pack(side="left", padx=(10, 0))

        result_frame = ttk.LabelFrame(container, text="Prediction", padding=16)
        result_frame.pack(fill="x", pady=(18, 18))

        result_label = ttk.Label(result_frame, textvariable=self.result_text, justify="left", wraplength=760)
        result_label.pack(anchor="w")

        status_label = ttk.Label(result_frame, textvariable=self.status_text, foreground="#555555")
        status_label.pack(anchor="w", pady=(10, 0))

        preview_row = ttk.Frame(container)
        preview_row.pack(fill="both", expand=True)

        original_frame = ttk.LabelFrame(preview_row, text="Original Image", padding=12)
        original_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        restored_frame = ttk.LabelFrame(preview_row, text="Restored Image", padding=12)
        restored_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        detected_frame = ttk.LabelFrame(preview_row, text="Detected Result", padding=12)
        detected_frame.pack(side="left", fill="both", expand=True)

        self.original_preview = ttk.Label(original_frame, anchor="center")
        self.original_preview.pack(fill="both", expand=True)

        self.restored_preview = ttk.Label(restored_frame, anchor="center")
        self.restored_preview.pack(fill="both", expand=True)

        self.detected_preview = ttk.Label(detected_frame, anchor="center")
        self.detected_preview.pack(fill="both", expand=True)

    def choose_image(self) -> None:
        selected_file = filedialog.askopenfilename(
            title="Select an image",
            filetypes=IMAGE_FILE_TYPES,
            initialdir=str(self.project_root),
        )
        if not selected_file:
            return

        self.selected_path.set(selected_file)
        self.result_text.set("Image selected. Click Analyze to run the model.")
        self.status_text.set("Ready")
        self._set_preview(self.original_preview, Path(selected_file), is_restored=False)
        self._clear_preview(self.restored_preview, is_restored=True)
        self._clear_preview(self.detected_preview, is_restored=None)

    def analyze_image(self) -> None:
        image_path = Path(self.selected_path.get()).expanduser()
        if not image_path.is_file():
            messagebox.showerror("Image not found", "Please select a valid image file first.")
            return

        self.status_text.set("Running restoration and classification...")
        self.result_text.set("Please wait while the model processes the image.")
        self.root.update_idletasks()

        try:
            result = predict_single_image(
                image_path=image_path,
                classifier_checkpoint=self.classifier_checkpoint,
                restoration_checkpoint=self.restoration_checkpoint,
                restored_output=self.restored_output,
                annotated_output=self.annotated_output,
            )
        except Exception as exc:
            self.status_text.set("Failed")
            self.result_text.set("The image could not be analyzed.")
            messagebox.showerror("Analysis failed", str(exc))
            return

        self._set_preview(self.restored_preview, self.restored_output, is_restored=True)
        self._set_preview(self.detected_preview, self.annotated_output, is_restored=None)
        self.status_text.set(f"Completed on {result['device']}")
        self.result_text.set(
            f"Predicted class: {result['predicted_class']}\n"
            f"Confidence: {result['confidence']:.2%}\n"
            f"Bounding box: {result['bbox']}\n"
            f"Detected image saved to: {self.annotated_output}"
        )

    def _clear_preview(self, target: ttk.Label, is_restored: bool | None) -> None:
        target.configure(image="", text="No image loaded")
        if is_restored is True:
            self.restored_photo = None
        elif is_restored is False:
            self.original_photo = None
        else:
            self.detected_photo = None

    def _set_preview(self, target: ttk.Label, image_path: Path, is_restored: bool | None) -> None:
        with Image.open(image_path).convert("RGB") as image:
            preview = image.copy()
        preview.thumbnail((340, 340))
        photo = ImageTk.PhotoImage(preview)
        target.configure(image=photo, text="")
        if is_restored is True:
            self.restored_photo = photo
        elif is_restored is False:
            self.original_photo = photo
        else:
            self.detected_photo = photo


def main() -> None:
    root = tk.Tk()
    app = UploadImageApp(root)
    app._clear_preview(app.original_preview, is_restored=False)
    app._clear_preview(app.restored_preview, is_restored=True)
    app._clear_preview(app.detected_preview, is_restored=None)
    root.mainloop()


if __name__ == "__main__":
    main()
