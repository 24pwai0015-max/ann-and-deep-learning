"""User-initiated local card collection. Launching the studio leaves the webcam off."""
import argparse
from collections import Counter
from hashlib import sha256

from PIL import Image, ImageTk

from models.card_data import LABELS, ROOT, SPLITS, center_crop, prepare, save_photo, session_id

TEAL, INK, BG, MUTED = "#00766d", "#13383f", "#eff5f5", "#48656b"


class Camera:
    """Create a capture handle only in response to the explicit Start camera button."""
    def __init__(self):
        self.handle = None

    def open(self, index):
        import cv2
        self.handle = cv2.VideoCapture(index)
        if not self.handle.isOpened():
            self.close()
            raise RuntimeError("Camera unavailable. Check permissions or try a different camera number.")

    def read(self):
        ok, frame = self.handle.read()
        if not ok or frame is None:
            raise RuntimeError("Camera stopped sending frames. Check the connection and try again.")
        return center_crop(Image.fromarray(frame[:, :, ::-1].copy()))

    def close(self):
        if self.handle is not None:
            self.handle.release()
            self.handle = None


class Studio:
    def __init__(self, root, smoke=False):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.smoke = root, smoke
        self.camera = Camera()
        self.frame = self.pending = self.session = None
        self.split = tk.StringVar(value="train")
        self.device = tk.StringVar(value="0")
        self.label = LABELS[0]
        self.counts = Counter()
        self.saved = set()
        root.title("DuneSense  |  Card studio")
        root.configure(bg=BG)
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)

        def title(x, y, value, size=11, color=INK, bold=False):
            widget = tk.Label(root, text=value, bg=BG, fg=color, anchor="w",
                              font=("Segoe UI", -round(size*1.32), "bold" if bold else "normal"))
            widget.place(x=x, y=y)
            return widget

        def button(x, y, width, height, label, callback, primary=False):
            widget = tk.Button(root, text=label, command=callback, relief="flat", cursor="hand2",
                               font=("Segoe UI", -14, "bold"), bg=TEAL if primary else "white",
                               fg="white" if primary else INK, activebackground="#b6e5df",
                               activeforeground=INK, disabledforeground="#a3b9b8")
            widget.place(x=x, y=y, width=width, height=height)
            return widget

        root.geometry("862x588")
        title(24,14,"DuneSense",19,TEAL,True)
        title(204,20,"Command card studio",14,INK,True)
        title(26,60,"Choose a split and label. Import photos or use the camera to capture a printed card.",11,MUTED)
        self.preview = tk.Label(root, bg=INK, fg="white", font=("Segoe UI",-20,"bold"),
                                text="Camera off", borderwidth=0)
        self.preview.place(x=26, y=105, width=382, height=382)
        title(435,102,"Recording split",10,INK,True)
        title(700,102,"Camera number",10,INK,True)
        self.parts = ttk.Combobox(root, values=SPLITS, textvariable=self.split, state="readonly")
        self.parts.place(x=437,y=130,width=241,height=30)
        self.devices = ttk.Combobox(root, values=("0","1","2","3"), textvariable=self.device,
                                    state="readonly")
        self.devices.place(x=702,y=130,width=132,height=30)
        title(435,178,"Label",11,INK,True)
        title(604,179,"Photos in this session",10,MUTED)
        self.labels = {}
        for i, label in enumerate(LABELS):
            self.labels[label] = button(437+(i%2)*204,214+(i//2)*47,193,39,
                                        label, lambda key=label:self.select(key))
        self.toggle = button(437,409,193,41,"Start camera",self.toggle_camera,True)
        self.capture = button(641,409,193,41,"Save photo",self.save,True)
        self.importer = button(437,458,397,33,"Import photos for selected label",self.import_photos)
        self.capture.configure(state="disabled")
        self.status = title(24,503,"Camera off. Imports save a local copy of the center square. Originals stay unchanged.",10,TEAL,True)
        self.status.configure(wraplength=805, justify="left")
        title(24,550,"Keep each session in one split. Use a different scene or lighting for the next split.",10,MUTED)
        self.select(self.label)
        if smoke:
            self.toggle.configure(state="disabled")
            self.importer.configure(state="disabled")

    def select(self, label):
        self.label = label
        self.importer.configure(text=f"Import {label.replace('_',' ')} photos from files")
        for name, widget in self.labels.items():
            widget.configure(text=f"{name.replace('_',' ')}    {self.counts[name]}",
                             bg="#aee4dd" if name==label else "white")

    def message(self, value, error=False):
        self.status.configure(text=value, fg="#ac3827" if error else TEAL)

    def toggle_camera(self):
        if self.smoke:
            return
        if self.session:
            self.stop()
            self.message("Camera off. Start another session after changing the scene or lighting.")
            return
        try:
            self.camera.open(int(self.device.get()))
        except Exception as exc:
            self.camera.close()
            self.message(f"Camera off. {exc}", True)
            return
        self.begin_session()
        self.importer.configure(state="disabled")
        self.toggle.configure(text="Stop camera")
        self.message("Camera on. Preview is local. Only the displayed square is saved when you click.")
        self.preview_frame()

    def begin_session(self):
        self.session = session_id()
        self.counts.clear()
        self.select(self.label)
        self.parts.configure(state="disabled")
        self.devices.configure(state="disabled")

    def record(self, image):
        digest = sha256(prepare(image).tobytes()).digest()
        if digest in self.saved:
            raise ValueError("Already saved this view. Change the angle or choose another image.")
        path = save_photo(image, self.split.get(), self.session, self.label)
        self.saved.add(digest)
        self.counts[self.label] += 1
        self.select(self.label)
        return path

    def import_photos(self):
        from tkinter import filedialog
        if self.smoke or self.camera.handle is not None:
            return
        paths = filedialog.askopenfilenames(parent=self.root,
                title=f"Select {self.label} photos for {self.split.get()}",
                filetypes=[("JPEG and PNG photos", "*.jpg *.jpeg *.png")])
        if not paths:
            return
        if not self.session:
            self.begin_session()
            self.toggle.configure(text="Finish import")
        saved, failures = 0, []
        for path in paths:
            try:
                with Image.open(path) as image:
                    crop = center_crop(image)
                self.record(crop)
                saved += 1
                self.preview.image = ImageTk.PhotoImage(crop.resize((382,382)))
                self.preview.configure(image=self.preview.image, text="")
            except (ValueError, OSError) as exc:
                failures.append(str(exc))
        message = f"Camera off. Imported {saved} {self.label} photos for {self.split.get()}."
        if failures:
            message += f" Skipped {len(failures)}. {failures[0]}"
        self.message(message, bool(failures))

    def preview_frame(self):
        self.pending = None
        try:
            self.frame = self.camera.read()
            self.preview.image = ImageTk.PhotoImage(self.frame.resize((382,382)))
            self.preview.configure(image=self.preview.image, text="")
            self.capture.configure(state="normal")
        except Exception as exc:
            self.stop()
            self.message(f"Camera off. {exc}", True)
            return
        self.pending = self.root.after(50,self.preview_frame)

    def save(self):
        if self.frame is None or not self.session or self.smoke:
            return
        try:
            path = self.record(self.frame)
        except (ValueError, OSError) as exc:
            self.message(str(exc), True)
            return
        self.message(f"Saved locally in {path.parent.relative_to(ROOT)}. Change position before the next photo.")
        self.capture.configure(state="disabled")

    def stop(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.camera.close()
        self.frame = self.session = self.pending = None
        self.preview.configure(image="", text="Camera off")
        self.preview.image = None
        self.toggle.configure(text="Start camera")
        self.capture.configure(state="disabled")
        self.importer.configure(state="normal")
        self.parts.configure(state="readonly")
        self.devices.configure(state="readonly")

    def close(self):
        self.stop()
        self.root.destroy()


def main():
    import tkinter as tk
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Disable all camera access and close after checking the UI")
    args = parser.parse_args()
    root = tk.Tk()
    app = Studio(root, args.smoke_test)
    try:
        if args.smoke_test:
            root.update()
            app.labels["LEFT"].invoke()
            app.toggle_camera()
            assert app.label == "LEFT" and app.camera.handle is None and app.frame is None
            assert str(app.capture["state"]) == "disabled" and root.winfo_ismapped()
            print("Card studio rendered with camera disabled")
            app.close()
        else:
            root.mainloop()
    finally:
        app.camera.close()


if __name__ == "__main__":
    main()
