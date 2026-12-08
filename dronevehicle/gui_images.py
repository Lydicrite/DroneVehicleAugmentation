import ctypes
from ctypes import wintypes
from io import BytesIO
import sys
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

from .export import pixel_array
from .gui_controls import Tooltip, screen_bounds
from .messages import error_message


CLASS_COLORS = ("#6fe8ab", "#ffcb75", "#62d8ff", "#ff8ba6", "#d4a0ff")
COPY_AVAILABLE = sys.platform == "win32"


def display_image(pair, mode):
    pixels = pixel_array(pair, mode)
    if mode == "ir" and pair.limits[mode] > 255:
        pixels = (pixels * (255.0 / pair.limits[mode])).astype("uint8")
    return Image.fromarray(pixels).convert("RGB")


def draw_annotations(image, source_size, annotations, classes):
    draw = ImageDraw.Draw(image)
    sx, sy = image.width / source_size[0], image.height / source_size[1]
    for box in annotations:
        x1, y1, x2, y2 = box.box
        paint = CLASS_COLORS[classes.index(box.name) % len(CLASS_COLORS)]
        draw.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline=paint, width=1)
        draw.text((x1 * sx, max(0, y1 * sy - 10)), box.name, fill=paint,
                  stroke_width=1, stroke_fill="#11171d")
    return image


def fit_image(image_size, available_size):
    width, height = image_size
    ratio = min(available_size[0] / width, available_size[1] / height)
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def copy_dib(image, owner):
    buffer = BytesIO()
    image.save(buffer, format="BMP")
    data = buffer.getvalue()[14:]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    user = ctypes.WinDLL("user32", use_last_error=True)
    signatures = (
        (kernel.GlobalAlloc, wintypes.HANDLE, (wintypes.UINT, ctypes.c_size_t)),
        (kernel.GlobalLock, ctypes.c_void_p, (wintypes.HANDLE,)),
        (kernel.GlobalUnlock, wintypes.BOOL, (wintypes.HANDLE,)),
        (kernel.GlobalFree, wintypes.HANDLE, (wintypes.HANDLE,)),
        (user.OpenClipboard, wintypes.BOOL, (wintypes.HWND,)),
        (user.EmptyClipboard, wintypes.BOOL, ()),
        (user.SetClipboardData, wintypes.HANDLE, (wintypes.UINT, wintypes.HANDLE)),
        (user.CloseClipboard, wintypes.BOOL, ()),
    )
    for function, returns, args in signatures:
        function.restype, function.argtypes = returns, args
    memory = kernel.GlobalAlloc(0x0002, len(data))  # Перемещаемая память GMEM_MOVEABLE.
    if not memory:
        raise ctypes.WinError(ctypes.get_last_error())
    transferred = False
    try:
        address = kernel.GlobalLock(memory)
        if not address:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            ctypes.memmove(address, data, len(data))
        finally:
            kernel.GlobalUnlock(memory)
        if not user.OpenClipboard(owner):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not user.EmptyClipboard() or not user.SetClipboardData(8, memory):  # Формат растра CF_DIB.
                raise ctypes.WinError(ctypes.get_last_error())
            transferred = True
        finally:
            user.CloseClipboard()
    finally:
        if not transferred:
            kernel.GlobalFree(memory)


class ImageTile(ttk.Labelframe):
    def __init__(self, parent, title, copied):
        super().__init__(parent, text=title, padding=(7, 5))
        self.title, self.copied = title, copied
        self.image = self.photo = self.backdrop = None
        self.render_job = None
        self.annotations = self.classes = ()
        self.holder = ttk.Frame(self, width=90, height=70)
        self.holder.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(self.holder, background="#11171d", highlightthickness=0, borderwidth=0)
        self.canvas.place(relx=0.5, rely=0.5, relwidth=1, relheight=1, anchor="center")
        self.holder.bind("<Configure>", self.schedule)
        Tooltip(self.canvas, "Открыть изображение в отдельном окне в исходном разрешении.", tag="open")
        self.canvas.tag_bind("open", "<Button-1>", lambda _: self.open())
        if COPY_AVAILABLE:
            Tooltip(self.canvas, "Скопировать изображение без рамок в исходном разрешении, в экранной глубине цвета.",
                    tag="copy")
            self.canvas.tag_bind("copy", "<Button-1>", lambda _: self.copy())
        for tag in ("open", "copy"):
            self.canvas.tag_bind(tag, "<Enter>", lambda _: self.canvas.configure(cursor="hand2"), add="+")
            self.canvas.tag_bind(tag, "<Leave>", lambda _: self.canvas.configure(cursor=""), add="+")

    def set_image(self, image, annotations=(), classes=()):
        self.image, self.annotations, self.classes = image, annotations, classes
        self.schedule()

    def schedule(self, _event=None):
        if self.render_job is not None:
            self.after_cancel(self.render_job)
        self.render_job = self.after(40, self.render)

    def render(self):
        self.render_job = None
        self.canvas.delete("all")
        if self.image is None:
            self.photo = None
            self.canvas.place_configure(relwidth=1, relheight=1, width=0, height=0)
            return
        available = max(1, self.holder.winfo_width()), max(1, self.holder.winfo_height())
        width, height = fit_image(self.image.size, available)
        self.canvas.place_configure(relwidth=0, relheight=0, width=width, height=height)
        rendered = self.image.resize((width, height), Image.Resampling.LANCZOS)
        draw_annotations(rendered, self.image.size, self.annotations, self.classes)
        self.photo = ImageTk.PhotoImage(rendered, master=self.canvas)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        if width < 68 or height < 36:
            return
        backdrop = Image.new("RGBA", (30, 26))
        ImageDraw.Draw(backdrop).rounded_rectangle((0, 0, 29, 25), radius=5, fill=(17, 23, 29, 205))
        self.backdrop = ImageTk.PhotoImage(backdrop, master=self.canvas)
        self.overlay_button("open", width - 36, "↗")
        if COPY_AVAILABLE:
            self.overlay_button("copy", width - 71, "⧉")

    def overlay_button(self, tag, x, icon):
        self.canvas.create_image(x, 6, image=self.backdrop, anchor="nw", tags=(tag,))
        self.canvas.create_text(x + 15, 19, text=icon, font=("Segoe UI Symbol", 12),
                                fill="#ffffff", tags=(tag,))

    def copy(self, image=None, owner=None):
        source = self.image if image is None else image
        if source is None or not COPY_AVAILABLE:
            return
        parent = owner or self.winfo_toplevel()
        try:
            copy_dib(source, parent.winfo_id())
            self.copied()
        except OSError as exc:
            messagebox.showerror("Буфер обмена", f"Не удалось скопировать изображение.\n{error_message(exc)}",
                                 parent=parent)

    def open(self):
        if self.image is None:
            return
        image, annotations, classes = self.image, self.annotations, self.classes
        popup = tk.Toplevel(self)
        popup.title(f"{self.title} · полный размер")
        popup.transient(self.winfo_toplevel())
        popup.columnconfigure(0, weight=1)
        popup.rowconfigure(1, weight=1)
        header = ttk.Frame(popup, padding=8)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(header, text=f"{image.width} × {image.height} px · 100%").pack(side="left")
        frames = tk.BooleanVar(master=popup, value=True)
        show_boxes = ttk.Checkbutton(header, text="Показывать рамки", variable=frames)
        show_boxes.pack(side="left", padx=12)
        Tooltip(show_boxes, "Переключает отображение YOLO-рамок поверх изображения.")
        if COPY_AVAILABLE:
            copy = ttk.Button(header, text="Копировать", command=lambda: self.copy(image, popup))
            copy.pack(side="right")
            Tooltip(copy, "Скопировать полноразмерное изображение без рамок.")
        canvas = tk.Canvas(popup, highlightthickness=0, background="#11171d",
                           scrollregion=(0, 0, *image.size))
        canvas.grid(row=1, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(popup, orient="vertical", command=canvas.yview)
        horizontal = ttk.Scrollbar(popup, orient="horizontal", command=canvas.xview)
        vertical.grid(row=1, column=1, sticky="ns")
        horizontal.grid(row=2, column=0, sticky="ew")
        canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)

        def display():
            shown = draw_annotations(image.copy(), image.size, annotations, classes) if frames.get() else image
            canvas.full_photo = ImageTk.PhotoImage(shown, master=popup)
            canvas.delete("all")
            canvas.create_image(0, 0, anchor="nw", image=canvas.full_photo)

        show_boxes.configure(command=display)
        canvas.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-int(event.delta / 120), "units"))
        canvas.bind("<Destroy>", lambda _: setattr(canvas, "full_photo", None), add="+")
        popup.bind("<Escape>", lambda _: popup.destroy())
        left, top, right, bottom = screen_bounds(popup)
        popup.geometry(f"{min(max(415, image.width + 20), right - left - 50)}x"
                       f"{min(image.height + 70, bottom - top - 75)}")
        display()

    def destroy(self):
        if self.render_job is not None:
            self.after_cancel(self.render_job)
            self.render_job = None
        self.photo = self.backdrop = None
        super().destroy()
