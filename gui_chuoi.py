import tkinter as tk
from tkinter import messagebox, filedialog
from PIL import Image, ImageDraw, ImageOps, ImageTk
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import InputLayer

# ================= CẤU HÌNH =================
MODEL_PATH = 'emnist_cnn_model.h5'
IMAGE_SIZE = 28
LABEL_MAP = [
    '0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    'a','b','c','d','e','f','g','h','i','j','k','l','m',
    'n','o','p','q','r','s','t','u','v','w','x','y','z'
]

# ================= LOAD MODEL =================
try:
    model = load_model(MODEL_PATH, custom_objects={'InputLayer': InputLayer}, compile=False)
    print("✅ Model loaded successfully!")
except Exception as e:
    model = None
    print("❌ Lỗi khi tải mô hình:", e)

# ================= TIỀN XỬ LÝ ẢNH =================
def preprocess_image(image_pil):
    image = image_pil.convert('L')
    image = ImageOps.invert(image)
    bbox = image.getbbox()
    if bbox:
        image = image.crop(bbox)
    image.thumbnail((28, 28), Image.Resampling.LANCZOS)
    new_image = Image.new('L', (28, 28), 0)
    left = (28 - image.width) // 2
    top = (28 - image.height) // 2
    new_image.paste(image, (left, top))
    arr = np.array(new_image).astype('float32') / 255.0
    return np.expand_dims(arr, axis=(0, -1))

# ================= TÁCH KÝ TỰ =================
def segment_characters(pil_image):
    gray = np.array(pil_image.convert('L'))
    gray = 255 - gray
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crops = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 5 or h < 5:
            continue
        crop = pil_image.crop((x, y, x + w, y + h))
        crops.append((crop, (x, y, x + w, y + h)))
    crops = sorted(crops, key=lambda b: b[1][0])
    return crops

# ================= GUI =================
class DrawingStringApp(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg="#FFF8E7")

        # --- TITLE ---
        self.title_label = tk.Label(self, text="NHẬN DIỆN CHUỖI CHỮ VIẾT TAY",
                                    font=("Helvetica", 28, "bold"),
                                    bg="#FFF8E7", fg="#34495E")
        self.title_label.pack(pady=10)

        # --- RESULT LABEL GIỮA MÀN HÌNH ---
        self.result_label = tk.Label(self, text="KẾT QUẢ CHUỖI: __",
                                     font=("Helvetica", 32, "bold"),
                                     bg="#FFF8E7", fg="#1E88E5")
        self.result_label.pack(pady=10)

        # --- MAIN FRAME ---
        main_frame = tk.Frame(self, bg="#FFF8E7")
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # --- CANVAS VẼ BÊN TRÁI ---
        canvas_frame = tk.Frame(main_frame, bg="#FAFAFA", bd=4, relief="ridge")
        canvas_frame.pack(side="left", padx=10, pady=10)
        self.canvas_width = 500
        self.canvas_height = 500
        self.canvas = tk.Canvas(canvas_frame, width=self.canvas_width, height=self.canvas_height,
                                bg="white", cursor="cross")
        self.canvas.pack()
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_last_position)
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.last_x, self.last_y = None, None

        # --- RIGHT PANEL (NÚT + TOP5 NHÃN) ---
        right_frame = tk.Frame(main_frame, bg="#FFF8E7")
        right_frame.pack(side="right", fill="y", padx=10, pady=10)

        # TOP5 NHÃN
        self.top5_labels = []
        for i in range(5):
            lbl = tk.Label(right_frame, text="", font=("Helvetica", 18),
                           bg="#FFF8E7", fg="#34495E", anchor="w")
            lbl.pack(fill="x", pady=2)
            self.top5_labels.append(lbl)

        # BUTTONS
        buttons_frame = tk.Frame(right_frame, bg="#FFF8E7")
        buttons_frame.pack(side="top", pady=20)
        button_specs = [
            ("Nhận diện chuỗi", self.predict_string, "#4CAF50"),
            ("Xóa bản vẽ", self.clear_canvas, "#E74C3C"),
            ("Chọn ảnh từ thư viện", self.load_image_file, "#F39C12")
        ]
        for text, cmd, color in button_specs:
            btn = tk.Button(buttons_frame, text=text, command=cmd,
                            font=("Helvetica", 16, "bold"), bg=color, fg="white",
                            width=25, height=2)
            btn.pack(pady=6, anchor="e")

    # --- VẼ ---
    def paint(self, event):
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y,
                                    width=18, fill="black", capstyle="round", smooth=True)
            self.draw.line([self.last_x, self.last_y, event.x, event.y], fill=0, width=18)
        self.last_x, self.last_y = event.x, event.y

    def reset_last_position(self, event):
        self.last_x, self.last_y = None, None

    # --- CLEAR ---
    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="KẾT QUẢ CHUỖI: __")
        for lbl in self.top5_labels:
            lbl.config(text="", bg="#FFF8E7")
        self.last_x, self.last_y = None, None

    # --- LOAD IMAGE ---
    def load_image_file(self):
        filepath = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not filepath:
            return
        img = Image.open(filepath).convert("L")
        img = img.resize((self.canvas_width, self.canvas_height))
        self.image = img.copy()
        self.draw = ImageDraw.Draw(self.image)
        self.canvas_img = ImageTk.PhotoImage(img)
        self.canvas.create_image(0, 0, anchor="nw", image=self.canvas_img)
        self.last_x, self.last_y = None, None

    # --- NHẬN DIỆN CHUỖI ---
    def predict_string(self):
        if model is None:
            messagebox.showerror("Error", "Không tải được model!")
            return
        pil_img = self.image.copy()
        crops = segment_characters(pil_img)
        if not crops:
            messagebox.showinfo("Không phát hiện", "Không thấy ký tự nào.")
            return

        out_img = pil_img.convert("RGB")
        draw_out = ImageDraw.Draw(out_img)
        result_string = ""

        for crop, bbox in crops:
            x1, y1, x2, y2 = bbox
            tensor = preprocess_image(crop)
            preds = model.predict(tensor, verbose=0)[0]

            top3_idx = preds.argsort()[-3:][::-1]
            top3_labels = [LABEL_MAP[i] for i in top3_idx]
            top3_confs = [preds[i] for i in top3_idx]

            result_string += top3_labels[0]

            draw_out.rectangle([x1, y1, x2, y2], outline=(0, 180, 0), width=2)
            label_text = "\n".join([f"{l} {c*100:.1f}%" for l, c in zip(top3_labels, top3_confs)])
            draw_out.text((x1, max(0, y1-54)), label_text, fill=(0, 0, 255))

        out_img_resized = out_img.resize((self.canvas_width, self.canvas_height), Image.Resampling.NEAREST)
        self.canvas_img = ImageTk.PhotoImage(out_img_resized)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.canvas_img)

        self.result_label.config(text=f"Kết quả chuỗi: {result_string}")

# ================= RUN APP =================
if __name__ == "__main__":
    root = tk.Tk()
    root.title("EMNIST Handwriting String Recognition")
    root.geometry("1000x600")
    app = DrawingStringApp(root)
    app.pack(fill="both", expand=True)
    root.mainloop()
