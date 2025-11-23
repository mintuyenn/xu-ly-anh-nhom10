import tkinter as tk
from tkinter import messagebox, filedialog
from PIL import Image, ImageDraw, ImageOps, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import InputLayer

# --- CẤU HÌNH ---
MODEL_PATH = 'emnist_cnn_model.h5'
IMAGE_SIZE = 28
LABEL_MAP = [
    '0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    'a','b','c','d','e','f','g','h','i','j','k','l','m',
    'n','o','p','q','r','s','t','u','v','w','x','y','z'
]

# --- TẢI MÔ HÌNH ---
try:
    model = load_model(MODEL_PATH, custom_objects={'InputLayer': InputLayer}, compile=False)
    print("Model loaded successfully!")
except Exception as e:
    model = None
    print("Lỗi khi tải mô hình:", e)

# --- TIỀN XỬ LÝ ẢNH ---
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
    image_array = np.array(new_image).astype('float32') / 255.0
    return np.expand_dims(image_array, axis=(0, -1))

# --- GUI ---
class DrawingApp(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg="#F5F5F5")
        self.parent = parent

        # ===== TITLE =====
        title = tk.Label(self, text="NHẬN DIỆN KÍ TỰ VIẾT TAY",
                         font=("Helvetica", 28, "bold"),
                         bg="#F5F5F5", fg="#34495E")
        title.pack(pady=(20,10))

        # ===== RESULT + TOP5 GIỮA MÀN HÌNH =====
        self.result_label = tk.Label(self, text="KẾT QUẢ NHẬN DẠNG: __",
                                     font=("Helvetica", 30, "bold"),
                                     bg="#F5F5F5", fg="#1E88E5")
        self.result_label.pack(pady=(0,10))

        self.top5_labels = []
        for i in range(5):
            lbl = tk.Label(self, text="", font=("Helvetica", 16),
                           bg="#F5F5F5", fg="#34495E", anchor="center", width=20)
            lbl.pack(pady=2)
            self.top5_labels.append(lbl)

        # ===== MAIN FRAME (CANVAS + BUTTONS BÊN PHẢI) =====
        main_frame = tk.Frame(self, bg="#F5F5F5")
        main_frame.pack(pady=20, padx=10, fill="both", expand=True)

        # --- CANVAS BÊN TRÁI ---
        canvas_frame = tk.Frame(main_frame, bg="#FAFAFA", bd=4, relief="ridge")
        canvas_frame.pack(side="left", padx=20, pady=20)
        self.canvas_width = 400
        self.canvas_height = 400
        self.canvas = tk.Canvas(canvas_frame, width=self.canvas_width, height=self.canvas_height,
                                bg="white", cursor="cross")
        self.canvas.pack()
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_last_position)

        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.last_x, self.last_y = None, None

        # --- BUTTONS BÊN PHẢI ---
        buttons_frame = tk.Frame(main_frame, bg="#F5F5F5")
        buttons_frame.pack(side="right", padx=20, pady=20, fill="y")

        button_bg_colors = ["#4CAF50", "#E74C3C", "#F39C12"]
        button_texts = ["Nhận dạng kí tự", "Xóa bản vẽ", "Chọn ảnh từ thư viện"]
        button_commands = [self.predict_digit, self.clear_canvas, self.load_image_file]

        for text, cmd, color in zip(button_texts, button_commands, button_bg_colors):
            btn = tk.Button(
                buttons_frame,
                text=text,
                command=cmd,
                font=("Helvetica", 14, "bold"),
                bg=color,
                fg="white",
                width=18,
                height=2
            )
            btn.pack(pady=15, anchor="e")  # luôn sát phải

    # --- VẼ ---
    def paint(self, event):
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y,
                                    width=18, fill="black",
                                    capstyle="round", smooth=True)
            self.draw.line([self.last_x, self.last_y, event.x, event.y],
                           fill=0, width=18)
        self.last_x, self.last_y = event.x, event.y

    def reset_last_position(self, event):
        self.last_x, self.last_y = None, None

    # --- CLEAR ---
    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="KẾT QUẢ NHẬN DẠNG: __")
        for lbl in self.top5_labels:
            lbl.config(text="", bg="#F5F5F5")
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
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.canvas_img)
        self.last_x, self.last_y = None, None

    # --- PREDICT ---
    def predict_digit(self):
        if model is None:
            messagebox.showerror("Error", "Không tải được model!"); return

        input_tensor = preprocess_image(self.image)
        predictions = model.predict(input_tensor)[0]
        top5_indices = predictions.argsort()[-5:][::-1]
        top5_labels = [LABEL_MAP[i] if i < len(LABEL_MAP) else "?" for i in top5_indices]
        top5_confidences = [predictions[i] for i in top5_indices]

        predicted_label = top5_labels[0]
        confidence = top5_confidences[0]
        self.result_label.config(text=f"Kết quả: {predicted_label} ({confidence*100:.2f}%)")

        for lbl, label, conf in zip(self.top5_labels, top5_labels, top5_confidences):
            percent = conf * 100
            if percent >= 80:
                color = "#2ECC71"
            elif percent >= 50:
                color = "#F1C40F"
            else:
                color = "#E74C3C"
            lbl.config(text=f"{label}: {percent:.2f}%", bg=color, fg="white")


# --- RUN APP ---
if __name__ == "__main__":
    root = tk.Tk()
    root.title("EMNIST Handwriting Recognition")
    root.geometry("950x550")
    root.configure(bg="#F5F5F5")
    app = DrawingApp(root)
    app.pack(fill="both", expand=True)
    root.mainloop()
