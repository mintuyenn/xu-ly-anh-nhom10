
import os
import json
from PIL import Image
import tensorflow_datasets as tfds
from tqdm import tqdm
import numpy as np

# ==============================
# Cấu hình chung
# ==============================
OUT_DIR = "dataset"
IMG_DIR = os.path.join(OUT_DIR, "images")
IMG_SIZE = (28, 28)

os.makedirs(IMG_DIR, exist_ok=True)

# ==============================
# Bảng ánh xạ nhãn EMNIST (ByClass)
# ==============================
# Tham chiếu: https://www.nist.gov/itl/products-and-services/emnist-dataset
EMNIST_LABELS = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'I',
    19: 'J', 20: 'K', 21: 'L', 22: 'M', 23: 'N', 24: 'O', 25: 'P', 26: 'Q', 27: 'R',
    28: 'S', 29: 'T', 30: 'U', 31: 'V', 32: 'W', 33: 'X', 34: 'Y', 35: 'Z',
    36: 'a', 37: 'b', 38: 'c', 39: 'd', 40: 'e', 41: 'f', 42: 'g', 43: 'h', 44: 'i',
    45: 'j', 46: 'k', 47: 'l', 48: 'm', 49: 'n', 50: 'o', 51: 'p', 52: 'q', 53: 'r',
    54: 's', 55: 't', 56: 'u', 57: 'v', 58: 'w', 59: 'x', 60: 'y', 61: 'z'
}

# ==============================
# Hàm tiện ích
# ==============================
def save_image(np_img, path):
    """Lưu mảng numpy thành file PNG."""
    if np_img.ndim == 3 and np_img.shape[-1] == 1:
        np_img = np_img.squeeze(-1)
    img = Image.fromarray((np_img * 255).astype(np.uint8), mode="L")
    img.save(path)

# ==============================
# Tải EMNIST
# ==============================
print("📥 Đang tải EMNIST (byclass)...")
emnist = tfds.load("emnist/byclass", split="train", as_supervised=True)
info = tfds.builder("emnist/byclass").info
num_images = info.splits["train"].num_examples
print(f"✅ Hoàn tất tải {num_images} ảnh EMNIST")

# ==============================
# Lưu ảnh và nhãn
# ==============================
labels_map = {}
count = 0
for image, label in tqdm(tfds.as_numpy(emnist), desc="💾 Đang lưu ảnh"):
    label = int(label)
    label_char = EMNIST_LABELS.get(label, "?")  # phòng trường hợp label lạ
    filename = f"emnist_{count:06d}_{label_char}.png"
    save_path = os.path.join(IMG_DIR, filename)
    save_image(image, save_path)
    labels_map[filename] = label_char
    count += 1

print(f"✅ Đã lưu {count} ảnh vào thư mục {IMG_DIR}")

# ==============================
# Lưu file nhãn JSON
# ==============================
labels_path = os.path.join(OUT_DIR, "labels_map.json")
with open(labels_path, "w", encoding="utf-8") as f:
    json.dump(labels_map, f, ensure_ascii=False, indent=2)

print(f"📄 Đã tạo file nhãn: {labels_path}")
print("🎉 Hoàn tất build dataset!")