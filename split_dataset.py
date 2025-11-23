import os
import json
import shutil
import random
from tqdm import tqdm

# Đường dẫn
DATASET_DIR = "dataset"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_PATH = os.path.join(DATASET_DIR, "labels_map.json")

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# Tỷ lệ chia
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Đọc labels_map.json
if not os.path.exists(LABELS_PATH):
    raise FileNotFoundError("Không tìm thấy file labels_map.json trong dataset/")
with open(LABELS_PATH, "r", encoding="utf-8") as f:
    labels_map = json.load(f)

# Đảm bảo thư mục images tồn tại
if not os.path.exists(IMAGES_DIR):
    raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {IMAGES_DIR}")

# Gom tất cả (ảnh, label)
data = [(fname, labels_map.get(fname, None)) for fname in os.listdir(IMAGES_DIR) if fname.endswith(".png")]
data = [(f, l) for f, l in data if l is not None]  # bỏ ảnh chưa có nhãn
print(f"📊 Tổng số ảnh có nhãn: {len(data)}")

# Gom theo nhãn
from collections import defaultdict
class_groups = defaultdict(list)
for fname, label in data:
    class_groups[label].append(fname)

# Hàm chia dữ liệu & sao chép
def split_and_copy(files, label):
    random.shuffle(files)
    total = len(files)
    if total == 0:
        return
    train_end = int(total * TRAIN_RATIO)
    val_end = int(total * (TRAIN_RATIO + VAL_RATIO))

    splits = {
        TRAIN_DIR: files[:train_end],
        VAL_DIR: files[train_end:val_end],
        TEST_DIR: files[val_end:]
    }

    for split_dir, file_list in splits.items():
        label_dir = os.path.join(split_dir, label)
        os.makedirs(label_dir, exist_ok=True)
        for fname in file_list:
            src_path = os.path.join(IMAGES_DIR, fname)
            dst_path = os.path.join(label_dir, fname)
            if os.path.exists(src_path):
                shutil.copy2(src_path, dst_path)

# Chia từng nhãn
for label, files in tqdm(class_groups.items(), desc="📂 Đang chia dữ liệu theo nhãn"):
    split_and_copy(files, label)

print("✅ Hoàn tất chia dataset theo class!")