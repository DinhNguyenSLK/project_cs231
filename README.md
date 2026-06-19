# 🔍 Face-Based Deepfake Video Classification

> Phân loại video deepfake dựa trên khuôn mặt sử dụng **XceptionNet + MTCNN + Grad-CAM**  
> Môn học: Nhập môn Thị giác Máy tính (CS231) · Trường ĐH Công nghệ Thông tin - ĐHQG TP.HCM

---

## 📽️ Demo

> **[▶ Xem video demo tại đây](YOUR_DEMO_VIDEO_LINK)**  
> *(thay link video YouTube / Google Drive của bạn vào đây)*

---

## 📌 Tổng quan

Pipeline phát hiện deepfake theo hướng **Frame-based Classification**:

```
Video đầu vào
    └─► Trích xuất frame (uniform sampling)
            └─► Phát hiện & crop khuôn mặt (MTCNN)
                    └─► Phân loại từng frame (XceptionNet)
                            └─► Tổng hợp điểm số → nhãn video
```

Bộ dữ liệu huấn luyện: **FaceForensics++ (FF++)** — 1.000 video gốc, 5 kỹ thuật làm giả:
`Deepfakes` · `Face2Face` · `FaceSwap` · `FaceShifter` · `NeuralTextures`

---

## 📊 Kết quả thực nghiệm

| Thực nghiệm | Loss Function | Augmentation | Accuracy | AUC |
|---|---|---|---|---|
| Baseline | CrossEntropy | ✗ | 93.69% | 95.29% |
| + Augmentation | CrossEntropy | ✓ | 95.60% | 98.27% |
| + Focal γ=1 | Focal Loss | ✓ | 96.07% | 98.85% |
| **+ Focal γ=2** ✨ | **Focal Loss** | **✓** | **96.79%** | **98.91%** |
| + Focal γ=3 | Focal Loss | ✓ | 95.95% | 98.81% |

**Kết quả tốt nhất theo từng kỹ thuật làm giả (Focal γ=2):**

| Manipulation | Accuracy | AUC |
|---|---|---|
| Deepfakes | 0.9714 | **0.9983** |
| FaceSwap | 0.9679 | 0.9897 |
| FaceShifter | 0.9643 | 0.9899 |
| Face2Face | 0.9607 | 0.9883 |
| NeuralTextures | 0.9393 | 0.9703 |

---

## 🏗️ Cấu trúc thư mục

```
deepfake-cls/
├── configs/
│   └── config.py              # Hằng số toàn cục (checkpoint path, class names, MTCNN threshold)
├── data/
│   ├── split_dataset.py       # Chia train/val/test theo video ID, extract face crop
│   ├── detect_face.py         # MTCNN face detection (multiprocessing)
│   └── EDA.py                 # Phân tích thám hiểm dữ liệu
├── models/
│   └── model.py               # BinaryClassifier (XceptionNet backbone + classification head)
├── training/
│   └── deepfake-cls.ipynb     # Notebook huấn luyện & thực nghiệm
├── inference/
│   ├── inference.py           # Preprocess, predict, video-level aggregation
│   └── gradcam.py             # Grad-CAM visualization
├── app/
│   ├── app.py                 # Streamlit web app (modular)
│   └── face_utils.py          # Face detection helpers cho UI
├── utils/
│   └── demo.py                # Standalone demo script (all-in-one)
├── requirements.txt
└── README.md
```

---

## ⚙️ Cài đặt

**Yêu cầu:** Python 3.9+ · CUDA 11.8+ (tùy chọn)

```bash
# 1. Clone repo
git clone https://github.com/YOUR_USERNAME/deepfake-cls.git
cd deepfake-cls

# 2. Tạo môi trường ảo
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Cài dependencies
pip install -r requirements.txt
```

<details>
<summary><b>requirements.txt (xem chi tiết)</b></summary>

```
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
facenet-pytorch>=2.5.3
opencv-python>=4.8.0
Pillow>=10.0.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
streamlit>=1.28.0
tqdm>=4.66.0
```

</details>

---

## 🚀 Sử dụng

### Chạy web app (Streamlit)

```bash
streamlit run app/app.py
```

Mở trình duyệt tại `http://localhost:8501`. Upload ảnh hoặc video, chọn số frame, nhấn **▶ Chạy Predict**.

### Chạy script demo (không cần UI)

```bash
python utils/demo.py
```

### Chuẩn bị dữ liệu từ FaceForensics++

```bash
python data/split_dataset.py \
    --ff_root /path/to/FaceForensics++_C23 \
    --out_dir dataset \
    --num_frames 5 \
    --num_workers 4 \
    --device cuda
```

---

## 🖥️ Tính năng của web app

| Tính năng | Mô tả |
|---|---|
| 📷 Phân loại ảnh | Upload ảnh → MTCNN crop face → XceptionNet predict |
| 🎥 Phân loại video | Extract N frame → detect face từng frame → aggregate |
| 🔥 Grad-CAM | Hiển thị vùng khuôn mặt mà mô hình chú ý |
| 📊 Bảng kết quả | Frame-level prediction với probability bar |
| ⬇️ Export | Download CSV kết quả + ZIP Grad-CAM images |
| ⚙️ Tùy chỉnh | Chỉnh số frame, pooling method, MTCNN threshold, decision threshold |

**Pooling method:**
- `mean` — trung bình xác suất tất cả frame *(mặc định)*
- `max` — lấy xác suất cao nhất
- `topk_mean` — trung bình top-K frame có xác suất Fake cao nhất

---

## 🧠 Kiến trúc mô hình

```
Input (299×299×3)
    └─► XceptionNet backbone (pretrained ImageNet)
            └─► AdaptiveAvgPool2d → vector 2048-D
                    └─► LayerNorm(2048)
                            └─► Linear(2048 → 1024) + ReLU
                                    └─► Dropout(0.3)
                                            └─► Linear(1024 → 2)
                                                    └─► Logit [Real, Fake]
```

**Chiến lược huấn luyện:**
- Warm-up: freeze backbone, lr = `1e-3`, chỉ train classification head
- Fine-tune: unfreeze toàn bộ, lr = `1e-4`
- Scheduler: `ReduceLROnPlateau` (factor=0.5, patience=3)
- Early stopping: theo AUC trên tập Val (patience=5)
- Loss: `Focal Loss` với γ=2 cho kết quả tốt nhất

---

## 📦 Tải checkpoint

Đặt file checkpoint vào thư mục gốc với tên `xception_best.pth`, hoặc chỉnh đường dẫn trong `configs/config.py`:

```python
DEFAULT_CHECKPOINT = "path/to/your/checkpoint.pth"
```

> **[⬇ Download checkpoint (Google Drive)](YOUR_CHECKPOINT_LINK)**

---

## 📚 Tài liệu tham khảo

- Chollet, F. (2017). [Xception: Deep Learning with Depthwise Separable Convolutions](https://arxiv.org/abs/1610.02357). *CVPR 2017.*
- Rössler et al. (2019). [FaceForensics++: Learning to Detect Manipulated Facial Images](https://arxiv.org/abs/1901.08971). *ICCV 2019.*
- Zhang et al. (2016). [Joint Face Detection and Alignment Using MTCNN](https://ieeexplore.ieee.org/document/7553523). *IEEE Signal Processing Letters.*
- Lin et al. (2017). [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002). *ICCV 2017.*
- Selvaraju et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391). *ICCV 2017.*

---

## 👤 Tác giả

| Họ tên | MSSV | Email |
|---|---|---|
| Nguyễn Văn Định | 24520305 | 24520305@gm.uit.edu.vn |

**Giảng viên hướng dẫn:** Mai Tiến Dũng · Khoa Khoa học Máy tính · UIT

---

<p align="center">
  <sub>CS231 · Nhập môn Thị giác Máy tính · UIT · 2024–2025</sub>
</p>
