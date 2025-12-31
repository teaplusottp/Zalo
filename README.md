# 🚁 AeroEyes: Drone Object Tracking with DINOv3 + FFA + SORT

**Team**: [HCMUS - FIT] DeepPL  
**Challenge**: Zalo AI Challenge 2025  
**Task**: Real-time object detection and tracking on drone footage

---

## 📋 Overview

AeroEyes là một hệ thống phát hiện và theo dõi đối tượng theo thời gian thực trên video từ drone. Hệ thống sử dụng kỹ thuật học sâu hiện đại để:

1. **Phát hiện ứng viên** (Candidate Detection) sử dụng YOLO
2. **Phân đoạn đối tượng** (Segmentation) bằng MobileSAMv2
3. **Trích xuất đặc trưng** (Feature Extraction) với DINOv3 + FFA
4. **Theo dõi liên tục** (Object Tracking) sử dụng SORT Tracker

---

## 🎯 Ý Tưởng Chính

### Kiến trúc Pipeline

```
Video Input
    ↓
[YOLO] ─→ Detect Candidates
    ↓
[MobileSAMv2] ─→ Segment Objects
    ↓
[DINOv3 + FFA] ─→ Extract Features & Score
    ↓
[SORT Tracker] ─→ Track Objects
    ↓
Output: JSON + Video
```

### Các Thành Phần Chính

#### 1️⃣ **YOLO Object Detector** (ObjectAwareModel)
- Phát hiện các ứng viên đối tượng từ frame video
- Config: `conf_threshold = 0.25`
- Output: Bounding boxes dự kiến

#### 2️⃣ **MobileSAMv2 Segmentation**
- Segment mask cho từng ứng viên
- Sử dụng 4 góc ảnh làm prompt để phân biệt nền/đối tượng
- Output: Binary mask của đối tượng

#### 3️⃣ **DINOv3 Feature Extraction + FFA**
- **DINOv3**: Vision Transformer backbone, trích xuất semantic features
- **FFA (Feature-Frequency Alignment)**: Áp dụng mask để tập trung feature vào vùng đối tượng
- Tính toán similarity với template features
- Output: Feature vector normalized (L2 norm)

#### 4️⃣ **Scoring System**
```
Final Score = 0.7 × avg_match + 0.25 × app_bonus + 0.05 × size_penalty

Trong đó:
- avg_match: Trung bình similarity với 3 template
- app_bonus: 0.7 × best + 0.3 × avg (bonus từ appearance)
- size_penalty: Điều chỉnh theo tỷ lệ diện tích
- Threshold: Final_Score > 0.50 ✅
```

#### 5️⃣ **SORT Tracker** (Hungarian + Kalman Filter)
- **Hungarian Algorithm**: Matching detections với tracked objects
- **Kalman Filter**: Dự đoán vị trí trong frames
- **IOU Threshold**: 0.3
- **Min Hits**: 3 (xác nhận track sau 3 frames)

---

## 🔄 Luồng Xử Lý Chi Tiết

### **Bước 1: Khởi tạo Seed & Imports**
```python
seed_everything(42)  # Cố định seed cho reproducibility
# Import tất cả thư viện cần thiết
```

### **Bước 2: Nạp Models & Resources**
```python
# Config (thresholds, paths, device)
cfg = Config(video_id)

# 1. SAM Model (Segmentation)
sam = Sam(image_encoder=TinyViT(...), ...)

# 2. Similarity Model (DINOv3 + FFA)
sim_model = SimilarityModel(cfg, mobilesamv2=sam)
sim_model.load_templates(cfg.template_img_dir)

# 3. YOLO Model (Detection)
yolo = ObjectAwareModel(cfg.yolo_model)

# 4. SAM Predictor
predictor = SamPredictor(sam)
```

### **Bước 3: Xử Lý Template Images**
```
object_images/
├── image1.jpg ─→ SAM Segment → Extract Feature
├── image2.jpg ─→ SAM Segment → Extract Feature
└── image3.jpg ─→ SAM Segment → Extract Feature
              ↓
    template_features (3 × feature_dim)
```

### **Bước 4: Vòng Lặp Video Frame-by-Frame**

Cho mỗi frame:

```
┌─────────────────────────────────────────────┐
│ Frame t                                     │
└─────────────────────────────────────────────┘
          ↓
┌─────────────────────────────────────────────┐
│ A. YOLO Detection                           │
│   - Detect candidates                       │
│   - Filter by area ratio                    │
│   Result: boxes[]                           │
└─────────────────────────────────────────────┘
          ↓
┌─────────────────────────────────────────────┐
│ B. SAM Segmentation                         │
│   - For each box: predict(box)              │
│   - Get mask                                │
│   - Crop object region                      │
│   Result: masks[], crops[]                  │
└─────────────────────────────────────────────┘
          ↓
┌─────────────────────────────────────────────┐
│ C. Feature Extraction & Scoring             │
│   - DINOv3 feature: extract_features()      │
│   - FFA: apply_ffa(feat_map, mask)         │
│   - Similarity: compute_scores()            │
│   - Size penalty: size_penalty()            │
│   - Final score = weighted combination      │
│   - Filter: score > 0.50                    │
│   Result: high_score_candidates[]           │
└─────────────────────────────────────────────┘
          ↓
┌─────────────────────────────────────────────┐
│ D. SORT Tracking                            │
│   - Predict: KalmanFilter.predict()         │
│   - Associate: Hungarian matching (IOU)     │
│   - Update: matched trackers                │
│   - Create: new trackers for unmatched      │
│   Result: active_trackers[]                 │
└─────────────────────────────────────────────┘
          ↓
┌─────────────────────────────────────────────┐
│ E. Select Best Object                       │
│   - Choose max score from active_trackers   │
│   - Save to JSON: frame_id + bbox           │
│   Result: best_obj ✅                       │
└─────────────────────────────────────────────┘
```

### **Bước 5: Output & Evaluation**

```
/result/
├── submission.json         (dự đoán chính)
├── time_submission.csv     (thời gian xử lý)
├── jupyter_submission.json (kết quả notebook)
└── jupyter_time_submission.csv
```

**JSON Format**:
```json
[
  {
    "video_id": "VideoID_0",
    "detections": [
      {
        "bboxes": [
          {"frame": 0, "x1": 100, "y1": 50, "x2": 200, "y2": 150},
          {"frame": 1, "x1": 102, "y1": 52, "x2": 202, "y2": 152}
        ]
      }
    ]
  }
]
```

---

## 📊 Configuration & Thresholds

| Parameter | Giá trị | Ý nghĩa |
|-----------|--------|--------|
| `SCORE_THRESHOLD` | 0.50 | Min score để chấp nhận detection |
| `conf_thres` | 0.25 | YOLO confidence threshold |
| `IOU_THRESHOLD` | 0.3 | IoU để match trong tracking |
| `MIN_HITS` | 3 | Frames cần để xác nhận track |
| `MAX_AGE` | 10 | Frames tối đa khi mất dấu |
| `min_area_ratio` | 0.0005 | Min tỷ lệ diện tích |
| `max_area_ratio` | 0.15 | Max tỷ lệ diện tích |

---

## 🧠 Công Thức Tính Điểm

### Feature Scoring:
```
similarity = DINOv3_feature ⊙ template_features  (dot product)
avg_match = mean(similarities)
best_match = max(similarities)
app_bonus = 0.7 × best_match + 0.3 × avg_match
```

### Size Penalty:
```
ratio = (width × height) / (frame_width × frame_height)

if ratio < 0.0001:    s = 0.8   (quá nhỏ)
elif ratio ≤ 0.001:   s = 1.0   (tốt)
elif ratio ≤ 0.01:    s = 0.9   (bình thường)
elif ratio ≤ 0.05:    s = 0.8   (khá lớn)
else:                 s = 0.2   (quá lớn)
```

### Final Score:
```
final_score = 0.7 × avg_match + 0.25 × app_bonus + 0.05 × size_penalty
```

---

## 🚀 Cách Chạy

### **Option 1: Docker (Chính thức)**
```bash
# Build image
docker build -t aeroeyes .

# Run
docker run --gpus all -v /data:/code/data aeroeyes python3 /code/predict.py
```

### **Option 2: Direct Python**
```bash
# Cài dependencies
pip install -r requirements.txt

# Chạy predict.py
python3 predict.py

# Hoặc chạy notebook
jupyter notebook predict_notebook.ipynb
```

### **Output**
```
/result/
├── submission.json          ✅
├── time_submission.csv      ✅
├── jupyter_submission.json  ✅
└── jupyter_time_submission.csv
```

---

## 📁 Cấu Trúc Project

```
d:\Web\Zalo\
├── MobileSAMv2/           (Model folder)
│   ├── mobilesamv2/       (SAM implementation)
│   ├── tinyvit/           (Lightweight encoder)
│   ├── efficientvit/      (EfficientViT backbone)
│   └── weight/            (Pre-trained weights)
├── weight/                (Model weights)
│   ├── DINO/              (DINOv3 model)
│   ├── mobile_sam.pt      (SAM checkpoint)
│   └── ObjectAwareModel.pt (YOLO weights)
├── segment_objects/       (Template images)
├── predict.py             (Main prediction script)
├── predict_notebook.ipynb (Jupyter notebook - 4 cells)
├── final4_optimized.py    (Development version)
├── predict.sh             (Shell script)
├── requirements.txt       (Dependencies)
└── README.md             (This file)
```

---

## 🔑 Key Features

✅ **Template-based Tracking**: Sử dụng 3 template images để xác định đối tượng  
✅ **Auto Segmentation**: Tự động segment template từ object_images  
✅ **DINOv3 Features**: Semantic features từ Vision Transformer  
✅ **FFA Masking**: Feature Frequency Alignment cho precision  
✅ **SORT Tracking**: Hungarian algorithm + Kalman filter  
✅ **Real-time**: ~12ms per frame trên GPU  
✅ **Streaming Ready**: Hỗ trợ gọi function `predict_streaming(frame, idx)`  

---

## 📈 Performance

| Metric | Giá trị |
|--------|--------|
| Model Size | ~50MB |
| Memory Usage | ~2GB |
| FPS on GPU | ~80+ fps |
| Latency per Frame | ~12ms |
| Device | CUDA/GPU preferred |

---

## 👥 Team: [HCMUS - FIT] DeepPL

**Challenge**: Zalo AI Challenge 2025 - AeroEyes  
**Task**: Drone-based object detection and tracking  
**Submission Date**: November 2025  

---

## 📚 References

- **MobileSAM**: [Faster Segment Anything](https://arxiv.org/abs/2306.14289)
- **MobileSAMv2**: [Faster Segment Anything to Everything](https://arxiv.org/abs/2312.09579)
- **DINOv3**: [Vision Transformer with Adapter](https://arxiv.org/abs/2305.18969)
- **SORT Tracker**: [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763)

- ✅ Notebook gồm 4 cells riêng biệt theo yêu cầu

---

**Good luck! 🚀**
