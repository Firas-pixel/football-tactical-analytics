# football-tactical-analytics
End-to-end football tracking, pass detection, and 2D tactical replay using computer vision and K-Means clustering.
# Football Tactical Analytics

An end-to-end computer vision and machine learning pipeline for football match analysis: **object detection (YOLOv11)**, **multi-object tracking (ByteTrack)**, **ball trajectory recovery**, **unsupervised team clustering (K-Means)**, and an **interactive 2D Pygame tactical replay viewer**.

Built from scratch to mirror industry ML engineering workflows while applying core data preprocessing, evaluation, and unsupervised learning principles.

---

## Pipeline Overview

1. **Dataset & EDA (`src/eda_dataset.py`)** — Validate YOLO annotations, inspect class imbalance, and verify split stratification.
2. **Object Detection (`notebooks/02_train_yolov11.ipynb`)** — Fine-tune `yolo11m.pt` on a Tesla T4 GPU in Google Colab to detect `ball`, `goalkeeper`, `player`, and `referee`.
3. **Tracking & Ball Recovery (`notebooks/03_tracking_and_ball_interpolation.ipynb`)** — Track objects across frames with ByteTrack, filter impossible pixel-jump outliers, and linearly interpolate missing ball coordinates.
4. **Team Assignment (`notebooks/04_team_clustering.ipynb`)** — Extract center-torso crops, mask green pitch pixels in HSV space, and cluster players into two teams in CIELAB space with K-Means + per-track majority voting.
5. **Tactical Replay Viewer (`src/viewer/replay_viewer.py`)** — Interactive local 2D pitch viewer built with `pygame-ce` and `pandas`.

---

## Dataset & Exploratory Data Analysis

- **Source:** [Roboflow Universe — `football-players-detection` (`v19`, `yolo11m`, 640×640)](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc)
- **License:** CC BY 4.0 (attribution to Roboflow)
- **Integrity:** 372 annotated wide-angle broadcast frames — **0 missing labels**, **0 empty labels**, **8,905 total bounding boxes**
- **Split:** Train: 298 (80%) | Valid: 49 (13%) | Test: 25 (7%)

| Class | Train | Valid | Test | Overall | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `player` | 5,955 | 973 | 499 | 7,427 | 83.4% |
| `referee` | 690 | 117 | 56 | 863 | 9.7% |
| `ball` | 258 | 45 | 24 | 327 | 3.7% |
| `goalkeeper` | 230 | 39 | 19 | 288 | 3.2% |

---

## Model Training & Validation Results (YOLOv11m)

Fine-tuned for **50 epochs** (`imgsz=640`, `batch=16`) in **0.192 hours (~11.5 min)** on a Google Colab **Tesla T4 GPU** (Ultralytics 8.4.249). Best weights (`best.pt`, 40.5 MB) are stored outside Git.

**Validation Set (49 images, 1,174 instances):**

| Class | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **all** | 1,174 | **0.908** | **0.832** | **0.846** | **0.531** |
| `player` | 973 | 0.961 | 0.984 | 0.984 | 0.736 |
| `referee` | 117 | 0.919 | 0.969 | 0.980 | 0.607 |
| `goalkeeper` | 39 | 0.920 | 0.885 | 0.932 | 0.608 |
| `ball` | 45 | 0.832 | 0.489 | 0.488 | 0.172 |

- **Inference speed (T4 GPU):** 1.1 ms preprocess, 13.2 ms inference, 1.7 ms postprocess per image.
- **Takeaway:** Overall `mAP@50` (`0.846`) masks single-frame `ball` recall (`0.489`) caused by class imbalance and small object size in wide-angle footage. Per-class metrics and post-processing are essential.

---

## Tracking, Ball Interpolation & Team Clustering

Evaluated on a 750-frame match clip (`football_clip.mp4`, 7.5 MB):

### Tracking & Ball Recovery (Stage 3)
- **Tracker:** ByteTrack (`conf=0.25`, `imgsz=640`)
- **Raw ball detection rate:** 143 / 750 frames (**19.1%**)
- **Outlier filtering (`max_jump_px=120.0`):** 1 frame removed
- **Ball coverage after linear interpolation:** **100.0%**

### Team Assignment via K-Means (Stage 4)
Initial full top-half RGB clustering produced an imbalanced 83% / 17% split due to grass and shadow bleed. Switching to a tight center-torso crop (`18%–55%` height, `22%–78%` width), HSV green-pitch masking, and median CIELAB features (down-weighting `L` by `0.5`) with per-track majority voting achieved a clean, balanced split:

- **Team 0 (dark red/maroon):** 7,844 detections (~47%) — median `RGB(134, 109, 87)`
- **Team 1 (white):** 8,742 detections (~53%) — median `RGB(195, 211, 184)`
- **Unassigned (`-1`):** 28 detections (short tracks missing sampled frames)

---

## Repository Structure

```text
football-tactical-analytics/
├── data/
│   ├── raw/                  # Local YOLO dataset (gitignored)
│   └── processed/            # Exported tracking CSVs (gitignored)
├── notebooks/
│   ├── 02_train_yolov11.ipynb
│   ├── 03_tracking_and_ball_interpolation.ipynb
│   └── 04_team_clustering.ipynb
├── outputs/                  # Local artifacts/exports (gitignored)
├── src/
│   ├── eda_dataset.py        # Dataset integrity & class balance report
│   └── viewer/
│       └── replay_viewer.py  # Interactive Pygame 2D tactical replay
├── LICENSE                   # MIT License
├── requirements.txt          # Local CPU dependencies
└── README.md
```

---

## Local Setup & Running the Replay Viewer

```powershell
# 1. Clone the repository
git clone [https://github.com/Firas-pixel/football-tactical-analytics.git](https://github.com/Firas-pixel/football-tactical-analytics.git)
cd football-tactical-analytics

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install local dependencies (uses pygame-ce for modern Python compatibility)
pip install -r requirements.txt

# 4. Run dataset EDA (after extracting the Roboflow dataset into data/raw/)
python src/eda_dataset.py

# 5. Launch the 2D tactical replay viewer (after placing tracks_with_teams.csv in data/processed/)
python src/viewer/replay_viewer.py
```

### Replay Viewer Controls
- **`SPACE`** — Play / Pause
- **`LEFT` / `RIGHT`** — Step backward / forward one frame
- **`R`** — Restart from frame 0

Dots are colored by team (`Team 0` maroon, `Team 1` white), role (`referee` yellow, `goalkeeper` cyan), and ball detection source (**yellow** = raw YOLO detection, **orange** = interpolated frame).

---

## Known Limitations & Future Improvements

- **Class imbalance & small test split:** `ball` (3.7%) and `goalkeeper` (3.2%) are heavily outnumbered, and the held-out test set contains only 25 images.
- **Long ball-interpolation gaps:** Because raw ball detection on the test clip was 19.1%, linear interpolation bridges long gaps with straight lines rather than curved passes or rebounds. Running inference at `imgsz=1280` or using a dedicated ball detector would reduce gap length.
- **Clustering edge cases:** Overlapping player bounding boxes and bright non-outfield kits (e.g., a yellow referee/goalkeeper misclassified as `player`) can be assigned to the lighter team cluster.
- **Camera coordinates vs. pitch coordinates:** The replay viewer currently normalizes raw pixel coordinates; adding a pitch keypoint homography transform would enable true metric speed, distance, and formation analysis.

---

## License & Attribution

- Code is released under the **MIT License** (see [`LICENSE`](LICENSE)).
- Dataset: Roboflow Universe `football-players-detection` (`v19`), licensed under **CC BY 4.0**.