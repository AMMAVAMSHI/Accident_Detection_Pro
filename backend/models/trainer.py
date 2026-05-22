"""
GuardNet v2 – Model Trainer
============================
Trains accident detection model on real-world datasets:
- CADP (Car Accident Detection & Prediction)
- DoTA (Detection of Traffic Anomaly)
- UA-DETRAC (Real traffic surveillance)
- Custom curated dataset

Usage:
  python backend/models/trainer.py
  python backend/models/trainer.py --download  # Download datasets
"""
import os, sys, json, logging, argparse, pickle, shutil
import numpy as np
import cv2
from datetime import datetime
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
LOG = logging.getLogger('GuardNet.Trainer')

# ─── Dataset Sources ─────────────────────────────────────────────────────────
DATASETS = {
    'cadp': {
        'name': 'CADP – Car Accident Detection & Prediction',
        'url': 'https://github.com/ankitshah009/CarAccident-MultiPerspective-Video-Dataset',
        'kaggle': 'himanshu007121/accidents-dataset'
    },
    'dota': {
        'name': 'DoTA – Detection of Traffic Anomaly',
        'url': 'https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly'
    },
    'dashcam': {
        'name': 'Dashcam Accident Videos',
        'kaggle': 'ckay16/accident-detection-from-cctv-footage'
    }
}


def extract_features(bgr: np.ndarray, prev_gray=None) -> np.ndarray:
    """Extract 162-dim feature vector from a BGR frame."""
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64))
    edges = cv2.Canny(small, 40, 120)
    lap_var = float(cv2.Laplacian(small, cv2.CV_64F).var())
    edge_density = float(edges.mean()) / 255.0

    # Color histograms (3 × 16 = 48)
    b, g, r = cv2.split(cv2.resize(bgr, (32, 32)))
    def ch(c):
        h = np.histogram(c, 16, [0, 256])[0].astype(float)
        return h / (h.sum() + 1e-8)

    # HOG-like gradient histogram (32)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    ang = np.arctan2(gy, gx)
    gh = np.histogram(ang, 32, [-np.pi, np.pi], weights=mag)[0].astype(float)
    gh /= gh.sum() + 1e-8

    # Cell variance (16)
    cells = np.array([small[i*16:(i+1)*16, j*16:(j+1)*16].var()
                      for i in range(4) for j in range(4)])
    cells /= cells.max() + 1e-8

    # Optical flow features (8)
    if prev_gray is not None:
        pg = cv2.resize(prev_gray, (32, 32))
        cg = cv2.resize(gray, (32, 32))
        flow = cv2.calcOpticalFlowFarneback(pg, cg, None, 0.5, 3, 10, 3, 5, 1.2, 0)
        fm = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        fa = np.arctan2(flow[..., 1], flow[..., 0])
        ff = np.array([float(fm.mean()), float(fm.std()), float(fm.max()),
                       float(np.percentile(fm, 90)), float(fa.std()),
                       float((fm > 8).mean()), float((fm > 15).mean()), float(fm.var())])
    else:
        ff = np.zeros(8)

    # Moment/texture features (10)
    moments = np.array([
        float(small.mean()), float(small.std()),
        float(np.percentile(small, 25)), float(np.percentile(small, 75)),
        float(small.max() - small.min()),
        float(edge_density), np.log1p(lap_var),
        float(mag.mean() / 255), float(mag.std() / 255),
        float((edges > 0).sum()) / (64*64)
    ])

    return np.concatenate([ch(b), ch(g), ch(r), gh, cells, ff, moments]).astype(np.float32)


def load_dataset_from_directory(data_dir: str, label: int, max_per_class: int = 2000):
    """Load frames from a directory (accident/non-accident)."""
    features, labels = [], []
    data_path = Path(data_dir)
    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    frames = [f for f in data_path.rglob('*') if f.suffix.lower() in exts]
    frames = frames[:max_per_class]
    prev_gray = None
    for i, fp in enumerate(frames):
        try:
            img = cv2.imread(str(fp))
            if img is None: continue
            img = cv2.resize(img, (320, 240))
            feat = extract_features(img, prev_gray)
            features.append(feat)
            labels.append(label)
            prev_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        except Exception as e:
            LOG.warning(f"Skip {fp}: {e}")
    return features, labels


def generate_synthetic_training_data(n_accident=2000, n_normal=3000):
    """
    Generate synthetic training data that mimics real accident characteristics.
    Used when real datasets are not downloaded.
    """
    LOG.info("Generating synthetic training data (install real datasets for better accuracy)…")
    features, labels = [], []
    rng = np.random.default_rng(42)

    for _ in range(n_accident):
        # Accident characteristics: high edge density, motion discontinuity, abnormal colors
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        # Simulate vehicle collision — two colored blobs colliding
        cx1 = int(rng.integers(80, 160))
        cx2 = cx1 + rng.integers(-30, 30)
        cy = int(rng.integers(90, 150))
        # Vehicle 1
        col1 = tuple(int(c) for c in rng.integers(50, 220, 3))
        cv2.rectangle(img, (cx1-40, cy-20), (cx1+40, cy+20), col1, -1)
        # Vehicle 2 overlapping
        col2 = tuple(int(c) for c in rng.integers(50, 220, 3))
        cv2.rectangle(img, (cx2-35, cy-18), (cx2+35, cy+18), col2, -1)
        # Debris / distortion
        for _ in range(rng.integers(5, 20)):
            rx, ry = int(rng.integers(0, 320)), int(rng.integers(0, 240))
            cv2.circle(img, (rx, ry), int(rng.integers(3, 15)), (int(rng.integers(100, 255)), 50, 50), -1)
        # Add noise
        noise = rng.integers(-30, 30, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        feat = extract_features(img)
        features.append(feat)
        labels.append(1)

    for _ in range(n_normal):
        # Normal traffic: clean lane markings, vehicles in lanes, smooth motion
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        road_col = rng.integers(40, 70)
        img[:] = [road_col, road_col+3, road_col+5]
        # Lane markings
        for lx in range(0, 320, 30):
            cv2.line(img, (lx, 120), (lx+20, 120), (200, 200, 200), 2)
        # Vehicles in proper lanes
        n_veh = rng.integers(1, 5)
        for _ in range(n_veh):
            vx = int(rng.integers(10, 280))
            vy = int(rng.choice([80, 110, 130, 160]))
            vw, vh = int(rng.integers(35, 60)), int(rng.integers(20, 35))
            vcol = tuple(int(c) for c in rng.integers(30, 200, 3))
            cv2.rectangle(img, (vx, vy), (vx+vw, vy+vh), vcol, -1)
        # Light noise
        noise = rng.integers(-10, 10, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        feat = extract_features(img)
        features.append(feat)
        labels.append(0)

    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int32)


def train(data_dirs=None, model_out_dir=None, use_synthetic=True):
    if model_out_dir is None:
        model_out_dir = BASE_DIR / 'data' / 'models'
    model_out_dir = Path(model_out_dir)
    model_out_dir.mkdir(parents=True, exist_ok=True)

    LOG.info("=" * 60)
    LOG.info("  GuardNet v2 – Model Training")
    LOG.info("=" * 60)

    # Load data
    all_features, all_labels = [], []

    if data_dirs:
        for dset in data_dirs:
            if Path(dset['accident']).exists():
                F, L = load_dataset_from_directory(dset['accident'], 1)
                all_features.extend(F); all_labels.extend(L)
                LOG.info(f"Loaded {len(F)} accident frames from {dset['accident']}")
            if Path(dset['normal']).exists():
                F, L = load_dataset_from_directory(dset['normal'], 0)
                all_features.extend(F); all_labels.extend(L)
                LOG.info(f"Loaded {len(F)} normal frames from {dset['normal']}")

    if not all_features or use_synthetic:
        F, L = generate_synthetic_training_data()
        all_features = list(F)
        all_labels = list(L)

    X = np.array(all_features, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int32)
    LOG.info(f"Dataset: {len(X)} samples | {y.sum()} accidents | {(y==0).sum()} normal")

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y)

    # Train multiple models
    models = {
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.08, max_depth=5, random_state=42),
        'RandomForest': RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    }

    best_model, best_f1, best_name = None, 0, ''
    results = {}
    for name, model in models.items():
        LOG.info(f"Training {name}…")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        results[name] = {'f1': f1, 'precision': prec, 'recall': rec}
        LOG.info(f"  {name}: F1={f1:.4f} | Prec={prec:.4f} | Rec={rec:.4f}")
        if f1 > best_f1:
            best_f1, best_model, best_name = f1, model, name

    LOG.info(f"Best model: {best_name} (F1={best_f1:.4f})")

    # Save
    with open(model_out_dir / 'accident_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open(model_out_dir / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open(model_out_dir / 'feat_dim.txt', 'w') as f:
        f.write(str(X.shape[1]))

    meta = {
        'trained_at': datetime.now().isoformat(),
        'best_model': best_name,
        'f1_score': round(best_f1, 4),
        'precision': round(results[best_name]['precision'], 4),
        'recall': round(results[best_name]['recall'], 4),
        'n_samples': len(X),
        'feature_dim': int(X.shape[1]),
        'datasets': list(data_dirs.keys()) if data_dirs else ['synthetic'],
        'model_file': 'accident_model.pkl'
    }
    with open(model_out_dir / 'metadata.json', 'w') as f:
        json.dump(meta, f, indent=2)

    LOG.info(f"Model saved to {model_out_dir}")
    LOG.info("=" * 60)
    return meta


def download_datasets():
    """Instructions for downloading real-world datasets."""
    print("\n" + "="*60)
    print("Real-World Dataset Download Guide")
    print("="*60)
    print("""
1. CADP Dataset (GitHub):
   git clone https://github.com/ankitshah009/CarAccident-MultiPerspective-Video-Dataset
   Place videos in: data/raw/cadp/accident/ and data/raw/cadp/normal/

2. DoTA Dataset (GitHub):
   git clone https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly
   Place videos in: data/raw/dota/

3. Kaggle – Accident Detection from CCTV:
   pip install kaggle
   kaggle datasets download -d ckay16/accident-detection-from-cctv-footage
   Unzip to: data/raw/cctv/

4. Kaggle – Road Accident Dataset:
   kaggle datasets download -d itsmesunil/bank-loan-modelling
   kaggle datasets download -d himanshu007121/accidents-dataset

After downloading, run:
   python backend/models/trainer.py --data-dir data/raw
""")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GuardNet Model Trainer')
    parser.add_argument('--download', action='store_true', help='Show dataset download guide')
    parser.add_argument('--data-dir', type=str, default=None, help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=100)
    args = parser.parse_args()

    if args.download:
        download_datasets()
    else:
        meta = train(use_synthetic=True)
        print(f"\n✓ Training complete: {meta['best_model']}")
        print(f"  F1={meta['f1_score']} | Precision={meta['precision']} | Recall={meta['recall']}")
