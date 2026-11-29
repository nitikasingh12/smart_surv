"""
AI-Powered Smart Surveillance and Object Detection System
==========================================================
Integrated Computer Vision project covering:
 1. Image Processing      (load, resize, grayscale, CLAHE enhancement)
 2. Image Segmentation    (Canny edges, Otsu threshold, contours, K-Means)
 3. Feature Extraction    (HOG descriptor + HOG people detector, ORB keypoints)
 4. Face Detection        (Viola-Jones / Haar Cascade)
 5. Object Detection      (YOLO via Ultralytics)
 6. Motion Detection      (MOG2 background subtraction + Farneback optical flow)
 7. Object Tracking       (YOLO + ByteTrack IDs with motion trails)
 8. OCR                   (Tesseract on frames)
 9. Dashboard             (6-panel live mosaic video + Matplotlib summary report)

Install:
    pip install opencv-python numpy matplotlib scikit-learn ultralytics pytesseract
    # Tesseract engine:
    #   Colab / Ubuntu : apt-get install -y tesseract-ocr
    #   Windows        : https://github.com/UB-Mannheim/tesseract/wiki
    #   macOS          : brew install tesseract

Usage:
    python smart_surveillance.py --source photo.jpg
    python smart_surveillance.py --source video.mp4 --out output
    python smart_surveillance.py --source 0              # webcam (needs a display)
    python smart_surveillance.py --source video.mp4 --show --kmeans
"""

import argparse
import os
from collections import defaultdict, deque

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # works in Colab/headless; images are saved to disk
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

try:
    import pytesseract
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

PANEL_W, PANEL_H = 426, 240  # each dashboard tile


# --------------------------------------------------------------------------
# 1. IMAGE PROCESSING
# --------------------------------------------------------------------------
def preprocess(frame, width=640):
    """Resize (keeping aspect ratio), convert to grayscale, enhance with CLAHE."""
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (width, int(h * width / w)))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return frame, gray, enhanced


# --------------------------------------------------------------------------
# 2. IMAGE SEGMENTATION
# --------------------------------------------------------------------------
def segment(frame, enhanced, use_kmeans=False, min_area=800):
    """Edges + Otsu threshold + contour-based object segmentation."""
    blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blur, 80, 160)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    out = frame.copy()
    if use_kmeans:  # K-Means colour segmentation on a tiny copy (scikit-learn)
        small = cv2.resize(frame, (64, 36)).reshape(-1, 3).astype(np.float32)
        km = KMeans(n_clusters=4, n_init=1, random_state=0).fit(small)
        seg = km.cluster_centers_[km.labels_].reshape(36, 64, 3).astype(np.uint8)
        out = cv2.resize(seg, (frame.shape[1], frame.shape[0]),
                         interpolation=cv2.INTER_NEAREST)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [c for c in contours if cv2.contourArea(c) > min_area]
    cv2.drawContours(out, big, -1, (0, 255, 0), 2)
    out[edges > 0] = (0, 0, 255)  # edges in red
    return out, len(big)


# --------------------------------------------------------------------------
# 3. FEATURE EXTRACTION
# --------------------------------------------------------------------------
class FeatureExtractor:
    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.orb = cv2.ORB_create(nfeatures=300)

    def hog_vector(self, gray):
        """Global 3780-dim HOG feature vector (usable with sklearn classifiers)."""
        return self.hog.compute(cv2.resize(gray, (64, 128))).flatten()

    def run(self, frame, gray):
        out = frame.copy()
        kps = self.orb.detect(gray, None)
        out = cv2.drawKeypoints(out, kps, None, color=(255, 200, 0))
        rects, _ = self.hog.detectMultiScale(gray, winStride=(8, 8), scale=1.05)
        for (x, y, w, h) in rects:
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 255), 2)
        return out, len(kps), len(rects)


# --------------------------------------------------------------------------
# 4. FACE DETECTION (Viola-Jones / Haar Cascade)
# --------------------------------------------------------------------------
class FaceDetector:
    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError(
                f"Haar cascade not found at {path}. Install OpenCV 4.x: "
                "pip install 'opencv-python>=4.8,<5'")

    def detect(self, gray):
        return self.cascade.detectMultiScale(gray, scaleFactor=1.1,
                                             minNeighbors=5, minSize=(40, 40))


# --------------------------------------------------------------------------
# 6. MOTION DETECTION
# --------------------------------------------------------------------------
class MotionDetector:
    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32,
                                                     detectShadows=True)
        self.prev_gray = None

    def background_subtraction(self, frame):
        mask = self.bg.apply(frame)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)  # drop shadows
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
        return mask

    def optical_flow(self, gray):
        """Dense Farneback flow -> HSV colour visualisation + mean magnitude."""
        if self.prev_gray is None:
            self.prev_gray = gray
            return np.zeros((*gray.shape, 3), np.uint8), 0.0
        flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None,
                                            0.5, 3, 15, 3, 5, 1.2, 0)
        self.prev_gray = gray
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros((*gray.shape, 3), np.uint8)
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), float(mag.mean())


# --------------------------------------------------------------------------
# 5 + 7. OBJECT DETECTION (YOLO) AND TRACKING (ByteTrack)
# --------------------------------------------------------------------------
class ObjectTracker:
    def __init__(self, weights="yolov8n.pt", conf=0.4):
        if not HAS_YOLO:
            raise ImportError("Install ultralytics: pip install ultralytics")
        self.model = YOLO(weights)
        self.conf = conf
        self.trails = defaultdict(lambda: deque(maxlen=30))

    def run(self, frame, tracking=True):
        if tracking:
            res = self.model.track(frame, persist=True, conf=self.conf, verbose=False)[0]
        else:
            res = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        out, counts = frame.copy(), defaultdict(int)
        boxes = res.boxes
        ids = boxes.id.int().tolist() if (tracking and boxes.id is not None) else [None] * len(boxes)
        for box, tid in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            name = res.names[int(box.cls[0])]
            counts[name] += 1
            label = f"{name} {float(box.conf[0]):.2f}" + (f" #{tid}" if tid is not None else "")
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(out, label, (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            if tid is not None:
                self.trails[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))
                pts = np.array(self.trails[tid], np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [pts], False, (0, 255, 255), 2)
        return out, dict(counts)


# --------------------------------------------------------------------------
# 8. OCR
# --------------------------------------------------------------------------
def extract_text(gray):
    if not HAS_OCR:
        return ""
    try:
        proc = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        proc = cv2.threshold(proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        text = pytesseract.image_to_string(proc, config="--psm 6")
        return " ".join(text.split())
    except Exception as e:  # Tesseract engine missing, etc.
        return f"[OCR unavailable: {e}]"


# --------------------------------------------------------------------------
# 9. DASHBOARD
# --------------------------------------------------------------------------
def tile(img, title):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (PANEL_W, PANEL_H))
    cv2.rectangle(img, (0, 0), (PANEL_W, 20), (30, 30, 30), -1)
    cv2.putText(img, title, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def make_dashboard(panels):
    rows = [np.hstack(panels[i:i + 3]) for i in (0, 3)]
    return np.vstack(rows)


class SmartSurveillance:
    def __init__(self, weights="yolov8n.pt", ocr_every=30, use_kmeans=False):
        self.tracker = ObjectTracker(weights)
        self.faces = FaceDetector()
        self.features = FeatureExtractor()
        self.motion = MotionDetector()
        self.ocr_every = ocr_every
        self.use_kmeans = use_kmeans
        self.last_text = ""
        self.stats = {"frame": [], "objects": [], "faces": [], "motion": [],
                      "flow": [], "classes": defaultdict(int)}

    def process(self, raw, idx, tracking=True):
        frame, gray, enhanced = preprocess(raw)                        # 1
        seg_img, n_seg = segment(frame, enhanced, self.use_kmeans)     # 2
        feat_img, n_kp, n_people = self.features.run(frame, enhanced)  # 3
        det_img, counts = self.tracker.run(frame, tracking)            # 5, 7
        faces = self.faces.detect(enhanced)                            # 4
        for (x, y, w, h) in faces:
            cv2.rectangle(det_img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(det_img, "face", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 0, 0), 2)
        mask = self.motion.background_subtraction(frame)               # 6
        flow_img, flow_mag = self.motion.optical_flow(gray)
        motion_ratio = float(np.count_nonzero(mask)) / mask.size
        if idx % self.ocr_every == 0:                                  # 8
            self.last_text = extract_text(gray)

        if motion_ratio > 0.02:
            cv2.putText(det_img, "MOTION DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        ocr_img = feat_img.copy()
        cv2.putText(ocr_img, f"OCR: {self.last_text[:45] or '-'}",
                    (8, ocr_img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 2)

        s = self.stats
        s["frame"].append(idx)
        s["objects"].append(sum(counts.values()))
        s["faces"].append(len(faces))
        s["motion"].append(motion_ratio)
        s["flow"].append(flow_mag)
        for k, v in counts.items():
            s["classes"][k] = max(s["classes"][k], v)

        panels = [
            tile(det_img, f"YOLO+Track | objs:{sum(counts.values())} faces:{len(faces)}"),
            tile(enhanced, "Grayscale + CLAHE"),
            tile(seg_img, f"Segmentation | regions:{n_seg}"),
            tile(mask, f"Motion (MOG2) {motion_ratio * 100:.1f}%"),
            tile(flow_img, f"Optical flow {flow_mag:.2f}"),
            tile(ocr_img, f"ORB:{n_kp} HOG people:{n_people} + OCR"),
        ]
        return make_dashboard(panels)

    def report(self, path):
        s = self.stats
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        ax[0, 0].plot(s["frame"], s["objects"], label="objects")
        ax[0, 0].plot(s["frame"], s["faces"], label="faces")
        ax[0, 0].set_title("Detections per frame"); ax[0, 0].legend()
        ax[0, 1].plot(s["frame"], np.array(s["motion"]) * 100, color="red")
        ax[0, 1].set_title("Foreground area (%) - background subtraction")
        ax[1, 0].plot(s["frame"], s["flow"], color="green")
        ax[1, 0].set_title("Mean optical-flow magnitude")
        if s["classes"]:
            ax[1, 1].bar(s["classes"].keys(), s["classes"].values())
        ax[1, 1].set_title("Max instances per class"); ax[1, 1].tick_params(axis="x", rotation=45)
        for a in ax.flat:
            a.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", required=True, help="image path, video path, or 0 for webcam")
    ap.add_argument("--out", default="output", help="output folder")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--ocr-every", type=int, default=30, help="run OCR every N frames")
    ap.add_argument("--kmeans", action="store_true", help="add K-Means colour segmentation")
    ap.add_argument("--show", action="store_true", help="live window (not for Colab)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    system = SmartSurveillance(a.weights, a.ocr_every, a.kmeans)
    src = int(a.source) if a.source.isdigit() else a.source

    # ---- single image ----
    if isinstance(src, str) and src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        img = cv2.imread(src)
        if img is None:
            raise FileNotFoundError(src)
        board = system.process(img, 0, tracking=False)
        cv2.imwrite(os.path.join(a.out, "dashboard.png"), board)
        print("Saved", os.path.join(a.out, "dashboard.png"))
        print("OCR text:", system.last_text or "(none)")
        return

    # ---- video / webcam ----
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = cv2.VideoWriter(os.path.join(a.out, "dashboard.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (PANEL_W * 3, PANEL_H * 2))
    idx = 0
    while True:
        ok, raw = cap.read()
        if not ok or (a.max_frames and idx >= a.max_frames):
            break
        board = system.process(raw, idx)
        writer.write(board)
        if idx % 60 == 0:
            cv2.imwrite(os.path.join(a.out, f"frame_{idx:05d}.png"), board)  # screenshots
        if a.show:
            cv2.imshow("Smart Surveillance", board)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        idx += 1
    cap.release(); writer.release(); cv2.destroyAllWindows()
    system.report(os.path.join(a.out, "report.png"))
    print(f"Done. {idx} frames processed. Results in '{a.out}/'")


if __name__ == "__main__":
    main()
