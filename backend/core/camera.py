"""
GuardNet v3 – Camera Manager
==============================
Real camera sources ONLY:
  - Webcam (index 0,1,2…)  →  your PC/laptop camera
  - RTSP / HTTP IP camera  →  real CCTV
  - Video file             →  mp4/avi for playback
  - 'nosignal'             →  static No-Signal screen (NO animation)

NO synthetic animated traffic. If no source is available → No Signal.
"""
import cv2, numpy as np, threading, queue, time, logging, os
from datetime import datetime

LOG = logging.getLogger('GuardNet.Camera')

# ─── No-Signal Frame Generator ───────────────────────────────────────────────
def make_nosignal_frame(cam_id: str, cam_name: str, w=1280, h=720) -> np.ndarray:
    """
    Returns a realistic 'No Signal' static frame like a real CCTV monitor.
    Shows scanlines, static noise, and camera info. NO vehicles, NO animation.
    """
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    # Random static noise background
    rng = np.random.default_rng(int(time.time() * 10) % 100000)
    noise = rng.integers(0, 30, (h, w, 3), dtype=np.uint8)
    frame = noise.astype(np.uint8)

    # Dark overlay
    frame = (frame * 0.25).astype(np.uint8)

    # CRT scanlines
    for y in range(0, h, 4):
        frame[y] = (frame[y] * 0.5).astype(np.uint8)

    # Center "NO SIGNAL" text box
    box_w, box_h = 480, 180
    bx = (w - box_w) // 2
    by = (h - box_h) // 2
    cv2.rectangle(frame, (bx, by), (bx+box_w, by+box_h), (20, 20, 20), -1)
    cv2.rectangle(frame, (bx, by), (bx+box_w, by+box_h), (60, 60, 60), 2)

    # NO SIGNAL text
    cv2.putText(frame, "NO SIGNAL", (bx+60, by+80),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (180, 180, 180), 3)
    cv2.putText(frame, "Camera not connected", (bx+70, by+120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 100, 100), 1)
    cv2.putText(frame, f"Configure source in Add Camera", (bx+70, by+148),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 80, 80), 1)

    # Camera ID badge top-left
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    cv2.rectangle(frame, (0, 0), (w, 36), (0, 0, 0), -1)
    cv2.putText(frame, f"{cam_id}  |  {cam_name}  |  {ts}  |  NO SIGNAL",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 80, 80), 1)

    # Red "disconnected" dot
    cv2.circle(frame, (w-18, 18), 7, (0, 0, 180), -1)
    cv2.putText(frame, "OFF", (w-58, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1)

    return frame


# ─── Camera Worker ─────────────────────────────────────────────────────────────
class CameraWorker:
    """
    Manages a single camera source in a background thread.
    Uses a LATEST-FRAME pattern (not a queue) so the stream is
    always fresh — no accumulation lag.
    """

    def __init__(self, cam_id: str, config: dict):
        self.cam_id   = cam_id
        self.config   = config
        self._running = False
        self._cap     = None
        self._thread  = None
        self.status   = 'STOPPED'
        # Latest frame storage — always returns the most recent frame, never stale
        self._latest_frame = None
        self._frame_lock   = threading.Lock()
        self._nosignal_frame = make_nosignal_frame(
            cam_id, config.get('name', cam_id))

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def get_frame(self) -> np.ndarray:
        """Return the latest frame immediately — never blocks."""
        with self._frame_lock:
            return self._latest_frame

    def _set_frame(self, frame: np.ndarray):
        """Store latest frame, replacing any previous."""
        with self._frame_lock:
            self._latest_frame = frame

    def inject_accident(self):
        pass

    # ── internal ──────────────────────────────────────────────────────────────
    def _run(self):
        source = self.config.get('source', 'nosignal')
        LOG.info(f"[{self.cam_id}] Starting source: {repr(source)}")

        if source in ('nosignal', '', None):
            self._run_nosignal()
        elif source in ('webcam', 0) or (isinstance(source, int) and source >= 0):
            idx = 0 if source == 'webcam' else int(source)
            self._run_webcam(idx)
        elif isinstance(source, str) and (
                source.startswith('rtsp://') or source.startswith('rtsps://') or
                source.startswith('http://') or source.startswith('https://')):
            self._run_rtsp(source)
        elif isinstance(source, str) and os.path.isfile(source):
            self._run_file(source)
        else:
            LOG.warning(f"[{self.cam_id}] Unknown source {repr(source)}, showing No Signal")
            self._run_nosignal()

    def _run_nosignal(self):
        self.status = 'NO_SIGNAL'
        last_refresh = 0
        frame = self._nosignal_frame.copy()
        while self._running:
            now = time.time()
            if now - last_refresh >= 2.0:
                frame = make_nosignal_frame(
                    self.cam_id, self.config.get('name', self.cam_id))
                last_refresh = now
            self._set_frame(frame)
            time.sleep(0.5)  # No-signal only needs 2fps — saves CPU

    def _run_webcam(self, idx: int = 0):
        self.status = 'CONNECTING'
        # Try DirectShow on Windows for lower latency, fallback to default
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == 'nt' else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)  # fallback without backend hint
        if not cap.isOpened():
            LOG.warning(f"[{self.cam_id}] Webcam {idx} not available → No Signal")
            self._run_nosignal()
            return

        # Lower resolution = faster capture + processing = smoother stream
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # Minimal buffer — always fresh frames

        self._cap   = cap
        self.status = 'ONLINE_WEBCAM'
        LOG.info(f"[{self.cam_id}] Webcam {idx} opened @ 640x480 ✓")

        fail_count = 0
        while self._running:
            ret, frame = cap.read()
            if not ret:
                fail_count += 1
                if fail_count > 60:
                    LOG.warning(f"[{self.cam_id}] Webcam read failed repeatedly → No Signal")
                    cap.release()
                    self._run_nosignal()
                    return
                time.sleep(0.05)
                continue
            fail_count = 0
            # Store immediately — no sleep, capture as fast as possible
            self._set_frame(frame)
        cap.release()

    def _run_rtsp(self, url: str):
        """Connect to an RTSP or HTTP camera stream."""
        self.status = 'CONNECTING'
        LOG.info(f"[{self.cam_id}] Connecting RTSP: {url}")

        reconnect_wait = 5
        while self._running:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                LOG.warning(f"[{self.cam_id}] RTSP failed, retry in {reconnect_wait}s")
                self.status = 'RECONNECTING'
                for _ in range(reconnect_wait * 5):
                    if not self._running: return
                    self._set_frame(make_nosignal_frame(
                        self.cam_id, self.config.get('name', self.cam_id)))
                    time.sleep(0.2)
                continue

            self._cap   = cap
            self.status = 'ONLINE_RTSP'
            fail_count  = 0
            LOG.info(f"[{self.cam_id}] RTSP connected ✓")

            while self._running:
                ret, frame = cap.read()
                if not ret:
                    fail_count += 1
                    if fail_count > 10:
                        LOG.warning(f"[{self.cam_id}] RTSP stream dropped")
                        self.status = 'RECONNECTING'
                        break
                    time.sleep(0.05)
                    continue
                fail_count = 0
                self._set_frame(frame)
            cap.release()

            if self._running:
                LOG.info(f"[{self.cam_id}] Reconnecting in {reconnect_wait}s…")
                time.sleep(reconnect_wait)

    def _run_file(self, path: str):
        """Play a video file in a loop."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            LOG.warning(f"[{self.cam_id}] Cannot open file: {path} → No Signal")
            self._run_nosignal()
            return

        fps_native = cap.get(cv2.CAP_PROP_FPS) or 25
        fps_target = self.config.get('fps', fps_native)
        interval   = 1.0 / fps_target
        self._cap  = cap
        self.status = 'ONLINE_FILE'
        LOG.info(f"[{self.cam_id}] Video file: {os.path.basename(path)} @ {fps_native:.0f}fps")

        while self._running:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            self._set_frame(frame)
            time.sleep(max(0, interval - (time.time() - t0)))
        cap.release()
