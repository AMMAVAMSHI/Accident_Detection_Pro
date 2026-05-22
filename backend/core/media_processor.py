"""
GuardNet v2 – Media Upload Processor
======================================
Processes uploaded videos and images for accident detection
"""
import cv2, numpy as np, os, logging, time
from datetime import datetime
from typing import Optional, Tuple, List

LOG = logging.getLogger('GuardNet.Media')
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class MediaProcessor:
    def __init__(self, pipeline_factory):
        """
        pipeline_factory: callable(cam_id, config) -> DetectionPipeline
        """
        self._pipeline_factory = pipeline_factory
        self._upload_dir = os.path.join(BASE_DIR, 'uploads')
        self._ev_dir = os.path.join(BASE_DIR, 'evidence')
        os.makedirs(self._upload_dir, exist_ok=True)
        os.makedirs(self._ev_dir, exist_ok=True)

    def process_video(self, video_path: str, filename: str, lat=17.385, lon=78.486,
                       location_name='Uploaded Video', progress_cb=None) -> List[dict]:
        """
        Process uploaded video file frame by frame.
        Returns list of detected accident events.
        """
        LOG.info(f"[Media] Processing video: {filename}")
        cam_id = 'UPLOAD'
        config = {'name': location_name, 'lat': lat, 'lon': lon, 'fps': 25}
        pipeline = self._pipeline_factory(cam_id, config)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        events = []
        frame_n = 0
        processed_frames = []  # Save some frames for result preview

        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_n += 1

            # Process every 3rd frame for performance
            if frame_n % 3 != 0:
                continue

            try:
                annotated, event = pipeline.process(frame)
                if event:
                    events.append(event)
                    processed_frames.append((frame_n, annotated.copy()))

                # Save sample frames for preview (every 30 processed frames)
                if frame_n % 90 == 0:
                    processed_frames.append((frame_n, annotated.copy()))
                    if len(processed_frames) > 20:
                        processed_frames = processed_frames[-20:]

                if progress_cb and frame_n % 30 == 0:
                    progress = int(frame_n / max(total_frames, 1) * 100)
                    progress_cb(progress, frame_n, total_frames, len(events))

            except Exception as e:
                LOG.error(f"[Media] Frame {frame_n} error: {e}")

        cap.release()
        LOG.info(f"[Media] Video done: {frame_n} frames, {len(events)} events")

        # Save preview image (last accident frame or last frame)
        preview_path = None
        if processed_frames:
            _, pf = processed_frames[-1]
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            preview_path = os.path.join(self._ev_dir, f'upload_preview_{ts}.jpg')
            cv2.imwrite(preview_path, pf, [cv2.IMWRITE_JPEG_QUALITY, 85])

        return events, preview_path, frame_n

    def process_image(self, image_path: str, filename: str,
                      lat=17.385, lon=78.486, location_name='Uploaded Image') -> dict:
        """
        Process a single uploaded image.
        Returns detection result dict.
        """
        LOG.info(f"[Media] Processing image: {filename}")
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Cannot read image: {image_path}")

        # Resize if too large
        h, w = frame.shape[:2]
        if w > 1920:
            scale = 1920 / w
            frame = cv2.resize(frame, (1920, int(h*scale)))

        cam_id = 'IMG_UPLOAD'
        config = {'name': location_name, 'lat': lat, 'lon': lon}
        pipeline = self._pipeline_factory(cam_id, config)

        # Run multiple passes for better detection
        best_event = None
        best_conf = 0
        annotated = frame.copy()

        for _ in range(3):
            annotated, event = pipeline.process_image(frame)
            if event and event['confidence'] > best_conf:
                best_event = event
                best_conf = event['confidence']

        # Save annotated image
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_path = os.path.join(self._ev_dir, f'img_result_{ts}.jpg')
        cv2.imwrite(out_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])

        dets = len(pipeline.tracker._tracks)
        return {
            'event': best_event,
            'accident_detected': best_event is not None,
            'vehicles_detected': dets,
            'confidence': best_conf,
            'annotated_path': out_path,
            'stats': pipeline.stats
        }

    def allowed_video(self, filename: str) -> bool:
        ext = filename.rsplit('.',1)[-1].lower() if '.' in filename else ''
        return ext in {'mp4','avi','mov','mkv','webm','flv','wmv','m4v'}

    def allowed_image(self, filename: str) -> bool:
        ext = filename.rsplit('.',1)[-1].lower() if '.' in filename else ''
        return ext in {'jpg','jpeg','png','bmp','webp','tiff'}
