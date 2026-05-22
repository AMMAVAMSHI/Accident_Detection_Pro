"""
GuardNet v2 – Accident Detection Engine
=========================================
Real-world pipeline: Frame → Vehicle Detection → Tracking → Accident Analysis
Works without GPU/YOLO using OpenCV motion analysis + trained ML classifier
"""
import cv2, numpy as np, os, time, logging, json, threading, pickle
from datetime import datetime
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple

LOG = logging.getLogger('GuardNet')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_model_paths = [
    os.path.join(os.path.dirname(BASE_DIR), 'data', 'models'),
    os.path.join(BASE_DIR, 'data', 'models'),
]
MODEL_DIR = next((p for p in _model_paths if os.path.exists(os.path.join(p,'accident_model.pkl'))), _model_paths[0])


# ─── Real-World Feature Extractor ─────────────────────────────────────────────
def extract_accident_features(img: np.ndarray) -> np.ndarray:
    """
    96-dim feature vector tuned for real accident detection:
    edge irregularity, damage color, vehicle deformation, scene chaos.
    """
    img = cv2.resize(img, (224, 224))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    feats = []

    edges      = cv2.Canny(gray, 50, 150)
    edges_fine = cv2.Canny(gray, 30, 80)
    feats.append(float(edges.mean()) / 255.0)
    feats.append(float(edges_fine.mean()) / 255.0)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        perims = [cv2.arcLength(c, True) for c in cnts if cv2.contourArea(c) > 50]
        areas  = [cv2.contourArea(c)     for c in cnts if cv2.contourArea(c) > 50]
        if perims and areas:
            circ = [4*np.pi*a/(p**2+1e-8) for a,p in zip(areas,perims)]
            feats.extend([float(np.mean(circ)), float(np.min(circ)), float(np.std(circ))])
        else:
            feats.extend([0.5, 0.5, 0.0])
        feats.append(min(len(cnts), 200) / 200.0)
    else:
        feats.extend([0.5, 0.5, 0.0, 0.0])

    h_hist = cv2.calcHist([hsv],[0],None,[18],[0,180]).flatten()
    h_hist /= h_hist.sum() + 1e-8
    feats.extend(h_hist.tolist())

    s_hist = cv2.calcHist([hsv],[1],None,[8],[0,256]).flatten()
    s_hist /= s_hist.sum() + 1e-8
    feats.extend(s_hist.tolist())

    cell_vars = []
    for i in range(0, 224, 32):
        for j in range(0, 224, 32):
            cell_vars.append(float(gray[i:i+32, j:j+32].var()))
    cv_arr = np.array(cell_vars)
    cv_arr /= (cv_arr.max() + 1e-8)
    feats.extend(cv_arr.tolist())

    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    feats.append(float(np.log1p(lap)))
    gx  = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy  = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    feats.extend([float(mag.mean()), float(mag.std()), float(np.percentile(mag,75))])

    feats.append(float((gray < 50).mean()))
    feats.append(float((gray > 220).mean()))
    for c in range(3):
        feats.append(float(img[:,:,c].std()))

    gxm = float(np.abs(gx).mean()); gym = float(np.abs(gy).mean())
    feats.extend([gxm/255.0, gym/255.0, abs(gxm-gym)/255.0])

    hk = cv2.getStructuringElement(cv2.MORPH_RECT,(20,1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT,(1,20))
    hl = cv2.morphologyEx(edges, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vk)
    hv = float(hl.sum())/(float(vl.sum())+1e-8)
    feats.extend([min(hv,10.0)/10.0, float(hl.mean())/255.0, float(vl.mean())/255.0])

    return np.array(feats, dtype=np.float32)


# ─── Trained Classifier ───────────────────────────────────────────────────────
class AccidentClassifier:
    THRESHOLD = 0.45

    def __init__(self):
        self.model  = None
        self.scaler = None
        self.meta   = {}
        self._load()

    def _load(self):
        mp = os.path.join(MODEL_DIR, 'accident_model.pkl')
        sp = os.path.join(MODEL_DIR, 'scaler.pkl')
        mj = os.path.join(MODEL_DIR, 'metadata.json')
        if not os.path.exists(mp):
            LOG.warning("[Classifier] Model not found. Run: python backend/models/trainer.py")
            return
        with open(mp,'rb') as f: self.model  = pickle.load(f)
        with open(sp,'rb') as f: self.scaler = pickle.load(f)
        if os.path.exists(mj):
            with open(mj) as f: self.meta = json.load(f)
        LOG.info(f"[Classifier] Loaded {self.meta.get('best_model','model')} "
                 f"F1={self.meta.get('f1_score',0):.4f}")

    def predict_frame(self, frame: np.ndarray) -> Tuple[float, bool]:
        if self.model is None:
            return 0.5, False
        try:
            feat   = extract_accident_features(frame)
            feat_s = self.scaler.transform(feat.reshape(1,-1))
            prob   = float(self.model.predict_proba(feat_s)[0][1])
            return prob, prob >= self.THRESHOLD
        except Exception as e:
            LOG.error(f"[Classifier] predict: {e}")
            return 0.5, False


# ─── Vehicle Detector (OpenCV, YOLO optional) ─────────────────────────────────
class VehicleDetector:
    def __init__(self):
        self._bg_sub    = cv2.createBackgroundSubtractorMOG2(
                              history=200, varThreshold=40, detectShadows=False)
        self._frame_n   = 0
        self._yolo      = None
        self._yolo_tried = False

    def detect(self, frame: np.ndarray) -> List[dict]:
        self._frame_n += 1
        # Try YOLO once
        if not self._yolo_tried:
            self._init_yolo()
        if self._yolo is not None:
            return self._yolo_detect(frame)

        # ── Work on a smaller frame internally for speed ──────────────────────
        h, w = frame.shape[:2]
        WORK_W, WORK_H = 320, 240
        scale_x = w / WORK_W
        scale_y = h / WORK_H
        small = cv2.resize(frame, (WORK_W, WORK_H))

        dets = self._bg_detect(small)
        if len(dets) == 0:
            dets = self._contour_detect(small)

        # Scale bounding boxes back to original resolution
        scaled = []
        for d in dets[:20]:
            scaled.append({
                'x1': int(d['x1'] * scale_x), 'y1': int(d['y1'] * scale_y),
                'x2': int(d['x2'] * scale_x), 'y2': int(d['y2'] * scale_y),
                'class': d['class'], 'conf': d['conf']
            })
        return scaled

    def _init_yolo(self):
        self._yolo_tried = True
        try:
            from ultralytics import YOLO
            self._yolo = YOLO('yolov8n.pt')
            LOG.info("[Detector] YOLOv8 available!")
        except:
            self._yolo = None

    def _yolo_detect(self, frame) -> List[dict]:
        VCLS = {2:'car',3:'motorcycle',5:'bus',7:'truck'}
        try:
            results = self._yolo(frame, conf=0.35, verbose=False)[0]
            dets = []
            for box in results.boxes:
                cid = int(box.cls[0])
                if cid in VCLS:
                    x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                    dets.append({'x1':x1,'y1':y1,'x2':x2,'y2':y2,
                                 'class':VCLS[cid],'conf':float(box.conf[0])})
            return dets
        except Exception as e:
            LOG.warning(f"[YOLO] {e}"); self._yolo = None
            return self._contour_detect(frame)

    def _bg_detect(self, frame) -> List[dict]:
        mask = self._bg_sub.apply(frame)
        k5   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
        k9   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k9)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k5)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in cnts:
            area = cv2.contourArea(c)
            if 600 < area < 120000:
                x,y,w,h = cv2.boundingRect(c)
                if 0.25 < w/max(h,1) < 7.0:
                    dets.append({'x1':x,'y1':y,'x2':x+w,'y2':y+h,'class':'vehicle','conf':0.60})
        return dets

    def _contour_detect(self, frame) -> List[dict]:
        fh, fw = frame.shape[:2]
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur   = cv2.GaussianBlur(gray,(5,5),0)
        edges  = cv2.Canny(blur, 40, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(5,5))
        dil    = cv2.dilate(edges, kernel, iterations=2)
        cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        min_a, max_a = fh*fw*0.003, fh*fw*0.55
        for c in cnts:
            area = cv2.contourArea(c)
            if min_a < area < max_a:
                x,y,w,h = cv2.boundingRect(c)
                if 0.25 < w/max(h,1) < 7.5 and w > 18 and h > 10:
                    conf = min(0.45 + area/(fh*fw)*3, 0.85)
                    dets.append({'x1':x,'y1':y,'x2':x+w,'y2':y+h,'class':'vehicle','conf':conf})
        return self._nms(dets)

    @staticmethod
    def _nms(dets, thr=0.4):
        if not dets: return dets
        boxes  = np.array([[d['x1'],d['y1'],d['x2'],d['y2']] for d in dets], dtype=float)
        scores = np.array([d['conf'] for d in dets])
        areas  = (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
        order  = scores.argsort()[::-1]
        keep   = []
        while order.size:
            i = order[0]; keep.append(i)
            xx1 = np.maximum(boxes[i,0], boxes[order[1:],0])
            yy1 = np.maximum(boxes[i,1], boxes[order[1:],1])
            xx2 = np.minimum(boxes[i,2], boxes[order[1:],2])
            yy2 = np.minimum(boxes[i,3], boxes[order[1:],3])
            inter = np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1)
            iou   = inter/(areas[i]+areas[order[1:]]-inter+1e-8)
            order = order[np.where(iou<=thr)[0]+1]
        return [dets[i] for i in keep]


# ─── Centroid Tracker ─────────────────────────────────────────────────────────
@dataclass
class VehicleTrack:
    id:   int
    cx:   float; cy: float
    x1:   int;   y1: int; x2: int; y2: int
    cls:  str    = 'vehicle'
    speed_hist: deque = field(default_factory=lambda: deque(maxlen=20))
    accel_hist: deque = field(default_factory=lambda: deque(maxlen=15))
    trajectory: deque = field(default_factory=lambda: deque(maxlen=50))
    age:  int = 0; lost: int = 0; confirmed: bool = False
    color: tuple = (0,200,100)
    stopped_frames: int = 0
    is_accident_involved: bool = False

    def update(self, cx, cy, x1, y1, x2, y2):
        if self.trajectory:
            spd = float(np.hypot(cx-self.cx, cy-self.cy))
            if self.speed_hist: self.accel_hist.append(spd-self.speed_hist[-1])
            self.speed_hist.append(spd)
            self.stopped_frames = self.stopped_frames+1 if spd<1.0 else 0
        self.cx,self.cy = cx,cy
        self.x1,self.y1,self.x2,self.y2 = x1,y1,x2,y2
        self.trajectory.append((int(cx),int(cy)))
        self.age += 1; self.lost = 0
        if self.age >= 3: self.confirmed = True

    @property
    def avg_speed(self): return float(np.mean(self.speed_hist)) if self.speed_hist else 0.0
    @property
    def max_decel(self):  return float(min(self.accel_hist))     if self.accel_hist else 0.0
    @property
    def had_sudden_stop(self):
        if len(self.speed_hist) < 5: return False
        r = list(self.speed_hist)
        return max(r[:-3]) > 3.5 and r[-1] < 1.5


class CentroidTracker:
    MAX_LOST = 25; MAX_DIST = 90

    def __init__(self):
        self._tracks: Dict[int,VehicleTrack] = {}
        self._next_id = 1

    def update(self, dets: List[dict]) -> List[VehicleTrack]:
        cents = [(int((d['x1']+d['x2'])/2), int((d['y1']+d['y2'])/2)) for d in dets]
        mt, md = set(), set()
        if self._tracks and cents:
            tids = list(self._tracks.keys())
            txs  = [self._tracks[t].cx for t in tids]
            tys  = [self._tracks[t].cy for t in tids]
            for di,(cx,cy) in enumerate(cents):
                dists = [np.hypot(cx-tx,cy-ty) for tx,ty in zip(txs,tys)]
                mi = int(np.argmin(dists))
                if dists[mi] < self.MAX_DIST:
                    tid = tids[mi]; d = dets[di]
                    self._tracks[tid].update(cx,cy,d['x1'],d['y1'],d['x2'],d['y2'])
                    mt.add(tid); md.add(di)
        for di,(cx,cy) in enumerate(cents):
            if di not in md:
                d = dets[di]
                t = VehicleTrack(id=self._next_id,cx=cx,cy=cy,
                                  x1=d['x1'],y1=d['y1'],x2=d['x2'],y2=d['y2'],
                                  cls=d.get('class','vehicle'))
                import random; t.color = tuple(random.randint(80,255) for _ in range(3))
                self._tracks[self._next_id] = t; self._next_id += 1
        for tid in list(self._tracks):
            if tid not in mt:
                self._tracks[tid].lost += 1
                if self._tracks[tid].lost > self.MAX_LOST: del self._tracks[tid]
        return list(self._tracks.values())


# ─── Collision Analyzer ───────────────────────────────────────────────────────
class CollisionAnalyzer:
    COLLISION_DIST = 100; CONFIRM_FRAMES = 3; MIN_SPEED = 3.0

    def __init__(self):
        self._hits: Dict[frozenset,int] = defaultdict(int)
        self._done: set = set()

    def analyze(self, tracks: List[VehicleTrack]) -> List[dict]:
        events = []
        conf_t = [t for t in tracks if t.confirmed]
        for i in range(len(conf_t)):
            for j in range(i+1,len(conf_t)):
                t1,t2 = conf_t[i], conf_t[j]
                d = np.hypot(t1.cx-t2.cx, t1.cy-t2.cy)
                pair = frozenset([t1.id,t2.id])
                if d < self.COLLISION_DIST: self._hits[pair] += 1
                else: self._hits[pair] = max(0,self._hits[pair]-1)
                if self._hits[pair] >= self.CONFIRM_FRAMES and pair not in self._done:
                    if (max(t1.avg_speed,t2.avg_speed) > self.MIN_SPEED
                            or t1.had_sudden_stop or t2.had_sudden_stop
                            or t1.max_decel < -3.0 or t2.max_decel < -3.0):
                        conf = self._conf(t1,t2,d)
                        events.append({'track_ids':[t1.id,t2.id],
                                       'cx':int((t1.cx+t2.cx)/2),'cy':int((t1.cy+t2.cy)/2),
                                       'confidence':conf,'trigger':'collision'})
                        self._done.add(pair)
                        t1.is_accident_involved = t2.is_accident_involved = True
        for t in conf_t:
            if t.had_sudden_stop and t.stopped_frames > 10:
                sid = frozenset([t.id])
                if sid not in self._done:
                    events.append({'track_ids':[t.id],'cx':int(t.cx),'cy':int(t.cy),
                                   'confidence':min(0.65+t.stopped_frames*0.01,0.88),
                                   'trigger':'sudden_stop'})
                    self._done.add(sid); t.is_accident_involved = True
        if len(self._done) > 300: self._done = set(list(self._done)[-150:])
        return events

    def _conf(self,t1,t2,dist):
        s = 0.60
        if t1.had_sudden_stop or t2.had_sudden_stop: s += 0.15
        if max(t1.avg_speed,t2.avg_speed) > 7: s += 0.10
        if min(t1.max_decel,t2.max_decel) < -4: s += 0.08
        s += max(0,(self.COLLISION_DIST-dist)/self.COLLISION_DIST)*0.07
        return min(round(s,4),0.99)


# ─── Full Detection Pipeline ──────────────────────────────────────────────────
class DetectionPipeline:
    def __init__(self, cam_id: str, cam_config: dict, device='cpu'):
        self.cam_id     = cam_id
        self.cam_config = cam_config
        self.detector   = VehicleDetector()
        self.tracker    = CentroidTracker()
        self.analyzer   = CollisionAnalyzer()
        self.classifier = AccidentClassifier()
        self._frame_n   = 0
        self._last_ev   = -100
        self.MIN_FRAMES_BETWEEN = 45
        self.stats = {'frames':0,'detections':0,'accidents':0,'fps':0.0}
        self._t0 = time.time()

    # ── Video stream mode ────────────────────────────────────────────────────
    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[dict]]:
        self._frame_n += 1
        self.stats['frames'] = self._frame_n
        dets   = self.detector.detect(frame)
        tracks = self.tracker.update(dets)
        self.stats['detections'] = len(dets)

        event = None
        if self._frame_n - self._last_ev > self.MIN_FRAMES_BETWEEN:
            acc_evs = self.analyzer.analyze(tracks)
            if acc_evs:
                ev = acc_evs[0]
                fh,fw = frame.shape[:2]
                x,y   = ev['cx'],ev['cy']
                roi   = frame[max(0,y-120):min(fh,y+120), max(0,x-140):min(fw,x+140)]
                clf_c, _ = self.classifier.predict_frame(roi if roi.size>0 else frame)
                final = ev['confidence']*0.55 + clf_c*0.45
                if final >= 0.45:
                    event = self._build_event(ev,tracks,frame,final)
                    self._last_ev = self._frame_n
                    self.stats['accidents'] += 1

        annotated = self._annotate(frame.copy(), tracks, dets, event)
        self.stats['fps'] = round(self._frame_n/max(time.time()-self._t0,1), 1)
        return annotated, event

    # ── Static image mode (uploads) ──────────────────────────────────────────
    def process_image(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[dict]]:
        """
        Full-frame ML classification + vehicle overlap check.
        This is what makes uploaded accident photos detected correctly.
        """
        self._frame_n += 1
        # Primary: full-frame classifier (trained on real accident patterns)
        direct_conf, direct_acc = self.classifier.predict_frame(frame)

        # Vehicle detection for additional signals
        dets   = self.detector.detect(frame)
        tracks = self.tracker.update(dets)
        self.stats['detections'] = len(dets)

        event = None
        # Fire if classifier says accident OR high confidence
        if direct_conf >= 0.42:
            overlap_score = self._vehicle_overlap(dets)
            # Weight: classifier 70%, overlap 30%
            combined = direct_conf * 0.70 + overlap_score * 0.30
            if combined >= 0.40:
                if len(dets) >= 2:
                    best2 = sorted(dets, key=lambda d:(d['x2']-d['x1'])*(d['y2']-d['y1']), reverse=True)[:2]
                    cx = int(np.mean([(d['x1']+d['x2'])/2 for d in best2]))
                    cy = int(np.mean([(d['y1']+d['y2'])/2 for d in best2]))
                else:
                    cy,cx = frame.shape[0]//2, frame.shape[1]//2
                sev = 'CRITICAL' if combined>0.85 else 'HIGH' if combined>0.68 else 'MEDIUM'
                cfg = self.cam_config
                event = {
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'cam_id':    self.cam_id,
                    'location':  cfg.get('name', self.cam_id),
                    'lat':       cfg.get('lat', 17.385044),
                    'lon':       cfg.get('lon', 78.486671),
                    'confidence': round(min(combined,0.99),4),
                    'severity':   sev,
                    'vehicle_ids':[t.id for t in tracks[:2]] if tracks else [1,2],
                    'trigger':   'image_upload',
                    'frame_snapshot': frame.copy(),
                    'collision_x': cx, 'collision_y': cy,
                    'vehicles_involved': max(len(dets), 1),
                    'gps_link': f"https://maps.google.com/?q={cfg.get('lat',17.385)},{cfg.get('lon',78.486)}"
                }
                self.stats['accidents'] += 1

        annotated = self._annotate(frame.copy(), tracks, dets, event)
        self.stats['fps'] = 1.0
        return annotated, event

    def _vehicle_overlap(self, dets: List[dict]) -> float:
        if len(dets) < 2: return 0.0
        best = 0.0
        for i in range(len(dets)):
            for j in range(i+1,len(dets)):
                d1,d2 = dets[i],dets[j]
                ix1=max(d1['x1'],d2['x1']); iy1=max(d1['y1'],d2['y1'])
                ix2=min(d1['x2'],d2['x2']); iy2=min(d1['y2'],d2['y2'])
                inter = max(0,ix2-ix1)*max(0,iy2-iy1)
                a1=(d1['x2']-d1['x1'])*(d1['y2']-d1['y1'])
                a2=(d2['x2']-d2['x1'])*(d2['y2']-d2['y1'])
                iou = inter/(a1+a2-inter+1e-8)
                cx1=(d1['x1']+d1['x2'])/2; cy1=(d1['y1']+d1['y2'])/2
                cx2=(d2['x1']+d2['x2'])/2; cy2=(d2['y1']+d2['y2'])/2
                dist = np.hypot(cx1-cx2,cy1-cy2)
                sz = (np.sqrt(a1)+np.sqrt(a2))/2
                prox = max(0, 1 - dist/(sz*1.5))
                best = max(best, iou, prox*0.8)
        return float(best)

    def _build_event(self, ev, tracks, frame, confidence):
        cfg = self.cam_config
        sev = 'CRITICAL' if confidence>0.85 else 'HIGH' if confidence>0.68 else 'MEDIUM'
        return {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'cam_id':    self.cam_id,
            'location':  cfg.get('name', self.cam_id),
            'lat':       cfg.get('lat', 17.385044),
            'lon':       cfg.get('lon', 78.486671),
            'confidence': round(confidence,4),
            'severity':   sev,
            'vehicle_ids': ev['track_ids'],
            'trigger':    ev.get('trigger','detection'),
            'frame_snapshot': frame.copy(),
            'collision_x': ev['cx'], 'collision_y': ev['cy'],
            'vehicles_involved': len(ev['track_ids']),
            'gps_link': f"https://maps.google.com/?q={cfg.get('lat',17.385)},{cfg.get('lon',78.486)}"
        }

    def _annotate(self, frame, tracks, dets, event):
        h,w = frame.shape[:2]
        # Vehicle boxes
        for d in dets:
            cv2.rectangle(frame,(d['x1'],d['y1']),(d['x2'],d['y2']),(0,180,100),2)
        # Track boxes + trajectories
        for t in tracks:
            if not t.confirmed: continue
            color = (0,50,255) if t.is_accident_involved else t.color
            cv2.rectangle(frame,(t.x1,t.y1),(t.x2,t.y2),color,3 if t.is_accident_involved else 2)
            pts = list(t.trajectory)
            for i in range(1,len(pts)):
                cv2.line(frame,pts[i-1],pts[i],tuple(int(c*(i/len(pts))) for c in color),1)
            cv2.putText(frame,f"{t.cls[:3].upper()} #{t.id}",
                        (t.x1,max(t.y1-5,12)),cv2.FONT_HERSHEY_SIMPLEX,0.42,color,1)
        # Accident overlay
        if event:
            cx,cy = event['collision_x'], event['collision_y']
            ov = frame.copy()
            cv2.circle(ov,(cx,cy),110,(0,0,255),-1)
            cv2.addWeighted(ov,0.20,frame,0.80,0,frame)
            for r in [55,75,95,115]: cv2.circle(frame,(cx,cy),r,(0,0,255),1)
            cv2.circle(frame,(cx,cy),55,(0,0,255),3)
            pct  = f"{event['confidence']*100:.0f}%"
            sev  = event.get('severity','?')
            lbl  = f"ACCIDENT DETECTED {pct} [{sev}]"
            lx   = max(8, cx-130); ly = max(22, cy-130)
            (lw,_),_ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.70, 2)
            cv2.rectangle(frame,(lx-5,ly-20),(lx+lw+5,ly+8),(0,0,0),-1)
            cv2.putText(frame,lbl,(lx,ly),cv2.FONT_HERSHEY_SIMPLEX,0.70,(0,0,255),2)
            cv2.putText(frame,"ALERT DISPATCHED",(lx,ly+22),
                        cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,200,255),1)
        # HUD
        cv2.rectangle(frame,(0,0),(w,36),(0,0,0),-1)
        cv2.line(frame,(0,36),(w,36),(30,30,30),1)
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cv2.putText(frame,
            f"{self.cam_id}  |  {ts}  |  FPS:{self.stats['fps']:.0f}  "
            f"|  Vehicles:{self.stats['detections']}  |  Events:{self.stats['accidents']}",
            (10,24),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,210,110),1)
        cv2.circle(frame,(w-18,18),6,(0,255,70),-1)
        cv2.putText(frame,"LIVE",(w-52,23),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,255,70),1)
        return frame
