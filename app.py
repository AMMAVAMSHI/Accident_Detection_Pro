"""
GuardNet Pro – Real-Time Accident Detection System
====================================================
Full-featured system:
  ✅ Live Webcam / RTSP / IP Camera detection
  ✅ Video file upload detection
  ✅ Image upload detection
  ✅ Email notifications with evidence attachment
  ✅ SMS notifications (Twilio)
  ✅ Full contact management (add/edit/delete)
  ✅ SMTP email configuration from UI
  ✅ Location-tagged alerts with Google Maps links
  ✅ Real-time incident log & dashboard
"""
import os, sys, json, logging, threading, time, base64, uuid
from datetime import datetime

import cv2
import numpy as np
from flask import (Flask, render_template, Response, jsonify,
                   request, send_from_directory, stream_with_context)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from backend.core.engine        import DetectionPipeline
from backend.core.camera        import CameraWorker, make_nosignal_frame
from backend.core.notifications import Database, AlertManager, save_evidence
from backend.core.media_processor import MediaProcessor

# ─── Logging ──────────────────────────────────────────────────────────────────
os.makedirs(os.path.join(BASE_DIR, 'logs'), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s [%(name)s] %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(BASE_DIR, 'logs', 'guardnet.log')),
        logging.StreamHandler(sys.stdout)
    ]
)
LOG = logging.getLogger('GuardNet')

# ─── Default Camera Configuration ─────────────────────────────────────────────
CAMERAS = {
    'CAM-01': {
        'name':   'PC Webcam – Live',
        'lat':    17.4847,
        'lon':    78.5082,
        'source': 'webcam',
        'fps':    25,
        'active': True,
    },
    'CAM-02': {
        'name':   'IP Camera – Not Connected',
        'lat':    17.5100,
        'lon':    78.4900,
        'source': 'nosignal',
        'fps':    25,
        'active': True,
    },
    'CAM-03': {
        'name':   'IP Camera – Not Connected',
        'lat':    17.4950,
        'lon':    78.5200,
        'source': 'nosignal',
        'fps':    25,
        'active': True,
    },
    'CAM-04': {
        'name':   'IP Camera – Not Connected',
        'lat':    17.4650,
        'lon':    78.4700,
        'source': 'nosignal',
        'fps':    25,
        'active': True,
    },
}

# ─── Flask App ────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder='templates', static_folder='static')
app.secret_key = os.getenv('SECRET_KEY', 'guardnet_pro_secure_2026_xK9mP')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

UPLOAD_DIR   = os.path.join(BASE_DIR, 'uploads')
EVIDENCE_DIR = os.path.join(BASE_DIR, 'evidence')
os.makedirs(UPLOAD_DIR,   exist_ok=True)
os.makedirs(EVIDENCE_DIR, exist_ok=True)

# ─── Global State ─────────────────────────────────────────────────────────────
_db:          Database     = None
_alert_mgr:   AlertManager = None
_workers:     dict = {}
_pipelines:   dict = {}
_frames:      dict = {}          # cam_id → latest frame for MJPEG (raw or annotated)
_annotated_frames: dict = {}     # cam_id → last ML-annotated frame
_events:      list = []
_events_lock  = threading.Lock()
_cameras_lock = threading.Lock()
_start_time   = time.time()
_upload_tasks: dict = {}     # task_id → progress dict


def get_db():
    global _db
    if _db is None:
        _db = Database()
    return _db

def get_alert_mgr():
    global _alert_mgr
    if _alert_mgr is None:
        _alert_mgr = AlertManager(get_db())
    return _alert_mgr

def make_pipeline(cam_id, config):
    return DetectionPipeline(cam_id, config)


# ─── System Init ──────────────────────────────────────────────────────────────
def init_system():
    LOG.info("=" * 65)
    LOG.info("  GuardNet Pro – Real-Time Accident Detection System")
    LOG.info("  Features: Webcam | Video Upload | Image Upload | Alerts")
    LOG.info("=" * 65)
    get_db()
    get_alert_mgr()
    for cam_id, cfg in CAMERAS.items():
        if not cfg.get('active', True):
            continue
        _start_camera(cam_id, cfg)
    LOG.info(f"  {len(_workers)} camera workers started")
    LOG.info("  Dashboard → http://localhost:5050")


def _start_camera(cam_id: str, cfg: dict):
    worker = CameraWorker(cam_id, cfg)
    worker.start()
    _workers[cam_id] = worker

    pipe = make_pipeline(cam_id, cfg)
    _pipelines[cam_id] = pipe

    get_db().upsert_camera(cam_id, cfg['name'], 'ONLINE', cfg['lat'], cfg['lon'])

    # Stream thread: copies raw frames to _frames at full speed for MJPEG
    ts = threading.Thread(target=_stream_loop, args=(cam_id,), daemon=True)
    ts.start()
    # Detection thread: runs ML every N frames, never blocks the stream
    td = threading.Thread(target=_detect_loop, args=(cam_id,), daemon=True)
    td.start()
    LOG.info(f"  [{cam_id}] Started — source: {cfg.get('source','nosignal')}")


def _stop_camera(cam_id: str):
    w = _workers.pop(cam_id, None)
    if w:
        w.stop()
    _pipelines.pop(cam_id, None)
    _frames.pop(cam_id, None)
    LOG.info(f"  [{cam_id}] Stopped")


def _stream_loop(cam_id: str):
    """
    HIGH PRIORITY — runs as fast as possible.
    Just grabs the latest raw frame and stores it.
    The MJPEG encoder reads from _frames directly.
    """
    while cam_id in _workers:
        worker = _workers.get(cam_id)
        if worker is None:
            break
        frame = worker.get_frame()
        if frame is not None:
            # Store raw frame for streaming (no ML overhead)
            if cam_id not in _annotated_frames or _annotated_frames.get(cam_id) is None:
                _frames[cam_id] = frame  # Use raw until first detection result
        time.sleep(0.033)  # ~30fps stream


def _detect_loop(cam_id: str):
    """
    LOW PRIORITY — runs ML detection at reduced rate (every 3rd frame).
    Updates _frames with annotated result only when detection completes.
    Never blocks the stream loop.
    """
    frame_counter = 0
    DETECT_EVERY  = 3   # Run ML on every 3rd frame — balances speed vs accuracy

    while cam_id in _workers:
        worker = _workers.get(cam_id)
        pipe   = _pipelines.get(cam_id)
        if worker is None or pipe is None:
            break
        frame = worker.get_frame()
        if frame is None:
            time.sleep(0.02)
            continue

        frame_counter += 1
        if frame_counter % DETECT_EVERY != 0:
            time.sleep(0.01)
            continue

        try:
            annotated, event = pipe.process(frame)
            _frames[cam_id] = annotated  # Update stream with annotated frame
            _annotated_frames[cam_id] = annotated

            if event:
                db  = get_db()
                alm = get_alert_mgr()
                inc_id = db.log_incident(
                    ts=event['timestamp'], cam_id=cam_id,
                    location=event['location'],
                    lat=event['lat'], lon=event['lon'],
                    confidence=event['confidence'],
                    vehicle_ids=event['vehicle_ids'],
                    severity=event['severity'],
                    trigger=event.get('trigger', 'webcam')
                )
                snap_path, snap_fname = save_evidence(
                    event['frame_snapshot'], cam_id, inc_id, event['timestamp'])
                db.update_snapshot(inc_id, snap_path)
                event['incident_id']    = inc_id
                event['snapshot_fname'] = snap_fname

                with _events_lock:
                    _events.append(event)
                    if len(_events) > 500:
                        _events.pop(0)

                alm.dispatch(inc_id, event, snap_path)
                LOG.info(f"[{cam_id}] ACCIDENT #{inc_id} | {event['severity']} | {event['confidence']:.2f}")
        except Exception as e:
            LOG.error(f"[{cam_id}] Error: {e}", exc_info=False)


# ─── MJPEG Stream ─────────────────────────────────────────────────────────────
def _mjpeg_gen(cam_id: str):
    """
    Smooth MJPEG at ~25fps. Reads from _frames which is always the
    latest available frame (raw or annotated). Never blocks.
    """
    blank      = make_nosignal_frame(cam_id, CAMERAS.get(cam_id, {}).get('name', cam_id))
    last_frame = blank
    interval   = 1.0 / 25  # 25 fps target

    while cam_id in _workers:
        t0    = time.time()
        frame = _frames.get(cam_id)
        if frame is not None:
            last_frame = frame
        encode_frame = last_frame

        # Resize to 854x480 for smooth browser streaming (saves bandwidth)
        h, w = encode_frame.shape[:2]
        if w > 854:
            encode_frame = cv2.resize(encode_frame, (854, 480))

        ok, jpg = cv2.imencode('.jpg', encode_frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                   + jpg.tobytes() + b'\r\n')

        elapsed = time.time() - t0
        sleep_t = max(0, interval - elapsed)
        time.sleep(sleep_t)


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    db    = get_db()
    stats = db.get_stats()
    smtp  = db.get_smtp_config()
    smtp_configured = bool(smtp.get('user') and smtp.get('password'))
    return render_template('index.html',
                           cameras=CAMERAS,
                           stats=stats,
                           smtp_configured=smtp_configured)


@app.route('/video/<cam_id>')
def video_stream(cam_id):
    if cam_id not in _workers:
        return "Camera not found", 404
    return Response(
        stream_with_context(_mjpeg_gen(cam_id)),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/stats')
def api_stats():
    db = get_db()
    cam_stats = {cid: p.stats for cid, p in _pipelines.items()}
    uptime_s = int(time.time() - _start_time)
    h, m, s  = uptime_s//3600, (uptime_s%3600)//60, uptime_s%60
    smtp = db.get_smtp_config()
    return jsonify({
        'db':             db.get_stats(),
        'cameras':        cam_stats,
        'uptime':         f'{h:02d}:{m:02d}:{s:02d}',
        'system_time':    datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'active_cameras': len(_workers),
        'smtp_configured': bool(smtp.get('user') and smtp.get('password')),
    })


@app.route('/api/cameras')
def api_cameras():
    result = []
    for cid, cfg in CAMERAS.items():
        pipe   = _pipelines.get(cid)
        worker = _workers.get(cid)
        result.append({
            'id':     cid,
            'name':   cfg['name'],
            'lat':    cfg['lat'],
            'lon':    cfg['lon'],
            'source': cfg.get('source', 'nosignal'),
            'active': cfg.get('active', True),
            'status': getattr(worker, 'status', 'STOPPED'),
            'stats':  pipe.stats if pipe else {},
        })
    return jsonify(result)


@app.route('/api/cameras/add', methods=['POST'])
def api_add_camera():
    data   = request.json or {}
    cam_id = data.get('cam_id', '').upper().strip()
    if not cam_id:
        return jsonify({'error': 'Camera ID required'}), 400

    # Allow updating existing camera
    if cam_id in CAMERAS:
        _stop_camera(cam_id)
        time.sleep(0.3)

    source = data.get('source', 'nosignal')
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cfg = {
        'name':   data.get('name', cam_id).strip() or cam_id,
        'lat':    float(data.get('lat', 17.385044)),
        'lon':    float(data.get('lon', 78.486671)),
        'source': source,
        'fps':    int(data.get('fps', 25)),
        'active': True,
    }
    with _cameras_lock:
        CAMERAS[cam_id] = cfg
    _start_camera(cam_id, cfg)
    LOG.info(f"Camera added/updated: {cam_id} source={source} name={cfg['name']}")
    return jsonify({'status': 'ok', 'cam_id': cam_id, 'name': cfg['name']})


@app.route('/api/cameras/delete', methods=['POST'])
def api_delete_camera():
    data   = request.json or {}
    cam_id = data.get('cam_id', '').upper().strip()
    if not cam_id:
        return jsonify({'error': 'Camera ID required'}), 400
    if cam_id not in CAMERAS:
        return jsonify({'error': f'{cam_id} not found'}), 404
    _stop_camera(cam_id)
    with _cameras_lock:
        CAMERAS.pop(cam_id, None)
    try:
        get_db().upsert_camera(cam_id, cam_id, 'DELETED', 0, 0)
    except:
        pass
    return jsonify({'status': 'ok', 'cam_id': cam_id})


@app.route('/api/incidents')
def api_incidents():
    limit = int(request.args.get('limit', 100))
    hours = request.args.get('hours')
    rows  = get_db().get_incidents(limit=limit, hours=float(hours) if hours else None)
    return jsonify(rows)


@app.route('/api/snapshot/<cam_id>')
def api_snapshot(cam_id):
    frame = _frames.get(cam_id)
    if frame is None:
        frame = make_nosignal_frame(cam_id, CAMERAS.get(cam_id, {}).get('name', cam_id))
    small = cv2.resize(frame, (640, 360))
    _, jpg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 60])
    b64 = base64.b64encode(jpg.tobytes()).decode()
    return jsonify({'image': f'data:image/jpeg;base64,{b64}'})


@app.route('/api/events/stream')
def sse_stream():
    def gen():
        seen = 0
        yield 'data: {"type":"connected"}\n\n'
        while True:
            with _events_lock:
                new = _events[seen:]; seen = len(_events)
            for ev in new:
                payload = json.dumps({
                    'type':        'accident',
                    'incident_id': ev.get('incident_id', ''),
                    'cam_id':      ev.get('cam_id', ''),
                    'location':    ev.get('location', ''),
                    'severity':    ev.get('severity', 'MEDIUM'),
                    'confidence':  ev.get('confidence', 0),
                    'timestamp':   ev.get('timestamp', ''),
                    'lat':         ev.get('lat', 0),
                    'lon':         ev.get('lon', 0),
                    'gps_link':    ev.get('gps_link', ''),
                    'vehicles':    ev.get('vehicles_involved', 0),
                    'snapshot':    ev.get('snapshot_fname', ''),
                    'trigger':     ev.get('trigger', 'webcam'),
                })
                yield f'data: {payload}\n\n'
            time.sleep(0.5)
    return Response(
        stream_with_context(gen()),
        mimetype='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'}
    )


# ─── Video Upload ─────────────────────────────────────────────────────────────
@app.route('/api/upload/video', methods=['POST'])
def upload_video():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    f = request.files['file']
    proc = MediaProcessor(make_pipeline)
    if not proc.allowed_video(f.filename):
        return jsonify({'error': 'Invalid video format. Allowed: mp4, avi, mov, mkv, webm'}), 400

    task_id = str(uuid.uuid4())[:8]
    fname   = f"{task_id}_{secure_filename(f.filename)}"
    path    = os.path.join(UPLOAD_DIR, fname)
    f.save(path)

    lat      = float(request.form.get('lat', 17.385044))
    lon      = float(request.form.get('lon', 78.486671))
    location = request.form.get('location', 'Uploaded Video').strip() or 'Uploaded Video'

    _upload_tasks[task_id] = {
        'progress': 0, 'status': 'processing',
        'events': 0, 'filename': f.filename
    }

    def progress_cb(pct, fn, total, ev_count):
        _upload_tasks[task_id].update({
            'progress': pct, 'frames': fn,
            'total': total, 'events': ev_count
        })

    def run():
        try:
            events, preview, total = proc.process_video(
                path, f.filename, lat=lat, lon=lon,
                location_name=location, progress_cb=progress_cb)
            db  = get_db()
            alm = get_alert_mgr()
            ids = []
            for ev in events:
                ev['cam_id'] = 'VIDEO_UPLOAD'
                inc_id = db.log_incident(
                    ts=ev['timestamp'], cam_id='VIDEO_UPLOAD',
                    location=ev['location'], lat=ev['lat'], lon=ev['lon'],
                    confidence=ev['confidence'], vehicle_ids=ev['vehicle_ids'],
                    severity=ev['severity'], trigger='upload_video')
                if ev.get('frame_snapshot') is not None:
                    sp, sf = save_evidence(ev['frame_snapshot'], 'UPLOAD', inc_id, ev['timestamp'])
                    db.update_snapshot(inc_id, sp)
                    ev['snapshot_fname'] = sf
                ev['incident_id'] = inc_id
                ids.append(inc_id)
                with _events_lock:
                    _events.append(ev)
                alm.dispatch(inc_id, ev)

            _upload_tasks[task_id] = {
                'progress': 100, 'status': 'complete',
                'events': len(events), 'incident_ids': ids,
                'total_frames': total, 'filename': f.filename,
                'preview': os.path.basename(preview) if preview else ''
            }
        except Exception as e:
            _upload_tasks[task_id] = {
                'progress': 0, 'status': 'error',
                'error': str(e), 'filename': f.filename
            }
            LOG.error(f"[VideoUpload] {e}", exc_info=True)
        finally:
            try: os.remove(path)
            except: pass

    threading.Thread(target=run, daemon=True).start()
    return jsonify({'task_id': task_id, 'status': 'processing', 'filename': f.filename})


@app.route('/api/upload/progress/<task_id>')
def upload_progress(task_id):
    return jsonify(_upload_tasks.get(task_id, {'status': 'not_found'}))


# ─── Image Upload ─────────────────────────────────────────────────────────────
@app.route('/api/upload/image', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    f    = request.files['file']
    proc = MediaProcessor(make_pipeline)
    if not proc.allowed_image(f.filename):
        return jsonify({'error': 'Invalid image format. Allowed: jpg, jpeg, png, bmp, webp'}), 400

    fname = f"{uuid.uuid4().hex[:8]}_{secure_filename(f.filename)}"
    path  = os.path.join(UPLOAD_DIR, fname)
    f.save(path)

    lat      = float(request.form.get('lat', 17.385044))
    lon      = float(request.form.get('lon', 78.486671))
    location = request.form.get('location', 'Uploaded Image').strip() or 'Uploaded Image'

    try:
        result  = proc.process_image(path, f.filename, lat=lat, lon=lon, location_name=location)
        db      = get_db()
        alm     = get_alert_mgr()
        inc_id  = None
        if result['accident_detected'] and result['event']:
            ev = result['event']
            ev['cam_id'] = 'IMG_UPLOAD'
            inc_id = db.log_incident(
                ts=ev['timestamp'], cam_id='IMG_UPLOAD',
                location=ev['location'], lat=ev['lat'], lon=ev['lon'],
                confidence=ev['confidence'], vehicle_ids=ev['vehicle_ids'],
                severity=ev['severity'], trigger='upload_image')
            db.update_snapshot(inc_id, result.get('annotated_path', ''))
            ev['incident_id'] = inc_id
            with _events_lock:
                _events.append(ev)
            alm.dispatch(inc_id, ev, result.get('annotated_path'))

        # Encode annotated image to base64
        ann_b64 = ''
        ap = result.get('annotated_path', '')
        if ap and os.path.exists(ap):
            with open(ap, 'rb') as img_f:
                ann_b64 = 'data:image/jpeg;base64,' + base64.b64encode(img_f.read()).decode()

        ev_data = result.get('event') or {}
        return jsonify({
            'accident_detected': result['accident_detected'],
            'confidence':        result['confidence'],
            'vehicles_detected': result['vehicles_detected'],
            'incident_id':       inc_id,
            'severity':          ev_data.get('severity'),
            'location':          location,
            'annotated_image':   ann_b64,
            'gps_link':          f"https://maps.google.com/?q={lat},{lon}",
            'filename':          f.filename,
        })
    except Exception as e:
        LOG.error(f"[ImageUpload] {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500
    finally:
        try: os.remove(path)
        except: pass


# ─── Contact Management ───────────────────────────────────────────────────────
@app.route('/api/contacts')
def api_contacts():
    active_only = request.args.get('active_only', 'false').lower() == 'true'
    return jsonify(get_db().get_contacts(active_only=active_only))


@app.route('/api/contacts/add', methods=['POST'])
def api_add_contact():
    data = request.json or {}
    name  = data.get('name', '').strip()
    role  = data.get('role', 'ADMIN').strip().upper()
    email = data.get('email', '').strip()
    phone = data.get('phone', '').strip()
    if not name:
        return jsonify({'error': 'Name is required'}), 400
    if not email and not phone:
        return jsonify({'error': 'Email or phone is required'}), 400
    cid = get_db().add_contact(name, role, email, phone)
    LOG.info(f"[Contacts] Added: {name} | {email} | {phone}")
    return jsonify({'status': 'ok', 'id': cid})


@app.route('/api/contacts/update', methods=['POST'])
def api_update_contact():
    data   = request.json or {}
    cid    = data.get('id')
    if not cid:
        return jsonify({'error': 'Contact ID required'}), 400
    get_db().update_contact(
        cid,
        data.get('name', '').strip(),
        data.get('role', 'ADMIN').strip().upper(),
        data.get('email', '').strip(),
        data.get('phone', '').strip(),
        data.get('active', True)
    )
    return jsonify({'status': 'ok'})


@app.route('/api/contacts/delete', methods=['POST'])
def api_delete_contact():
    data = request.json or {}
    cid  = data.get('id')
    if not cid:
        return jsonify({'error': 'Contact ID required'}), 400
    get_db().delete_contact(cid)
    return jsonify({'status': 'ok'})


# ─── SMTP Configuration ───────────────────────────────────────────────────────
@app.route('/api/smtp/config')
def api_smtp_get():
    cfg = get_db().get_smtp_config()
    # Don't return the actual password for security
    return jsonify({
        'host': cfg.get('host', 'smtp.gmail.com'),
        'port': cfg.get('port', 587),
        'user': cfg.get('user', ''),
        'password_set': bool(cfg.get('password')),
    })


@app.route('/api/smtp/save', methods=['POST'])
def api_smtp_save():
    data = request.json or {}
    host     = data.get('host', 'smtp.gmail.com').strip()
    port     = int(data.get('port', 587))
    user     = data.get('user', '').strip()
    password = data.get('password', '').strip()
    if not user or not password:
        return jsonify({'error': 'Email and password are required'}), 400
    get_db().save_smtp_config(host, port, user, password)
    # Reload alert manager
    global _alert_mgr
    _alert_mgr = AlertManager(get_db())
    LOG.info(f"[SMTP] Config updated: {user}@{host}:{port}")
    return jsonify({'status': 'ok', 'message': f'SMTP configured for {user}'})


@app.route('/api/smtp/test', methods=['POST'])
def api_smtp_test():
    data = request.json or {}
    test_email = data.get('email', '').strip()
    if not test_email:
        return jsonify({'error': 'Test email address required'}), 400
    cfg = get_db().get_smtp_config()
    if not cfg.get('user') or not cfg.get('password'):
        return jsonify({'error': 'SMTP not configured yet'}), 400
    try:
        from email.mime.text import MIMEText
        import smtplib
        msg = MIMEText("""
        <html><body style="font-family:Arial;padding:20px">
        <h2 style="color:#00dc82">✅ GuardNet Pro – SMTP Test Successful</h2>
        <p>Your email notifications are configured correctly.</p>
        <p>You will receive accident alerts at this address.</p>
        <p style="color:#888;font-size:12px">GuardNet Pro Accident Detection System</p>
        </body></html>
        """, 'html')
        msg['Subject'] = '✅ GuardNet Pro – Email Test'
        msg['From']    = cfg['user']
        msg['To']      = test_email
        with smtplib.SMTP(cfg.get('host', 'smtp.gmail.com'),
                          int(cfg.get('port', 587)), timeout=15) as s:
            s.starttls()
            s.login(cfg['user'], cfg['password'])
            s.sendmail(cfg['user'], test_email, msg.as_string())
        return jsonify({'status': 'ok', 'message': f'Test email sent to {test_email}'})
    except Exception as e:
        return jsonify({'error': f'SMTP error: {str(e)}'}), 500


# ─── Notifications Log ────────────────────────────────────────────────────────
@app.route('/api/notifications')
def api_notifications():
    incident_id = request.args.get('incident_id')
    limit = int(request.args.get('limit', 100))
    rows = get_db().get_notifications(
        incident_id=int(incident_id) if incident_id else None,
        limit=limit
    )
    return jsonify(rows)


# ─── Evidence Files ───────────────────────────────────────────────────────────
@app.route('/evidence/<path:fname>')
def serve_evidence(fname):
    return send_from_directory(EVIDENCE_DIR, fname)


@app.route('/api/evidence/list')
def list_evidence():
    files = []
    if os.path.exists(EVIDENCE_DIR):
        for f in sorted(os.listdir(EVIDENCE_DIR), reverse=True)[:50]:
            fp = os.path.join(EVIDENCE_DIR, f)
            if os.path.isfile(fp):
                files.append({
                    'name': f,
                    'size': os.path.getsize(fp),
                    'modified': datetime.fromtimestamp(os.path.getmtime(fp)).isoformat()
                })
    return jsonify(files)


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    init_system()
    LOG.info("=" * 65)
    LOG.info("  Dashboard → http://localhost:5050")
    LOG.info("  Press Ctrl+C to stop")
    LOG.info("=" * 65)
    app.run(host='0.0.0.0', port=5050, debug=False,
            threaded=True, use_reloader=False)
