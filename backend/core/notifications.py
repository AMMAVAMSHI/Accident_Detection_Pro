"""
GuardNet Pro – Notifications & Database
=========================================
SQLite storage + Email/SMS alert dispatch with full contact management
"""
import os, json, logging, sqlite3, smtplib, threading, time
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import cv2, numpy as np

LOG = logging.getLogger('GuardNet.Notify')
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ─── Database ────────────────────────────────────────────────────────────────
class Database:
    DB_PATH = os.path.join(BASE_DIR, 'data', 'guardnet.db')

    def __init__(self):
        os.makedirs(os.path.dirname(self.DB_PATH), exist_ok=True)
        self._conn = sqlite3.connect(self.DB_PATH, check_same_thread=False)
        self._lock = threading.Lock()
        self._create_tables()

    def _create_tables(self):
        with self._lock:
            c = self._conn.cursor()
            c.executescript("""
            CREATE TABLE IF NOT EXISTS cameras (
                cam_id TEXT PRIMARY KEY,
                name TEXT, status TEXT,
                lat REAL, lon REAL,
                added_at TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                cam_id TEXT, location TEXT,
                lat REAL, lon REAL,
                confidence REAL, severity TEXT,
                vehicle_ids TEXT, trigger_type TEXT,
                snapshot_path TEXT,
                notified INTEGER DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id INTEGER,
                channel TEXT, recipient TEXT,
                status TEXT, sent_at TEXT,
                message TEXT
            );
            CREATE TABLE IF NOT EXISTS alert_contacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT, role TEXT,
                email TEXT, phone TEXT,
                active INTEGER DEFAULT 1,
                added_at TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS smtp_config (
                id INTEGER PRIMARY KEY,
                host TEXT DEFAULT 'smtp.gmail.com',
                port INTEGER DEFAULT 587,
                user TEXT DEFAULT '',
                password TEXT DEFAULT '',
                updated_at TEXT DEFAULT (datetime('now'))
            );
            """)
            self._conn.commit()
            # Insert default contacts if empty
            c.execute("SELECT COUNT(*) FROM alert_contacts")
            if c.fetchone()[0] == 0:
                self._seed_contacts(c)
                self._conn.commit()
            # Init smtp_config row
            c.execute("SELECT COUNT(*) FROM smtp_config")
            if c.fetchone()[0] == 0:
                c.execute("INSERT INTO smtp_config (id) VALUES (1)")
                self._conn.commit()

    def _seed_contacts(self, c):
        defaults = [
            ('City Police HQ', 'POLICE', 'police@city.gov', '+919876543210'),
            ('Emergency Hospital', 'HOSPITAL', 'hospital@emergency.org', '+919876543211'),
            ('Traffic Control', 'TRAFFIC', 'traffic@city.gov', '+919876543212'),
        ]
        c.executemany(
            "INSERT INTO alert_contacts (name, role, email, phone) VALUES (?,?,?,?)",
            defaults
        )

    def log_incident(self, ts, cam_id, location, lat, lon, confidence,
                     vehicle_ids, severity, trigger='detection'):
        with self._lock:
            c = self._conn.cursor()
            c.execute("""INSERT INTO incidents
                (timestamp, cam_id, location, lat, lon, confidence,
                 severity, vehicle_ids, trigger_type)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (ts, cam_id, location, lat, lon, confidence,
                 json.dumps(vehicle_ids), severity, trigger))
            self._conn.commit()
            return c.lastrowid

    def update_snapshot(self, incident_id, path):
        with self._lock:
            self._conn.execute(
                "UPDATE incidents SET snapshot_path=? WHERE id=?",
                (path, incident_id))
            self._conn.commit()

    def get_incidents(self, limit=50, hours=None):
        q = "SELECT * FROM incidents"
        params = []
        if hours:
            q += " WHERE datetime(timestamp) > datetime('now',?)"
            params.append(f'-{int(hours)} hours')
        q += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            c = self._conn.cursor()
            c.execute(q, params)
            cols = [d[0] for d in c.description]
            return [dict(zip(cols, row)) for row in c.fetchall()]

    def get_stats(self):
        with self._lock:
            c = self._conn.cursor()
            c.execute("SELECT COUNT(*) FROM incidents")
            total = c.fetchone()[0]
            c.execute("SELECT COUNT(*) FROM incidents WHERE datetime(timestamp) > datetime('now','-1 hours')")
            last_hour = c.fetchone()[0]
            c.execute("SELECT COUNT(*) FROM incidents WHERE severity='CRITICAL'")
            critical = c.fetchone()[0]
            c.execute("SELECT COUNT(*) FROM cameras")
            cams = c.fetchone()[0]
            c.execute("SELECT COUNT(*) FROM alert_contacts WHERE active=1")
            contacts = c.fetchone()[0]
        return {'total': total, 'last_hour': last_hour, 'critical': critical,
                'cameras': cams, 'contacts': contacts}

    def get_contacts(self, active_only=True):
        q = "SELECT * FROM alert_contacts"
        if active_only: q += " WHERE active=1"
        q += " ORDER BY id"
        with self._lock:
            c = self._conn.cursor()
            c.execute(q)
            cols = [d[0] for d in c.description]
            return [dict(zip(cols, row)) for row in c.fetchall()]

    def add_contact(self, name, role, email, phone):
        with self._lock:
            c = self._conn.cursor()
            c.execute("INSERT INTO alert_contacts (name,role,email,phone) VALUES (?,?,?,?)",
                      (name, role, email, phone))
            self._conn.commit()
            return c.lastrowid

    def update_contact(self, cid, name, role, email, phone, active):
        with self._lock:
            self._conn.execute(
                "UPDATE alert_contacts SET name=?,role=?,email=?,phone=?,active=? WHERE id=?",
                (name, role, email, phone, int(active), cid))
            self._conn.commit()

    def delete_contact(self, cid):
        with self._lock:
            self._conn.execute("DELETE FROM alert_contacts WHERE id=?", (cid,))
            self._conn.commit()

    def upsert_camera(self, cam_id, name, status, lat, lon):
        with self._lock:
            self._conn.execute("""INSERT OR REPLACE INTO cameras
                (cam_id, name, status, lat, lon) VALUES (?,?,?,?,?)""",
                (cam_id, name, status, lat, lon))
            self._conn.commit()

    def log_notification(self, incident_id, channel, recipient, status, message=''):
        with self._lock:
            self._conn.execute("""INSERT INTO notifications
                (incident_id, channel, recipient, status, sent_at, message)
                VALUES (?,?,?,?,?,?)""",
                (incident_id, channel, recipient, status,
                 datetime.now().isoformat(), message))
            self._conn.commit()

    def get_notifications(self, incident_id=None, limit=100):
        q = "SELECT * FROM notifications"
        params = []
        if incident_id:
            q += " WHERE incident_id=?"
            params.append(incident_id)
        q += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            c = self._conn.cursor()
            c.execute(q, params)
            cols = [d[0] for d in c.description]
            return [dict(zip(cols, row)) for row in c.fetchall()]

    def get_smtp_config(self):
        with self._lock:
            c = self._conn.cursor()
            c.execute("SELECT * FROM smtp_config WHERE id=1")
            row = c.fetchone()
            if row:
                cols = [d[0] for d in c.description]
                return dict(zip(cols, row))
        return {}

    def save_smtp_config(self, host, port, user, password):
        with self._lock:
            self._conn.execute(
                "UPDATE smtp_config SET host=?,port=?,user=?,password=?,updated_at=datetime('now') WHERE id=1",
                (host, int(port), user, password))
            self._conn.commit()


# ─── Evidence Saver ────────────────────────────────────────────────────────────
def save_evidence(frame: np.ndarray, cam_id: str, incident_id, ts_str: str):
    ev_dir = os.path.join(BASE_DIR, 'evidence')
    os.makedirs(ev_dir, exist_ok=True)
    ts_clean = ts_str.replace(':', '-').replace(' ', '_')
    fname = f"acc_{cam_id}_{incident_id}_{ts_clean}.jpg"
    path = os.path.join(ev_dir, fname)
    cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return path, fname


# ─── Alert Manager ─────────────────────────────────────────────────────────────
class AlertManager:
    def __init__(self, db: Database):
        self._db = db
        self._log_dir = os.path.join(BASE_DIR, 'logs')
        os.makedirs(self._log_dir, exist_ok=True)

    def dispatch(self, incident_id, event: dict, snapshot_path: str = None):
        """Fire notifications in background threads."""
        threading.Thread(target=self._notify_all,
                         args=(incident_id, event, snapshot_path),
                         daemon=True).start()

    def _notify_all(self, incident_id, event, snapshot_path):
        contacts = self._db.get_contacts(active_only=True)
        smtp_cfg = self._db.get_smtp_config()

        smtp_ok = (smtp_cfg.get('user') and smtp_cfg.get('password') and
                   smtp_cfg.get('user') not in ('', 'your@email.com'))

        for contact in contacts:
            if contact.get('email'):
                if smtp_ok:
                    self._send_email(incident_id, event, contact, snapshot_path, smtp_cfg)
                else:
                    self._log_email_simulation(incident_id, event, contact)
            if contact.get('phone'):
                self._log_sms(incident_id, event, contact)

        # Attempt real Twilio SMS
        self._try_twilio(incident_id, event, contacts)

    def _send_email(self, incident_id, event, contact, snapshot_path, smtp_cfg):
        try:
            msg = MIMEMultipart()
            msg['From'] = smtp_cfg['user']
            msg['To'] = contact['email']
            sev = event.get('severity', 'MEDIUM')
            msg['Subject'] = f"🚨 ACCIDENT ALERT #{incident_id} – {sev} – GuardNet Pro"
            body = self._build_email_body(incident_id, event)
            msg.attach(MIMEText(body, 'html'))
            if snapshot_path and os.path.exists(snapshot_path):
                with open(snapshot_path, 'rb') as f:
                    part = MIMEBase('application', 'octet-stream')
                    part.set_payload(f.read())
                encoders.encode_base64(part)
                part.add_header('Content-Disposition',
                                f'attachment; filename=evidence_{incident_id}.jpg')
                msg.attach(part)
            host = smtp_cfg.get('host', 'smtp.gmail.com')
            port = int(smtp_cfg.get('port', 587))
            with smtplib.SMTP(host, port, timeout=15) as s:
                s.starttls()
                s.login(smtp_cfg['user'], smtp_cfg['password'])
                s.sendmail(smtp_cfg['user'], contact['email'], msg.as_string())
            self._db.log_notification(incident_id, 'EMAIL', contact['email'], 'SENT')
            LOG.info(f"[Email] ✅ Sent to {contact['email']}")
        except Exception as e:
            LOG.error(f"[Email] ❌ Failed to {contact['email']}: {e}")
            self._db.log_notification(incident_id, 'EMAIL', contact['email'],
                                      f'FAILED', str(e)[:200])

    def _log_email_simulation(self, incident_id, event, contact):
        msg = (f"[SIMULATED EMAIL] To: {contact['email']} | "
               f"Incident #{incident_id} | {event.get('severity','?')} | "
               f"{event.get('location','?')} | Conf: {event.get('confidence',0):.2%} | "
               f"GPS: {event.get('lat',0)},{event.get('lon',0)}")
        LOG.info(msg)
        with open(os.path.join(self._log_dir, 'notifications.log'), 'a') as f:
            f.write(f"{datetime.now().isoformat()} {msg}\n")
        self._db.log_notification(incident_id, 'EMAIL', contact['email'], 'SIMULATED')

    def _log_sms(self, incident_id, event, contact):
        body = (f"ACCIDENT #{incident_id} | {event.get('severity','?')} | "
                f"{event.get('location','?')} | {event.get('timestamp','?')} | "
                f"GPS: {event.get('gps_link','')}")
        msg = f"[SIMULATED SMS] To: {contact['phone']} | {body}"
        LOG.info(msg)
        with open(os.path.join(self._log_dir, 'sms_alerts.log'), 'a') as f:
            f.write(f"{datetime.now().isoformat()} {msg}\n")
        self._db.log_notification(incident_id, 'SMS', contact['phone'], 'SIMULATED')

    def _try_twilio(self, incident_id, event, contacts):
        sid = os.getenv('TWILIO_ACCOUNT_SID', '')
        token = os.getenv('TWILIO_AUTH_TOKEN', '')
        from_num = os.getenv('TWILIO_FROM_NUMBER', '')
        if not sid or sid == 'your_twilio_sid':
            return
        try:
            from twilio.rest import Client
            client = Client(sid, token)
            body = (f"🚨 ACCIDENT ALERT #{incident_id}\n"
                    f"Location: {event.get('location','?')}\n"
                    f"Severity: {event.get('severity','?')}\n"
                    f"Time: {event.get('timestamp','?')}\n"
                    f"GPS: {event.get('gps_link','')}")
            for c in contacts:
                if c.get('phone') and c['phone'].startswith('+'):
                    client.messages.create(body=body, from_=from_num, to=c['phone'])
                    self._db.log_notification(incident_id, 'SMS', c['phone'], 'SENT')
                    LOG.info(f"[Twilio SMS] Sent to {c['phone']}")
        except Exception as e:
            LOG.error(f"[Twilio] Failed: {e}")

    def _build_email_body(self, incident_id, event) -> str:
        sev = event.get('severity', 'MEDIUM')
        sev_color = {'CRITICAL': '#ff1744', 'HIGH': '#ff6d00', 'MEDIUM': '#ffab00'}.get(sev, '#666')
        loc = event.get('location', 'Unknown')
        ts = event.get('timestamp', '')
        cam = event.get('cam_id', '')
        conf = event.get('confidence', 0)
        lat = event.get('lat', 0)
        lon = event.get('lon', 0)
        gps = event.get('gps_link', f'https://maps.google.com/?q={lat},{lon}')
        return f"""
        <html><body style="font-family:Arial;background:#0a0a0a;color:#eee;padding:20px">
        <div style="max-width:620px;margin:auto;background:#111;border-radius:14px;
                    border:2px solid {sev_color};padding:28px">
          <h1 style="color:{sev_color};margin:0 0 6px;font-size:22px">
            🚨 ACCIDENT DETECTED
          </h1>
          <p style="color:#888;font-size:13px;margin:0 0 20px">GuardNet Pro – Automated Alert System</p>
          <div style="background:{sev_color}20;border-left:4px solid {sev_color};padding:12px;border-radius:6px;margin-bottom:20px">
            <span style="color:{sev_color};font-size:20px;font-weight:bold">{sev} SEVERITY</span>
          </div>
          <table style="width:100%;border-collapse:collapse">
            <tr><td style="color:#888;padding:8px 0;border-bottom:1px solid #222;width:140px">Incident ID</td>
                <td style="color:#fff;font-weight:bold;border-bottom:1px solid #222">#{incident_id}</td></tr>
            <tr><td style="color:#888;padding:8px 0;border-bottom:1px solid #222">Timestamp</td>
                <td style="color:#fff;border-bottom:1px solid #222">{ts}</td></tr>
            <tr><td style="color:#888;padding:8px 0;border-bottom:1px solid #222">Camera / Source</td>
                <td style="color:#fff;border-bottom:1px solid #222">{cam}</td></tr>
            <tr><td style="color:#888;padding:8px 0;border-bottom:1px solid #222">Location</td>
                <td style="color:#fff;border-bottom:1px solid #222">{loc}</td></tr>
            <tr><td style="color:#888;padding:8px 0;border-bottom:1px solid #222">Confidence</td>
                <td style="color:{sev_color};font-weight:bold;border-bottom:1px solid #222">{conf*100:.1f}%</td></tr>
            <tr><td style="color:#888;padding:8px 0">GPS Coordinates</td>
                <td><a href="{gps}" style="color:#00e5ff">
                    {lat:.6f}, {lon:.6f} — Open in Maps
                </a></td></tr>
          </table>
          <div style="margin-top:22px;padding:14px;background:#1a1a1a;border-radius:8px;
                      border-left:4px solid {sev_color}">
            <p style="color:#aaa;font-size:12px;margin:0">
              ⚠️ Evidence image attached to this email. Respond immediately.
              This is an automated alert from GuardNet Pro Accident Detection System.
              Do not reply to this email.
            </p>
          </div>
        </div></body></html>
        """
