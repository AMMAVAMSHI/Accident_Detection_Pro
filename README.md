# GuardNet Pro — Real-Time Accident Detection System

A complete ML-powered road accident detection and emergency notification system.

## ✅ Features

| Feature | Status |
|---|---|
| Live Webcam Detection | ✅ |
| Video File Upload Detection | ✅ |
| Image Upload Detection | ✅ |
| RTSP / IP Camera Support | ✅ |
| Email Alerts with Evidence Photos | ✅ |
| SMS Alerts (Twilio) | ✅ Optional |
| Contact Management (Add/Edit/Delete) | ✅ |
| SMTP Configuration from UI | ✅ |
| GPS Location in Alerts | ✅ |
| Google Maps Links | ✅ |
| Real-Time Dashboard | ✅ |
| Incident Log & History | ✅ |
| Evidence Photo Archive | ✅ |
| Multiple Camera Support | ✅ |

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment (optional — can also set from UI)
```bash
cp .env.example .env
# Edit .env with your SMTP credentials
```

### 3. Run
```bash
python app.py
```

### 4. Open dashboard
```
http://localhost:5050
```

---

## 📧 Email Configuration

### From the UI (recommended):
1. Open dashboard → **Settings** page
2. Enter your Gmail address and App Password
3. Click **Save Config**
4. Send a **Test Email** to verify

### Gmail App Password Setup:
1. Enable 2FA on your Google account
2. Go to: https://myaccount.google.com/apppasswords
3. Create an App Password for "Mail"
4. Use that 16-character password in Settings

---

## 👥 Adding Alert Contacts

1. Go to **Contacts** page in dashboard
2. Click **Add Contact**
3. Fill in Name, Role, Email, Phone
4. Save — they will receive alerts for ALL future accidents

Roles: **Police**, **Hospital**, **Traffic Authority**, **Admin**

---

## 📹 Detection Modes

### Live Webcam
- CAM-01 connects to your PC webcam automatically
- Continuously monitors and detects accidents
- Sends alerts immediately on detection

### Video Upload
- Upload any MP4, AVI, MOV, MKV, WebM file
- System analyzes frame by frame
- Reports all detected accident events with timestamps
- Sends email alerts for each detected accident

### Image Upload
- Upload JPG, PNG, BMP, WebP images
- Instant single-frame analysis
- Returns annotated result image
- Sends alert if accident detected

### IP Cameras (RTSP)
- Add via **Camera Management → Add Camera**
- Source format: `rtsp://username:password@192.168.1.100:554/live`

---

## 🗺️ GPS & Location

- Each camera/upload has GPS coordinates (lat/lon)
- All alerts include Google Maps links
- Contacts receive clickable location links in emails

---

## 📱 SMS Alerts (Optional)

Set Twilio credentials in `.env`:
```
TWILIO_ACCOUNT_SID=your_sid
TWILIO_AUTH_TOKEN=your_token
TWILIO_FROM_NUMBER=+1XXXXXXXXXX
```
Phone numbers in contacts must include country code (e.g. +919876543210).

---

## 📁 Project Structure

```
guardnet_pro/
├── app.py                          # Main Flask application
├── requirements.txt
├── .env.example
├── backend/
│   ├── core/
│   │   ├── engine.py              # ML detection pipeline
│   │   ├── camera.py              # Camera worker & streaming
│   │   ├── media_processor.py     # Video/image upload processing
│   │   └── notifications.py       # Database + Email + SMS alerts
│   └── models/
│       └── trainer.py             # Model training utilities
├── templates/
│   └── index.html                 # Dashboard UI
├── data/
│   └── models/                    # Pre-trained ML models
├── evidence/                      # Saved accident snapshots
├── uploads/                       # Temporary upload storage
└── logs/                          # System and notification logs
```
