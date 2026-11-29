# AI-Powered Smart Surveillance and Object Detection System

Flask backend + custom HTML/CSS/JS web UI. Covers: image processing, segmentation,
HOG/ORB features, Haar face detection, YOLO detection, MOG2 + optical-flow motion,
object tracking, OCR, and a dashboard.

## Files (ALL of these must be in your GitHub repo root)

```
app.py                   Flask server (API + job queue)
db.py                    Supabase client (Postgres + Storage)
supabase_schema.sql      Run once in Supabase SQL Editor
.env.example             Template for local Supabase keys
smart_surveillance.py    Computer-vision pipeline (all 9 modules)
templates/index.html     Web UI
static/style.css         UI styling
static/app.js            UI logic
requirements.txt         Python dependencies
Dockerfile               Render build (installs Tesseract, ffmpeg, PyTorch CPU, YOLO weights)
render.yaml              Render blueprint
.dockerignore  .gitignore
```

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py                     # open http://localhost:8000
```
OCR needs the Tesseract engine (Windows: https://github.com/UB-Mannheim/tesseract/wiki).
Everything else works without it.

## Supabase setup (database + file storage)

1. Create a project at https://supabase.com.
2. Dashboard -> SQL Editor -> New query -> paste `supabase_schema.sql` -> Run.
   This creates the `analyses` and `frame_stats` tables and a public `results` storage bucket.
3. Dashboard -> Project Settings -> API (or API Keys): copy the **Project URL** and the
   **service_role / secret** key.
4. Local: copy `.env.example` to `.env` and fill in the values.
   Render: Environment tab -> set `SUPABASE_URL` and `SUPABASE_SERVICE_KEY`.

The service key is a server-side secret. Never put it in `static/app.js` or commit `.env`.
Without these variables the app still works, just without history.

What gets stored: one row per analysis (file name, frame count, max objects/faces, motion %,
detected classes, OCR text, file URLs), one row per frame in `frame_stats`, and the result
video / report / images in the `results` bucket.

## Command-line mode (no web UI)

```bash
python smart_surveillance.py --source video.mp4 --out output
```

## Deploy on Render

1. Push every file above to a GitHub repo (see root-level check below).
2. Render dashboard -> New -> Blueprint -> pick the repo -> Apply.
   (or New -> Web Service -> Runtime: Docker, Health Check Path: /health)
3. Add the Supabase environment variables (see above).
   Use an instance with at least 2 GB RAM. 512 MB will run out of memory.
4. First build takes ~10-15 minutes.

Root-level check: on GitHub you must see `Dockerfile` and `app.py` directly in the
repo's main page, not inside a subfolder.

## API

| Method | Path | Purpose |
|--------|------|---------|
| POST | /api/analyze | upload file (+ max_frames, ocr_every, kmeans) -> job_id |
| GET | /api/status/<id> | progress and results |
| GET | /api/live/<id> | latest dashboard frame |
| GET | /files/<id>/<name> | result files |
| GET | /api/config | whether Supabase is enabled |
| GET | /api/history | saved analyses (newest first) |
| GET | /api/history/<id>/frames | per-frame stats for one analysis |
| DELETE | /api/history/<id> | delete row + stored files |
| GET | /health | health check |
