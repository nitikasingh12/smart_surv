"""Flask web server for the AI-Powered Smart Surveillance System.

Endpoints
  GET  /                      web UI
  POST /api/analyze           upload image/video -> {job_id}
  GET  /api/status/<job_id>   progress + results (JSON)
  GET  /api/live/<job_id>     latest dashboard frame (JPEG) while processing
  GET  /files/<job_id>/<name> result files (dashboard.png, dashboard.mp4, report.png, snap_N.jpg)
  GET  /health                health check for Render
"""
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file

import db
from smart_surveillance import PANEL_H, PANEL_W, SmartSurveillance

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
JOB_TTL = 60 * 60  # delete finished jobs after 1 hour

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB upload limit

WORK_DIR = tempfile.mkdtemp(prefix="smart_surveillance_")
JOBS = {}
JOBS_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()  # one analysis at a time keeps memory use bounded


# ---------------------------------------------------------------- helpers
def jpeg(img, quality=75):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def to_h264(src, dst):
    """Re-encode so every browser can play the video. Returns True on success."""
    try:
        r = subprocess.run(["ffmpeg", "-y", "-i", src, "-vcodec", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst],
                           capture_output=True, timeout=300)
        return r.returncode == 0 and os.path.exists(dst)
    except Exception:
        return False


def cleanup_old_jobs():
    now = time.time()
    with JOBS_LOCK:
        stale = [j for j, v in JOBS.items()
                 if v["status"] in ("done", "error") and now - v["created"] > JOB_TTL]
        for j in stale:
            JOBS.pop(j, None)
            shutil.rmtree(os.path.join(WORK_DIR, j), ignore_errors=True)


def summarize(system, frames):
    st = system.stats
    return {
        "frames": frames,
        "max_objects": int(max(st["objects"] or [0])),
        "max_faces": int(max(st["faces"] or [0])),
        "avg_motion_pct": round(float(np.mean(st["motion"] or [0])) * 100, 2),
        "classes": dict(st["classes"]),
    }


# ---------------------------------------------------------------- supabase
def persist(job_id, job, filename, system):
    """Upload result files to Supabase Storage and save rows to Postgres.
    A database failure never fails the analysis; it is reported in job['db_error']."""
    try:
        out_dir = os.path.join(WORK_DIR, job_id)
        f = job["files"]
        names = [n for n in (f.get("video"), f.get("report"), f.get("dashboard")) if n]
        names += f.get("snaps", [])
        urls = {n: db.upload_file(os.path.join(out_dir, n), f"{job_id}/{n}") for n in names}
        sm = job["summary"]
        db.insert_analysis({
            "id": job_id, "kind": job["kind"], "filename": filename,
            "frames": sm["frames"], "max_objects": sm["max_objects"],
            "max_faces": sm["max_faces"], "avg_motion_pct": sm["avg_motion_pct"],
            "classes": sm["classes"], "ocr_text": job["text"],
            "video_url": urls.get(f.get("video")),
            "report_url": urls.get(f.get("report")),
            "dashboard_url": urls.get(f.get("dashboard")),
            "snapshot_urls": [urls[n] for n in f.get("snaps", [])],
            "stored_files": names,
        })
        st = system.stats
        db.insert_frame_stats([
            {"analysis_id": job_id, "frame": int(st["frame"][i]),
             "objects": int(st["objects"][i]), "faces": int(st["faces"][i]),
             "motion": float(st["motion"][i]), "flow": float(st["flow"][i])}
            for i in range(len(st["frame"]))])
        job["saved"] = True
    except Exception as e:
        job["db_error"] = str(e)


# ---------------------------------------------------------------- worker
def run_job(job_id, path, kind, filename, max_frames, ocr_every, use_kmeans):
    job = JOBS[job_id]
    out_dir = os.path.join(WORK_DIR, job_id)
    try:
        with RUN_LOCK:
            job["status"] = "running"
            if kind == "image":
                img = cv2.imread(path)
                if img is None:
                    raise ValueError("Could not read that image.")
                system = SmartSurveillance(ocr_every=1, use_kmeans=use_kmeans)
                board = system.process(img, 0, tracking=False)
                cv2.imwrite(os.path.join(out_dir, "dashboard.png"), board)
                job["live"] = jpeg(board)
                job["text"] = system.last_text
                job["summary"] = summarize(system, 1)
                job["files"] = {"dashboard": "dashboard.png"}
            else:
                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    raise ValueError("Could not open that video.")
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
                total = max(1, min(total, max_frames))
                job["total"] = total
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                raw_path = os.path.join(out_dir, "raw.mp4")
                writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (PANEL_W * 3, PANEL_H * 2))
                system = SmartSurveillance(ocr_every=ocr_every, use_kmeans=use_kmeans)
                snaps, snap_every, idx = [], max(1, total // 6), 0
                while idx < total:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    board = system.process(frame, idx)
                    writer.write(board)
                    if idx % snap_every == 0 and len(snaps) < 6:
                        name = f"snap_{len(snaps)}.jpg"
                        cv2.imwrite(os.path.join(out_dir, name), board)
                        snaps.append(name)
                    if idx % 3 == 0:
                        job["live"] = jpeg(board, 65)
                    idx += 1
                    job["done_frames"] = idx
                cap.release()
                writer.release()
                if idx == 0:
                    raise ValueError("The video has no readable frames.")
                system.report(os.path.join(out_dir, "report.png"))
                final = os.path.join(out_dir, "dashboard.mp4")
                if not to_h264(raw_path, final):
                    shutil.copy(raw_path, final)  # fallback: may not play in all browsers
                os.remove(raw_path)
                job["text"] = system.last_text
                job["summary"] = summarize(system, idx)
                job["files"] = {"video": "dashboard.mp4", "report": "report.png",
                                "snaps": snaps}
            if db.enabled():
                job["status"] = "saving"
                persist(job_id, job, filename, system)
            job["status"] = "done"
    except Exception as e:  # report any failure to the UI
        job["status"] = "error"
        job["error"] = str(e)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


# ---------------------------------------------------------------- routes
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/config")
def config():
    return jsonify(database=db.enabled())


@app.get("/api/history")
def history():
    if not db.enabled():
        return jsonify(error="Database not configured."), 503
    try:
        return jsonify(items=db.list_analyses())
    except Exception as e:
        return jsonify(error=str(e)), 502


@app.get("/api/history/<analysis_id>/frames")
def history_frames(analysis_id):
    if not db.enabled():
        return jsonify(error="Database not configured."), 503
    try:
        return jsonify(frames=db.frame_stats(analysis_id))
    except Exception as e:
        return jsonify(error=str(e)), 502


@app.delete("/api/history/<analysis_id>")
def history_delete(analysis_id):
    if not db.enabled():
        return jsonify(error="Database not configured."), 503
    try:
        return jsonify(deleted=db.delete_analysis(analysis_id))
    except Exception as e:
        return jsonify(error=str(e)), 502


@app.get("/health")
def health():
    return "ok"


@app.post("/api/analyze")
def analyze():
    cleanup_old_jobs()
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(error="No file uploaded."), 400
    ext = os.path.splitext(f.filename.lower())[1]
    if ext in IMAGE_EXT:
        kind = "image"
    elif ext in VIDEO_EXT:
        kind = "video"
    else:
        return jsonify(error="Unsupported file type."), 400

    def num(name, default, lo, hi):
        try:
            return max(lo, min(hi, int(request.form.get(name, default))))
        except ValueError:
            return default

    max_frames = num("max_frames", 150, 10, 600)
    ocr_every = num("ocr_every", 30, 1, 300)
    use_kmeans = request.form.get("kmeans") == "true"

    job_id = uuid.uuid4().hex[:12]
    out_dir = os.path.join(WORK_DIR, job_id)
    os.makedirs(out_dir)
    path = os.path.join(out_dir, "upload" + ext)
    f.save(path)

    JOBS[job_id] = {"status": "queued", "kind": kind, "created": time.time(),
                    "done_frames": 0, "total": 1, "live": None, "text": "",
                    "summary": None, "files": {}, "error": None,
                    "filename": f.filename, "saved": False, "db_error": None}
    threading.Thread(target=run_job, daemon=True,
                     args=(job_id, path, kind, f.filename, max_frames, ocr_every, use_kmeans)).start()
    return jsonify(job_id=job_id)


@app.get("/api/status/<job_id>")
def status(job_id):
    job = JOBS.get(job_id)
    if job is None:
        return jsonify(error="Unknown or expired job."), 404
    return jsonify(status=job["status"], kind=job["kind"],
                   done_frames=job["done_frames"], total=job["total"],
                   has_live=job["live"] is not None, text=job["text"],
                   summary=job["summary"], files=job["files"], error=job["error"],
                   saved=job["saved"], db_error=job["db_error"])


@app.get("/api/live/<job_id>")
def live(job_id):
    job = JOBS.get(job_id)
    if job is None or not job["live"]:
        abort(404)
    from flask import Response
    return Response(job["live"], mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/files/<job_id>/<name>")
def files(job_id, name):
    if job_id not in JOBS or name != os.path.basename(name):
        abort(404)
    path = os.path.join(WORK_DIR, job_id, name)
    if not os.path.isfile(path) or name.startswith("upload"):
        abort(404)
    return send_file(path, conditional=True,
                     as_attachment=request.args.get("download") == "1")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=False)
