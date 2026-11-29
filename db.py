"""Supabase integration (Postgres via PostgREST + Storage) using plain HTTP.

Environment variables
  SUPABASE_URL          https://<project-ref>.supabase.co
  SUPABASE_SERVICE_KEY  service_role / secret key (SERVER ONLY, never in the browser)
  SUPABASE_BUCKET       storage bucket name (default: results)

If SUPABASE_URL or SUPABASE_SERVICE_KEY is missing, enabled() is False and the app
runs without a database.
"""
import mimetypes
import os

import requests

try:  # optional: load a local .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

TIMEOUT = 120


def _cfg():
    return (os.environ.get("SUPABASE_URL", "").strip().rstrip("/"),
            os.environ.get("SUPABASE_SERVICE_KEY", "").strip(),
            os.environ.get("SUPABASE_BUCKET", "results").strip() or "results")


def enabled():
    url, key, _ = _cfg()
    return bool(url and key)


def _headers(extra=None):
    _, key, _ = _cfg()
    h = {"apikey": key}
    if key.startswith("eyJ"):  # legacy JWT service_role key; new sb_secret_ keys use apikey only
        h["Authorization"] = f"Bearer {key}"
    if extra:
        h.update(extra)
    return h


def _check(r):
    if not r.ok:
        raise RuntimeError(f"Supabase {r.request.method} {r.request.path_url.split('?')[0]} "
                           f"-> {r.status_code}: {r.text[:300]}")
    return r


def public_url(path):
    url, _, bucket = _cfg()
    return f"{url}/storage/v1/object/public/{bucket}/{path}"


# ---------------------------------------------------------------- storage
def upload_file(local_path, remote_path):
    """Upload a file to the bucket and return its public URL."""
    url, _, bucket = _cfg()
    ctype = mimetypes.guess_type(local_path)[0] or "application/octet-stream"
    with open(local_path, "rb") as f:
        r = requests.post(f"{url}/storage/v1/object/{bucket}/{remote_path}",
                          headers=_headers({"Content-Type": ctype, "x-upsert": "true"}),
                          data=f, timeout=TIMEOUT)
    _check(r)
    return public_url(remote_path)


def remove_files(paths):
    if not paths:
        return
    url, _, bucket = _cfg()
    r = requests.delete(f"{url}/storage/v1/object/{bucket}",
                        headers=_headers({"Content-Type": "application/json"}),
                        json={"prefixes": paths}, timeout=TIMEOUT)
    _check(r)


# ---------------------------------------------------------------- tables
def insert_analysis(row):
    url, _, _ = _cfg()
    r = requests.post(f"{url}/rest/v1/analyses",
                      headers=_headers({"Content-Type": "application/json",
                                        "Prefer": "return=minimal"}),
                      json=row, timeout=TIMEOUT)
    _check(r)


def insert_frame_stats(rows, chunk=500):
    url, _, _ = _cfg()
    for i in range(0, len(rows), chunk):
        r = requests.post(f"{url}/rest/v1/frame_stats",
                          headers=_headers({"Content-Type": "application/json",
                                            "Prefer": "return=minimal"}),
                          json=rows[i:i + chunk], timeout=TIMEOUT)
        _check(r)


def list_analyses(limit=25):
    url, _, _ = _cfg()
    r = requests.get(f"{url}/rest/v1/analyses",
                     headers=_headers(),
                     params={"select": "*", "order": "created_at.desc", "limit": limit},
                     timeout=TIMEOUT)
    return _check(r).json()


def get_analysis(analysis_id):
    url, _, _ = _cfg()
    r = requests.get(f"{url}/rest/v1/analyses", headers=_headers(),
                     params={"select": "*", "id": f"eq.{analysis_id}"}, timeout=TIMEOUT)
    rows = _check(r).json()
    return rows[0] if rows else None


def frame_stats(analysis_id):
    url, _, _ = _cfg()
    r = requests.get(f"{url}/rest/v1/frame_stats", headers=_headers(),
                     params={"select": "frame,objects,faces,motion,flow",
                             "analysis_id": f"eq.{analysis_id}", "order": "frame.asc",
                             "limit": 1000}, timeout=TIMEOUT)
    return _check(r).json()


def delete_analysis(analysis_id):
    """Delete the row (frame_stats cascade) and its stored files."""
    row = get_analysis(analysis_id)
    if row is None:
        return False
    names = row.get("stored_files") or []
    remove_files([f"{analysis_id}/{n}" for n in names])
    url, _, _ = _cfg()
    r = requests.delete(f"{url}/rest/v1/analyses", headers=_headers(),
                        params={"id": f"eq.{analysis_id}"}, timeout=TIMEOUT)
    _check(r)
    return True
