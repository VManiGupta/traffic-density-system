"""FastAPI application: dashboard, settings page, MJPEG stream,
stats, upload and control endpoints."""
import asyncio
import csv
import io
import os
import re
from typing import Any, Dict

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")
INDEX_PATH = os.path.join(STATIC_DIR, "index.html")
SETTINGS_PATH = os.path.join(STATIC_DIR, "settings.html")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm")
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB


def create_app(store, pipeline) -> FastAPI:
    app = FastAPI(
        title="Real-Time Traffic Density Management System",
        description="LiveVision AI: YOLOv8 + ByteTrack tracking, adaptive-PPM "
                    "speed analytics, 15-frame density voting, violation "
                    "detection and adaptive signal control.",
        version="1.0.0")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request, exc):  # pragma: no cover
        return JSONResponse({"error": "internal server error"}, status_code=500)

    # ------------------------------------------------------------ pages
    @app.get("/", response_class=HTMLResponse)
    def index():
        try:
            with open(INDEX_PATH, "r", encoding="utf-8") as fh:
                return HTMLResponse(fh.read())
        except OSError:
            return HTMLResponse("<h1>dashboard assets missing</h1>", status_code=500)

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as fh:
                return HTMLResponse(fh.read())
        except OSError:
            return HTMLResponse("<h1>settings page missing</h1>", status_code=500)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    # ------------------------------------------------------------- stats
    @app.get("/api/status")
    def status():
        return store.snapshot()

    @app.get("/api/stats")
    def stats():
        return store.stats()

    @app.get("/api/signal")
    def get_signal():
        return store.signal

    # ------------------------------------------------------- violations
    @app.get("/api/violations")
    def get_violations(limit: int = 50):
        return {
            "violations": store.violations_list(limit),
            "total": store.violation_total,
        }

    @app.post("/api/violations/clear")
    def clear_violations():
        store.clear_violations()
        return {"ok": True}

    @app.get("/api/violations/{violation_id}/image")
    def violation_image(violation_id: int):
        jpeg = store.evidence(violation_id)
        if jpeg is None:
            return JSONResponse({"error": "no image"}, status_code=404)
        return Response(jpeg, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/violations.csv")
    def violations_csv():
        out = io.StringIO()
        fields = ["id", "time", "type", "vehicle", "track_id", "speed_kmph",
                  "limit_kmph", "detail"]
        writer = csv.DictWriter(out, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(store.violations_list(200))
        return Response(out.getvalue(), media_type="text/csv", headers={
            "Content-Disposition": "attachment; filename=violations.csv"})

    @app.post("/api/reset")
    def reset():
        store.reset_analytics()
        return {"ok": True, "message": "counters reset"}

    # ------------------------------------------------------------- video
    @app.get("/api/snapshot")
    def snapshot():
        jpeg = store.get_jpeg()
        if jpeg is None:
            return JSONResponse({"error": "no frame available yet"}, status_code=404)
        return Response(content=jpeg, media_type="image/jpeg")

    @app.get("/api/video_feed")
    async def video_feed(request: Request):
        async def generate():
            last_seq = -1
            while not await request.is_disconnected():
                jpeg, seq = store.get_frame()
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                await asyncio.sleep(0.015)
        return StreamingResponse(
            generate(), media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"})

    @app.get("/api/videos")
    def videos():
        """Videos available in uploads/, for the source picker."""
        try:
            names = sorted(n for n in os.listdir(UPLOAD_DIR)
                           if n.lower().endswith(VIDEO_EXTENSIONS))
        except OSError:
            names = []
        return {"videos": [{
            "name": n, "path": f"uploads/{n}",
            "size": os.path.getsize(os.path.join(UPLOAD_DIR, n))} for n in names]}

    # --------------------------------------------------------- controls
    @app.post("/api/run")
    def set_running(payload: Dict[str, Any]):
        running = payload.get("running")
        if not isinstance(running, bool):
            return JSONResponse({"ok": False, "error": "running must be a boolean"},
                                status_code=400)
        _ok, msg = pipeline.set_running(running)
        return {"ok": True, "message": msg}

    @app.get("/api/settings")
    def get_settings():
        return pipeline.get_settings()

    @app.post("/api/source")
    def set_source(payload: Dict[str, Any]):
        ok, msg = pipeline.set_source(payload.get("source", ""))
        if ok:
            return {"ok": True, "message": msg}
        return JSONResponse({"ok": False, "error": msg}, status_code=400)

    @app.post("/api/model")
    def set_model(payload: Dict[str, Any]):
        ok, msg = pipeline.set_model(payload.get("model", ""))
        if ok:
            return {"ok": True, "message": msg}
        return JSONResponse({"ok": False, "error": msg}, status_code=400)

    @app.post("/api/upload")
    async def upload_video(file: UploadFile = File(...)):
        name = os.path.basename(file.filename or "")
        if not name or not name.lower().endswith(VIDEO_EXTENSIONS):
            return JSONResponse(
                {"ok": False,
                 "error": "unsupported file type (allowed: "
                          + ", ".join(VIDEO_EXTENSIONS) + ")"},
                status_code=400)
        try:
            os.makedirs(UPLOAD_DIR, exist_ok=True)
        except OSError as exc:
            return JSONResponse({"ok": False, "error": f"cannot create uploads dir: {exc}"},
                                status_code=500)
        # never overwrite: the existing file may be playing right now
        stem, ext = os.path.splitext(name)
        stem = re.sub(r"[^\w\-. ]", "_", stem)[:80] or "video"
        path, n = os.path.join(UPLOAD_DIR, stem + ext), 1
        while os.path.exists(path):
            path, n = os.path.join(UPLOAD_DIR, f"{stem}-{n}{ext}"), n + 1
        try:
            size = 0
            with open(path, "wb") as fh:
                while True:
                    chunk = await file.read(1 << 20)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        fh.close()
                        os.remove(path)
                        return JSONResponse(
                            {"ok": False, "error": "file too large (max 2 GB)"},
                            status_code=400)
                    fh.write(chunk)
            if size == 0:
                os.remove(path)
                return JSONResponse({"ok": False, "error": "empty file"},
                                    status_code=400)
        except OSError as exc:
            if os.path.exists(path):
                os.remove(path)
            return JSONResponse({"ok": False, "error": f"could not save file: {exc}"},
                                status_code=500)
        path = f"uploads/{os.path.basename(path)}"
        ok, msg = await asyncio.to_thread(pipeline.set_source, path)
        if ok:
            return {"ok": True, "message": msg, "path": path}
        os.remove(os.path.join(BASE_DIR, path))      # not a playable video
        return JSONResponse({"ok": False, "error": msg}, status_code=400)

    @app.post("/api/signal")
    def set_signal(payload: Dict[str, Any]):
        mode = payload.get("mode", "auto")
        ok, msg = pipeline.set_signal_mode(
            mode, payload.get("A"), payload.get("B"))
        if ok:
            return {"ok": True, "message": msg}
        return JSONResponse({"ok": False, "error": msg}, status_code=400)

    @app.post("/api/settings")
    def set_settings(payload: Dict[str, Any]):
        ok, msg = pipeline.apply_settings(payload)
        if ok:
            return {"ok": True, "message": msg}
        return JSONResponse({"ok": False, "error": msg}, status_code=400)

    @app.post("/api/calibration")
    def set_calibration(payload: Dict[str, Any]):
        ok, msg = pipeline.apply_calibration(payload)
        if ok:
            return {"ok": True, "message": msg}
        return JSONResponse({"ok": False, "error": msg}, status_code=400)

    return app