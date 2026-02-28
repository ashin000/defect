"""FastAPI backend for AI defect detection and analytics."""

from __future__ import annotations

import io
import time
from datetime import datetime
from pathlib import Path
from typing import Any, List

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from ultralytics import YOLO

from database import DatabaseError, db
from models import BoundingBox, DetectionResult, LogEntry, PredictResponse, StatsResponse

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
ANNOTATED_DIR = BASE_DIR / "data" / "annotated"
MODEL_PATH = BASE_DIR / "model" / "best.pt"

DEFECT_CLASSES = ["crack", "scratch", "misalignment", "missing_part"]

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Defect Detection API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/images", StaticFiles(directory=BASE_DIR / "data"), name="images")


class Detector:
    """YOLOv8 inference helper class."""

    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {model_path}. Train first or place best.pt there."
            )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(model_path))
        self.model.to(self.device)

    def predict(self, image_bgr: np.ndarray, conf_threshold: float = 0.25) -> tuple[List[dict[str, Any]], np.ndarray]:
        """Return detections and annotated image array."""
        results = self.model.predict(
            source=image_bgr,
            conf=conf_threshold,
            device=self.device,
            imgsz=640,
            verbose=False,
        )
        result = results[0]

        detections: List[dict[str, Any]] = []
        for box in result.boxes:
            cls_idx = int(box.cls.item())
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            label = self.model.names.get(cls_idx, DEFECT_CLASSES[cls_idx] if cls_idx < len(DEFECT_CLASSES) else str(cls_idx))
            detections.append(
                {
                    "defect_type": label,
                    "confidence": round(confidence, 4),
                    "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                }
            )

        annotated = result.plot()
        return detections, annotated


detector: Detector | None = None


@app.on_event("startup")
def on_startup() -> None:
    """Initialize dependencies on API startup."""
    global detector
    db.initialize()
    detector = Detector(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "device": detector.device if detector else "unknown"}


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    batch_id: str | None = Form(default=None),
    conf_threshold: float = Form(default=0.25),
):
    """Run real-time defect detection for an uploaded image."""
    if file.content_type not in {"image/jpeg", "image/jpg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload JPG/PNG/WEBP.")

    if detector is None:
        raise HTTPException(status_code=500, detail="Model is not initialized.")

    if conf_threshold < 0 or conf_threshold > 1:
        raise HTTPException(status_code=400, detail="conf_threshold must be between 0 and 1.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    timestamp = datetime.utcnow()
    stem = timestamp.strftime("%Y%m%d_%H%M%S_%f")
    ext = Path(file.filename).suffix.lower() or ".jpg"

    upload_path = UPLOAD_DIR / f"{stem}{ext}"
    annotated_path = ANNOTATED_DIR / f"{stem}.jpg"

    with upload_path.open("wb") as f:
        f.write(content)

    start = time.perf_counter()
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        detections, annotated = detector.predict(image_bgr=image_bgr, conf_threshold=conf_threshold)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    cv2.imwrite(str(annotated_path), annotated)
    elapsed_ms = (time.perf_counter() - start) * 1000

    log_rows = [
        {
            "timestamp": timestamp,
            "defect_type": item["defect_type"],
            "confidence": item["confidence"],
            "image_path": f"/images/annotated/{annotated_path.name}",
            "batch_id": batch_id,
        }
        for item in detections
    ]

    try:
        db.insert_logs(log_rows)
    except DatabaseError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    response = PredictResponse(
        timestamp=timestamp,
        image_path=f"/images/annotated/{annotated_path.name}",
        detections=[DetectionResult(defect_type=d["defect_type"], confidence=d["confidence"], bounding_box=BoundingBox(**d["bounding_box"])) for d in detections],
        processing_time_ms=round(elapsed_ms, 2),
    )
    return response


@app.get("/logs", response_model=list[LogEntry])
def logs(limit: int = Query(default=200, ge=1, le=1000)):
    """Return recent defect detection logs."""
    try:
        return db.fetch_logs(limit=limit)
    except DatabaseError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/stats", response_model=StatsResponse)
def stats():
    """Return defect class frequencies."""
    try:
        freq = db.defect_stats()
    except DatabaseError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return StatsResponse(total_detections=sum(freq.values()), defect_frequency=freq)


@app.get("/report.csv")
def report_csv(limit: int = Query(default=1000, ge=1, le=10000)):
    """Download detection logs as CSV report."""
    import csv

    try:
        rows = db.fetch_logs(limit=limit)
    except DatabaseError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["id", "timestamp", "defect_type", "confidence", "image_path", "batch_id"],
    )
    writer.writeheader()
    writer.writerows(rows)
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=defect_report.csv"},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_, exc: Exception):
    """Fallback exception response with consistent shape."""
    return JSONResponse(status_code=500, content={"success": False, "detail": str(exc)})


@app.get("/")
def index() -> FileResponse:
    """Serve frontend entry page when backend and frontend are co-hosted."""
    frontend_index = BASE_DIR / "frontend" / "index.html"
    if frontend_index.exists():
        return FileResponse(frontend_index)
    raise HTTPException(status_code=404, detail="Frontend not found")
