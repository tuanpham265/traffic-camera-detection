"""A traffic camera service: a web page sends video frames, YOLOv8n finds the road users in each frame."""
import asyncio
import os
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from detector import TRAFFIC, Detector

detector = Detector(os.getenv("MODEL", "yolov8n.onnx"), threads=int(os.getenv("NUM_THREADS", "2")))
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")


def answer(data: bytes):
    """JPEG bytes -> the boxes, the count per class and the time of the detection."""
    t = time.perf_counter()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("the data is not an image")
    boxes = detector.detect(img)
    counts = {}
    for b in boxes:
        counts[b["label"]] = counts.get(b["label"], 0) + 1
    return {"boxes": boxes, "counts": counts, "ms": round(1000 * (time.perf_counter() - t), 1)}


@app.get("/")
def page():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "input": [detector.h, detector.w], "classes": list(TRAFFIC.values())}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    try:
        return answer(await file.read())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.websocket("/ws")
async def stream(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_bytes()                       # one JPEG frame from the page
            try:
                reply = await asyncio.to_thread(answer, data)     # the detection runs outside the event loop
            except ValueError as e:
                reply = {"error": str(e)}
            await ws.send_json(reply)
    except WebSocketDisconnect:
        pass
