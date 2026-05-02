
import sys
sys.path.insert(0, r"D:\YOLO\yolo_platform")

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import uvicorn
import numpy as np
from PIL import Image
import io

app = FastAPI(title="YOLO API", version="1.0.0")
model = YOLO(r"D:/YOLO/yolo_platform/runs/train/exp_20260330_155812/weights/best.pt")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    results = model(image)
    
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                detections.append({
                    "class": int(box.cls),
                    "class_name": result.names[int(box.cls)],
                    "confidence": float(box.conf),
                    "bbox": box.xyxy.tolist()[0]
                })
    
    return JSONResponse(content={"detections": detections, "count": len(detections)})

@app.get("/health")
async def health():
    return {"status": "ok", "model": "loaded"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
