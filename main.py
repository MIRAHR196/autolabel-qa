import io
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageDraw
from sqlalchemy.orm import Session
from ultralytics import YOLO

import models
from database import engine, get_db

models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="AutoLabel QA API")

model = YOLO("yolov8s.pt")
CONFIDENCE_THRESHOLD = 0.5


@app.post("/annotate")
async def annotate_image(file: UploadFile = File(...), db: Session = Depends(get_db)):
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Please upload a valid image file")

    img_w, img_h = image.size
    results = model(image, conf=0.35)[0]

    annotations = []
    needs_review = False

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = round(float(box.conf[0]), 3)
        cls_id = int(box.cls[0])
        label = results.names[cls_id]

        if conf < CONFIDENCE_THRESHOLD:
            needs_review = True

        annotations.append({
            "type": "rectanglelabels",
            "from_name": "label",
            "to_name": "image",
            "original_width": img_w,
            "original_height": img_h,
            "value": {
                "x": round((x1 / img_w) * 100, 2),
                "y": round((y1 / img_h) * 100, 2),
                "width": round(((x2 - x1) / img_w) * 100, 2),
                "height": round(((y2 - y1) / img_h) * 100, 2),
                "rectanglelabels": [label],
            },
            "score": conf,
        })

    if len(annotations) == 0:
        needs_review = True

    qa_status = "needs_review" if needs_review else "auto_approved"

    record = models.Prediction(
        filename=file.filename,
        total_objects=len(annotations),
        qa_status=qa_status,
        annotations=annotations,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "id": record.id,
        "filename": file.filename,
        "image_size": {"width": img_w, "height": img_h},
        "total_objects": len(annotations),
        "qa_status": qa_status,
        "annotations": annotations,
    }


@app.post("/annotate/preview")
async def preview_image(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Please upload a valid image file")

    results = model(image, conf=0.35)[0]
    draw = ImageDraw.Draw(image)

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = round(float(box.conf[0]), 3)
        cls_id = int(box.cls[0])
        label = results.names[cls_id]

        color = "green" if conf >= CONFIDENCE_THRESHOLD else "red"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1, max(0, y1 - 15)), f"{label} {conf}", fill=color)

    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return Response(content=buf.getvalue(), media_type="image/jpeg")


@app.get("/reviews")
def get_needs_review(db: Session = Depends(get_db)):
    return db.query(models.Prediction).filter(
        models.Prediction.qa_status == "needs_review"
    ).all()


@app.patch("/reviews/{prediction_id}/approve")
def approve_prediction(prediction_id: int, db: Session = Depends(get_db)):
    record = db.query(models.Prediction).filter(models.Prediction.id == prediction_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Prediction not found")

    record.qa_status = "human_approved"
    db.commit()
    db.refresh(record)
    return {"id": record.id, "filename": record.filename, "qa_status": record.qa_status}