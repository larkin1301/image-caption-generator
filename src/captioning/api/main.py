from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from caption-generator.inference import CaptionGenerator

app = FastAPI(title="Image Captioning API")

generator = CaptionGenerator(
    model_path=Path("artifacts/model.keras"),
    tokenizer_path=Path("artifacts/tokenizer.pkl"),
    runtime_path=Path("artifacts/config.json"),
)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/caption")
async def caption_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    suffix = Path(file.filename).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=True, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        caption = generator.caption_image(tmp.name)

    return JSONResponse({"caption": caption})
