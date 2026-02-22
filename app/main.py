from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from app.pipeline import EnhancedWeighingReader
from app.config import API_KEY, MODEL_PATH, GPU_ENABLED

app = FastAPI(title="Weighing Scale OCR API")

reader = EnhancedWeighingReader(MODEL_PATH, gpu=GPU_ENABLED)


class ImageRequest(BaseModel):
    image_url: str


@app.get("/")
def home():
    return {"status": "API running"}


@app.post("/predict")
def predict(data: ImageRequest, x_api_key: str = Header(None)):

    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    result = reader.process_url(data.image_url)

    if result["status"] != "success":
        raise HTTPException(status_code=400, detail=result.get("error"))

    return result