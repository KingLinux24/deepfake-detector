from fastapi import FastAPI
from pydantic import BaseModel
from src.detect.predict import predict

app = FastAPI(title="Deepfake Detector", version="1.0")

class Req(BaseModel):
    audio_path: str | None = None
    video_path: str | None = None

@app.post("/analyze")
def analyze(req: Req):
    return predict(req.audio_path, req.video_path)
