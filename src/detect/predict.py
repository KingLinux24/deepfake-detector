import joblib
import numpy as np
from src.features.build import build_audio_vector, build_video_vector

audio_model = joblib.load("src/models/audio_iforest.joblib")
video_model = joblib.load("src/models/video_iforest.joblib")

def normalize(scores):
    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)

def predict(audio_path=None, video_path=None):
    results = {}

    if audio_path:
        av = build_audio_vector(audio_path).reshape(1, -1)
        a_score = -audio_model.decision_function(av)[0]
        results["audio_score"] = float(a_score)

    if video_path:
        vv = build_video_vector(video_path).reshape(1, -1)
        v_score = -video_model.decision_function(vv)[0]
        results["video_score"] = float(v_score)

    if results:
        risk = sum(results.values()) / len(results)
    else:
        risk = 0.0

    return {
        "risk_score": round(float(risk), 3),
        "components": results,
        "label": "suspected_deepfake" if risk > 0.6 else "likely_authentic"
    }
