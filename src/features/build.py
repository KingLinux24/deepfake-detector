import numpy as np
from src.audio.features import extract_audio_features
from src.video.frames import sample_frames
from src.video.embed import embed_frame

def build_audio_vector(path: str) -> np.ndarray:
    f = extract_audio_features(path)
    return np.array(list(f.values()))

def build_video_vector(path: str) -> np.ndarray:
    frames = sample_frames(path)
    embs = [embed_frame(f) for f in frames[:20]]
    return np.mean(np.vstack(embs), axis=0)
