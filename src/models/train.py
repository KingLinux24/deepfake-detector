import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from pathlib import Path
from src.features.build import build_audio_vector, build_video_vector

OUT = Path("src/models")
OUT.mkdir(parents=True, exist_ok=True)

def train_model(X: np.ndarray, name: str):
    clf = IsolationForest(
        n_estimators=300,
        contamination=0.05,
        random_state=42
    )
    clf.fit(X)
    joblib.dump(clf, OUT / f"{name}.joblib")
    print(f"Successfully trained and saved {name}_iforest.joblib")

if __name__ == "__main__":
    print("Extracting features from sample files to initialize models...")
    
    # 1. Define paths to your sample data files
    audio_path = "data/raw/audio/sample_voice.wav"
    video_path = "data/raw/video/sample_video.mp4"
    
    # 2. Extract baseline feature vectors
    a_vec = build_audio_vector(audio_path).reshape(1, -1)
    v_vec = build_video_vector(video_path).reshape(1, -1)
    
    # 3. For an Isolation Forest to fit, it expects multiple samples. 
    # For baseline initialization, we can repeat our authentic sample 
    # slightly with tiny random variations to give it a normal baseline.
    X_audio = np.vstack([a_vec + np.random.normal(0, 1e-4, a_vec.shape) for _ in range(10)])
    X_video = np.vstack([v_vec + np.random.normal(0, 1e-4, v_vec.shape) for _ in range(10)])
    
    # 4. Train and save models
    train_model(X_audio, "audio_iforest")
    train_model(X_video, "video_iforest")
