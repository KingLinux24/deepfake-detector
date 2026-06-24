import librosa
import numpy as np

def extract_audio_features(path: str) -> dict:
    y, sr = librosa.load(path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)

    return {
        "mfcc_mean": float(np.mean(mfcc)),
        "mfcc_std": float(np.std(mfcc)),
        "spectral_centroid_mean": float(np.mean(spec_centroid)),
        "zcr_mean": float(np.mean(zcr))
    }
