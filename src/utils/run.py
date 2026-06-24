from pathlib import Path
from src.detect.predict import predict
from src.reporting.write_md import write

def main():
    audio = "data/raw/audio/sample_voice.wav"
    video = "data/raw/video/sample_video.mp4"

    result = predict(audio_path=audio, video_path=video)
    write(result, Path("docs/examples/deepfake_report.md"))

if __name__ == "__main__":
    main()
