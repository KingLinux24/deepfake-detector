# Deepfake Detector

**Author:** Israel Mbiyavanga David

A multi-modal deepfake detection system that analyzes audio and video evidence to flag likely synthetic or manipulated media. The system uses classical ML and pretrained embeddings to produce explainable scores per modality, suitable for SOC and fraud teams.

## Overview

### Why Deepfakes are a Cybersecurity Threat

Deepfakes represent a significant and evolving threat to cybersecurity:

- **Social Engineering Attacks:** Malicious actors can impersonate executives, family members, or authority figures to manipulate victims into transferring funds, sharing credentials, or taking compromising actions
- **Fraud and Financial Crime:** Synthetic voice and video can bypass biometric authentication systems used by banks and financial institutions
- **Disinformation Campaigns:** Fake videos of public figures can spread misinformation, damage reputations, and influence public opinion
- **Corporate Espionage:** Deepfakes can be used to extract sensitive information through impersonation of trusted personnel
- **Legal and Evidentiary Challenges:** Synthetic media can compromise the integrity of digital evidence in legal proceedings

As deepfake technology becomes more accessible and sophisticated, organizations need automated tools to detect and flag suspicious media before it causes harm.

## Features

- **Multi-Modal Analysis:** Evaluates both audio and video signals for comprehensive detection
- **Offline Processing:** Works on provided files without live scraping or external API calls
- **Unsupervised Detection:** Uses Isolation Forest anomaly detection without requiring labeled datasets
- **Explainable Scores:** Provides per-modality scores (audio, video) for analyst interpretation
- **Dual Output Formats:** JSON for programmatic access, Markdown for human review
- **Pretrained Embeddings:** Leverages ResNet18 for video feature extraction without training from scratch
- **Optional API:** FastAPI interface for batch scoring and integration with SOC workflows

## Installation

### Prerequisites

- Python 3.8 or higher
- pip
- ffmpeg (for audio processing): `sudo apt install ffmpeg` (Linux/Mac) or download for Windows

### Setup

```bash
# Clone the repository
git clone https://github.com/KingLinux24/deepfake-detector.git
cd deepfake-detector

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -U pip
pip install numpy pandas scikit-learn joblib
pip install librosa soundfile
pip install opencv-python
pip install torch torchvision
pip install fastapi uvicorn
pip install Jinja2

# If disk space is limited, use CPU-only PyTorch:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Troubleshooting Installation

**No space left on device error:**

```bash
# Clear pip cache
pip cache purge

# Use custom temporary directory
mkdir -p ./.pip_tmp
export TMPDIR=$PWD/.pip_tmp  # Linux/Mac
# or set TMPDIR environment variable on Windows

# Retry installation
pip install torch torchvision
```

## Project Structure

```
deepfake-detector/
├── data/
│   ├── raw/              # Input media files
│   │   ├── audio/        # .wav audio files
│   │   └── video/        # .mp4 video files
│   └── processed/        # Generated reports (JSON)
├── docs/
│   └── examples/         # Generated reports (Markdown)
├── src/
│   ├── audio/            # Audio feature extraction
│   ├── video/            # Video frame sampling and embeddings
│   ├── features/         # Feature vector construction
│   ├── models/           # Anomaly detection models
│   ├── detect/           # Prediction and scoring
│   ├── reporting/        # Report generation
│   ├── api/              # FastAPI application
│   └── utils/            # CLI runner
├── templates/
│   └── report.md.j2      # Markdown report template
├── tests/                # Unit tests
├── .gitignore
├── README.md
└── requirements.txt
```

## Usage

### Quick Start

1. **Place your media files:**
   - Audio: `data/raw/audio/sample_voice.wav`
   - Video: `data/raw/video/sample_video.mp4`

2. **Train the baseline models:**

```bash
python -m src.models.train
```

This generates `audio_iforest.joblib` and `video_iforest.joblib` in `src/models/`.

3. **Run the CLI analysis:**

```bash
python -m src.utils.run
```

This generates:
- `docs/examples/deepfake_report.md` - Human-readable analysis report

4. **Start the API server:**

```bash
python -m uvicorn src.api.app:app --reload --port 8000
```

Access the interactive API documentation at: `http://127.0.0.1:8000/docs`

### API Usage

Send a POST request to analyze media:

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
     -H "Content-Type: application/json" \
     -d '{"audio_path": "data/raw/audio/sample_voice.wav", "video_path": "data/raw/video/sample_video.mp4"}'
```

Response example:

```json
{
  "risk_score": -0.069,
  "components": {
    "audio_score": -0.05,
    "video_score": -0.088
  },
  "label": "likely_authentic"
}
```

## Detection Signals

### Audio Detection Signals

Audio deepfakes often exhibit specific artifacts that can be detected through spectral analysis:

- **Abnormal Pitch Variance:** Synthetic voices may have unnatural pitch patterns or insufficient variation
- **Spectral Artifacts:** Unusual patterns in the frequency domain that indicate synthesis or manipulation
- **Over-Smooth Prosody:** Lack of natural speech rhythm, stress patterns, and intonation

The system extracts these features using:
- **MFCC (Mel-Frequency Cepstral Coefficients):** Captures spectral envelope characteristics
- **Spectral Centroid:** Indicates brightness of the sound
- **Zero-Crossing Rate:** Measures signal frequency changes

### Video Detection Signals

Video deepfakes show visual artifacts across frames:

- **Face Boundary Artifacts:** Blurring or inconsistencies around face edges where synthesis occurs
- **Inconsistent Eye Blinking:** Unnatural blinking patterns or frequency
- **Temporal Jitter:** Frame-to-frame inconsistencies in facial features or lighting

The system detects these through:
- **Frame Sampling:** Extracts frames at regular intervals (every 10 frames by default)
- **CNN Embeddings:** Uses pretrained ResNet18 to extract high-level visual features
- **Temporal Aggregation:** Averages embeddings across frames to detect inconsistencies

## Unsupervised Anomaly Detection Approach

### Why Unsupervised?

This project uses unsupervised learning (Isolation Forest) for several reasons:

- **No Labeled Data Required:** Avoids dataset bias from potentially unrepresentative training sets
- **Adaptable:** Can detect new types of deepfakes not seen during training
- **Small Dataset Friendly:** Works with limited authentic samples for baseline
- **Explainable:** Provides anomaly scores that can be interpreted by analysts

### How It Works

1. **Baseline Training:** The system trains Isolation Forest models on authentic media samples to learn "normal" feature distributions
2. **Anomaly Scoring:** New media is scored based on how far it deviates from the learned normal distribution
3. **Multi-Modal Fusion:** Audio and video scores are combined to produce an overall risk assessment

### Thresholds

- **Risk Score > 0.6:** Flagged as "suspected_deepfake"
- **Risk Score ≤ 0.6:** Classified as "likely_authentic"

These thresholds are based on Isolation Forest's decision function, where negative scores indicate normal instances and positive scores indicate anomalies.

## Interpretation and Analyst Review

### Understanding Scores

- **Negative scores:** Closer to 0 indicates stronger alignment with authentic patterns
- **Positive scores:** Higher values indicate greater deviation from authentic patterns
- **Component scores:** Individual audio/video scores help identify which modality is suspicious

### Analyst Review Requirements

**Critical:** Automated detection is a decision support tool, not a replacement for human judgment. Analysts must:

1. **Verify Source and Chain of Custody:** Confirm the origin and handling of the media
2. **Cross-Reference with Context:** Consider whether the content aligns with known facts
3. **Review Component Scores:** Determine if one modality is driving the anomaly
4. **Preserve Original Files:** Keep unmodified copies for forensic analysis
5. **Request Secondary Verification:** For sensitive requests, require additional authentication

### Recommended Actions for Suspicious Media

- Validate source and chain of custody
- Request secondary verification for sensitive requests
- Preserve original files for forensic analysis
- Escalate to security team for investigation
- Document findings and rationale for classification

## Example Report Output

```markdown
# Deepfake Analysis Report

Overall risk score: -0.069
Label: likely_authentic

## Component Scores
- audio_score: -0.05
- video_score: -0.088

## Interpretation
Scores closer to 1 indicate stronger deviation from known authentic patterns.
Results must be reviewed by an analyst before action.

## Recommended Actions
- Validate source and chain of custody
- Request secondary verification for sensitive requests
- Preserve original files for forensic analysis
```

## Limitations

### Dataset Bias

- **Baseline Dependency:** The system learns from the authentic samples provided during training. If the baseline is not representative of authentic media in your environment, false positives may occur
- **Domain Specificity:** Models trained on one type of content (e.g., news broadcasts) may not generalize well to others (e.g., video calls)

### Compression Artifacts

- **False Positives:** Heavy compression, low-quality recordings, or transmission artifacts can produce signals that resemble deepfake characteristics
- **Format Sensitivity:** Different audio/video codecs and bitrates may affect feature extraction

### False Positives/Negatives

- **False Positives:** Authentic media with unusual characteristics (e.g., poor audio quality, unusual speaking patterns) may be flagged as synthetic
- **False Negatives:** Sophisticated deepfakes that closely mimic authentic patterns may evade detection

### Technical Limitations

- **Frame Sampling:** Analyzing every Nth frame may miss subtle temporal inconsistencies
- **Single-Modal Input:** If only audio or only video is provided, the system cannot leverage multi-modal fusion
- **Model Variance:** Random initialization in Isolation Forest may produce slightly different results across runs

## Ethical Use and Privacy Considerations

### Intended Use

This tool is designed for **defensive detection purposes only**:

- **SOC/Fraud Teams:** Analyzing suspicious media reported by users or detected by monitoring systems
- **Forensic Analysis:** Supporting investigations into potential deepfake incidents
- **Security Awareness:** Educational purposes to understand deepfake characteristics

### Prohibited Uses

- **Surveillance:** Monitoring individuals without consent or legal authority
- **Discrimination:** Using detection results to discriminate against individuals or groups
- **Unauthorized Access:** Analyzing media without proper authorization or legal basis
- **Harassment:** Targeting individuals with detection tools for malicious purposes

### Privacy Considerations

- **Data Retention:** Do not retain analyzed media longer than necessary for the intended purpose
- **Access Control:** Restrict access to the system and analysis results to authorized personnel
- **Consent:** Ensure proper legal basis and consent requirements are met before analyzing media
- **Secure Storage:** Protect stored media and analysis results with appropriate security measures

### Transparency

- **Document Limitations:** Clearly communicate the system's limitations and error rates to users
- **Human-in-the-Loop:** Always require human review before taking action based on detection results
- **Audit Trail:** Maintain logs of analyses for accountability and improvement

## Future Improvements

Planned enhancements:

- **Supervised Learning:** Add supervised models for improved accuracy with labeled datasets
- **Advanced Embeddings:** Use specialized deepfake detection embeddings (e.g., FakeAVCeleb)
- **Temporal Analysis:** Implement more sophisticated temporal inconsistency detection
- **Multi-Framework Support:** Add support for additional detection frameworks and models
- **Real-Time Detection:** Optimize for live stream analysis
- **Confidence Intervals:** Provide statistical confidence measures for predictions
- **Batch Processing:** Add efficient batch processing capabilities for large media libraries
- **Web Interface:** Build a user-friendly web UI for non-technical users

## Contributing

Contributions are welcome! Areas for contribution:

- Additional audio/video feature extraction methods
- Improved anomaly detection algorithms
- Better temporal analysis techniques
- Additional pretrained model integrations
- Bug fixes and documentation improvements

## License

This project is provided as-is for educational and defensive security purposes.

## Acknowledgments

Built as Project 19: Deepfake Detection for AI Security defensive tooling.

---

**Author:** Israel Mbiyavanga David
