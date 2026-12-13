# HybridVision

HybridVision is a desktop camera security prototype that combines face matching, liveness checks and multi-frame analysis. It runs locally with Python and OpenCV and supports one enrolled profile. Use a standard webcam or a recorded video to compare results.

## Quick start on Windows

1. Install [64-bit Python 3.14](https://www.python.org/downloads/windows/) with Tkinter and enable **Add Python to PATH**.
2. Download the repository ZIP and extract it completely.
3. Double-click **Run.bat** in the folder containing this README. The first launch needs internet access to install dependencies and download three models. Keep the window open until Enrollment appears.
4. Use **Run.bat** again for offline launches. Keep the extracted folder in place.

To install without starting the app, open **Setup.bat**. Both launchers use a local virtual environment. The installer checks model SHA-256 hashes and downloads missing or mismatched files. Existing profiles are preserved.

## Manual setup (optional)

Use 64-bit Python 3.14 with Tkinter on Windows. From the repository root, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a models directory at the repository root. Download the files to these paths:

| File | Source and license |
|---|---|
| models/face_detection_yunet_2023mar.onnx | [YuNet](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) · [MIT](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) |
| models/face_recognition_sface_2021dec.onnx | [SFace](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx) · [Apache 2.0](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE) |
| hybridvision/MiniFASNetV2.onnx | [ONNX weights](https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx) · [Conversion](https://github.com/yakhyo/face-anti-spoofing/blob/main/LICENSE) · [Original project](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/blob/master/LICENSE) |

```powershell
.\.venv\Scripts\python.exe hybridvision\main.py
```

## Run a trial

1. In Enrollment, capture five poses twice. The app averages the feature vectors for each pose and normalizes the results.
2. In Trial, choose Camera or Video. Label the input Live, Print or Screen replay, then start the trial.
3. Save the JSON summary. In Reports, select multiple summaries to compare them.

## How it works

YuNet locates faces and SFace extracts facial features. The app combines sharpness checks, cosine similarity, a five-frame median, MiniFASNetV2 scores and rectangular border detection. A live camera can prompt a head movement. Video trials record only whether a prompt would be requested.

The thresholds are experimental. Performance in real-world environments has not been validated. The prototype does not control physical access.

## Data and credits

The local SQLite profile contains a name and face vectors. Keep it private. The repository includes source code and setup files only. Model weights are downloaded separately under their respective licenses.

Built with OpenCV, NumPy, CustomTkinter and Pillow, with AI-assisted development.
