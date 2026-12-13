"""Install or verify HybridVision dependencies inside the project environment."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request
from importlib.metadata import version, PackageNotFoundError

ROOT = Path(__file__).resolve().parent
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
FILES = {
    "models/face_detection_yunet_2023mar.onnx": (
        ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4"),
    "models/face_recognition_sface_2021dec.onnx": (
        ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0BA9FBFA01B5270C96627C4EF784DA859931E02F04419C829E83484087C34E79"),
    "hybridvision/MiniFASNetV2.onnx": (
        "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx",
        "B32929ADC2D9C34B9486F8C4C7BC97C1B69BC0EA9BEFEFC380E4FAAE4E463907"),
}


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().upper() == expected


def fetch(path, url, expected):
    print("Downloading", path.name, flush=True)
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temp = Path(output.name)
    try:
        with urllib.request.urlopen(url, timeout=45) as response, temp.open("wb") as out:
            while chunk := response.read(262144):
                out.write(chunk)
                if out.tell() > 60_000_000:
                    raise ValueError("Unexpected download size")
        if not valid(temp, expected):
            raise ValueError(f"SHA-256 mismatch for {path.name}. Download rejected.")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def packages_ready():
    try:
        for line in Path("requirements.txt").read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            package, pin = line.strip().split("==")
            if version(package) != pin:
                return False
        import cv2, numpy, customtkinter, PIL
        return True
    except (PackageNotFoundError, ImportError, OSError):
        return False


def main(check):
    os.chdir(ROOT)
    if sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 14) or sys.maxsize < 2**32:
        raise RuntimeError("Use a 64-bit Python 3.14 virtual environment.")
    import tkinter
    if not packages_ready():
        if check:
            return 1
        subprocess.run([sys.executable, "-I", "-m", "pip", "install", "-r", "requirements.txt"], check=True)
        if not packages_ready():
            raise RuntimeError("Package verification failed.")
    for name, (url, digest) in FILES.items():
        if not valid(Path(name), digest):
            if check:
                return 1
            fetch(Path(name), url, digest)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main("--check" in sys.argv))
    except Exception as exc:
        sys.exit(f"Setup error: {exc}")
