# Python Computer Vision ePTZ Auto-Framing Camera Tracker

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://github.com/ALWINTR/Webcam-ePTZ-Auto-Framing)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

Software **Electronic Pan-Tilt-Zoom (ePTZ)** webcam tracker using **YOLOv8** + **OpenCV** (`VirtualPTZCamera`) to smoothly pan, tilt, and digitally zoom a stationary PC webcam onto a moving subject with rule-of-thirds eye/chest framing and Exponential Moving Average (EMA) low-pass stabilization.

## Usage

```bash
pip install opencv-python numpy ultralytics
python track_camera.py
```
