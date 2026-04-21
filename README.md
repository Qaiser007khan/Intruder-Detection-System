<h1 align="center">Intruder Detection System</h1>

<p align="center">
	Real-time boundary intrusion detection with motion analysis, person-aware alarming, GUI controls, and distance-aware monitoring.
</p>

<p align="center">
	<img src="Alerts/alert.jpg" alt="Intrusion alert snapshot" width="760" />
</p>

## Overview

This project provides multiple Python implementations for live intruder monitoring using OpenCV and alarm logic:

- Boundary drawing and crossing detection
- Real-time motion detection
- Audio alarm trigger and reset control
- Optional person-only alerting via YOLOv8
- Optional person distance estimation and position labeling
- Desktop GUI and browser demo interface

## Alert Showcase

The triggered alert frame is stored in:

- `Alerts/alert.jpg`

It is used in this README and the project web page as the alert showcase image.

## Project Structure

- `intruder-gui.py`: Tkinter GUI for live camera boundary alarm workflow
- `intruder.py`: OpenCV desktop window version with blinking danger overlay and sound alarm
- `intruder+person.py`: Enhanced boundary alarm with YOLOv8 person detection filtering
- `with_ranging.py`: Person detection plus distance and left/center/right positioning
- `intruder.html`: Front-end showcase page and browser simulation UI
- `Alerts/alert.jpg`: Alert evidence image
- `requirements.txt`: Python dependencies

## Key Features From Code

### 1) Motion and Boundary Intrusion

- Frame differencing on blurred grayscale frames
- Contour-based motion point extraction
- Point-to-line distance check for boundary crossing
- Configurable sensitivity and thresholds

### 2) Alarm Engine

- Programmatically generated alternating alarm tone using `pygame`
- Continuous loop alarm until explicit reset
- Visual alarm states with flashing overlays/status updates

### 3) GUI Monitoring (`intruder-gui.py`)

- Start/Stop camera controls
- Click-and-drag boundary drawing
- Reset and clear boundary controls
- Live status bar updates and alarm feedback

### 4) Person-Aware Detection (`intruder+person.py`)

- YOLOv8 person class filtering
- Tracking points per person (center/head/sides)
- Duplicate suppression via overlap threshold
- Alarm prioritization when person points cross boundaries

### 5) Distance-Aware Alerts (`with_ranging.py`)

- Monocular distance approximation from bounding-box height
- Position estimation (Left / Center / Right)
- Distance overlay display and threshold logic

## Installation

```bash
pip install -r requirements.txt
```

If YOLO features are needed, ensure model download access is available for `ultralytics`.

## Run

Desktop GUI:

```bash
python intruder-gui.py
```

OpenCV desktop version:

```bash
python intruder.py
```

Person detection variant:

```bash
python intruder+person.py
```

Distance-aware variant:

```bash
python with_ranging.py
```

Open the web page locally:

```bash
start intruder.html
```

## Controls Summary

- Draw boundary: mouse drag
- Reset alarm: `s` (desktop variants) / Reset button (GUI/Web)
- Clear boundary: `c` (desktop variants) / Clear button (GUI/Web)
- Quit: `q` (desktop variants)
- Sensitivity: `+` / `-` or slider

## Notes

- Camera source may need to be changed based on your device (webcam or RTSP URL).
- For best reliability, tune sensitivity and boundary distance thresholds to site conditions.
- `with_ranging.py` uses calibrated constants that may require adjustment for your camera setup.
