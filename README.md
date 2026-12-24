# PPE Detection and Area Monitoring System

A computer vision system that detects missing personal protective equipment (helmet, safety vest) and monitors restricted zones, built with YOLOv8, OpenCV and Flask.

## Requirements

- Python 3.11
- A webcam or a test video
- The model file `best(1).pt` in the project folder

## Installation

```bash
git clone https://github.com/<your-username>/PPE-detection-and-area-monitoring-system.git
cd PPE-detection-and-area-monitoring-system

python -m venv venvv
venvv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, replace the third command with `source venvv/bin/activate`.

## Running the project

```bash
python app.py
```

To use another camera or play a video file:

```bash
python app.py 1
python app.py path/to/video.mp4
```

Then open **http://localhost:5000** in your browser.

## Usage

1. Click **Tracer la zone** (draw the zone), then click on the video to place the corners of the restricted area (at least 3).
2. Click **Valider la zone** (confirm the zone).
3. Anyone without a helmet, without a vest, or entering the zone triggers an alert (red banner, sound, photo saved in `alertes/`).

## Troubleshooting

- **The camera does not open**: close other applications that may be using it (Teams, Zoom, a browser tab), or try
