# 🚦 Real-Time Traffic Density Management System (LiveVision AI)

A web dashboard that watches traffic video, detects and tracks vehicles with
YOLO + ByteTrack, and reports congestion, counts, speeds and violations live.

- **Real detection** on the GPU when available, otherwise on the CPU
- **Counts** each vehicle once, by type and direction
- **Speed** from a calibrated ground-plane model of the road
- **Congestion** as Low / Medium / High using a 15-frame vote
- **Violations** (speeding, wrong way, red light) saved with a picture and
  exportable as CSV
- **Signals**: a simulated two-road controller that extends green in traffic
- Works on desktop and phones

If YOLO cannot start, the app shows **simulated** vehicles and says so in a
banner. Simulated numbers are not real measurements.

## Project layout

```
traffic_density_system/
├── main.py                  # entry point (starts pipeline + web server)
├── config.json              # all tunable settings
├── requirements.txt
├── app/
│   ├── config.py            # config loading / dotted access
│   ├── types.py             # Detection / TrackedObject dataclasses
│   ├── camera.py            # resilient video source with auto-reconnect
│   ├── detector.py          # YOLOv8+ByteTrack engine, demo fallback engine
│   ├── tracker.py           # dependency-free IoU tracker (demo engine)
│   ├── perspective.py       # adaptive PPM perspective correction
│   ├── analytics.py         # line counting + speed estimation
│   ├── density.py           # 15-frame window voting density estimator
│   ├── violations.py        # rule-based violation engine
│   ├── signals.py           # adaptive two-approach signal controller
│   ├── overlay.py           # frame annotation (boxes, lines, badges)
│   ├── pipeline.py          # orchestrator thread (camera -> store)
│   ├── store.py             # thread-safe shared state
│   └── api.py               # FastAPI app & endpoints
├── static/                  # dashboard (HTML / CSS / JS)
└── tests/                   # pytest suite (modules + API + integration)
```

## Quick start

```bash
cd traffic_density_system
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py                       # http://localhost:8000, press Start to run
python main.py --source road.mp4     # another video
python main.py --source 0            # webcam
python main.py --host 0.0.0.0        # also open it from a phone on your Wi-Fi
```

`--host 0.0.0.0` lets anyone on the network control the dashboard, so use it
only on a network you trust. The first start downloads the model (about 50 MB).

## API endpoints

| Method | Path                     | Purpose                                        |
|--------|--------------------------|------------------------------------------------|
| GET    | `/`                      | Dashboard                                       |
| GET    | `/settings`              | Settings page (all configuration in the UI)    |
| GET    | `/health`                | Liveness probe                                   |
| GET    | `/api/status`            | Counts, density, speed, signal, system state     |
| GET    | `/api/stats`             | Status + class breakdown + density history       |
| GET    | `/api/settings`          | Current full configuration                       |
| GET    | `/api/video_feed`        | MJPEG annotated live stream                      |
| GET    | `/api/snapshot`          | Single annotated JPEG                            |
| GET    | `/api/violations`        | Violation log (`?limit=` supported)              |
| GET    | `/api/violations.csv`    | Violation log as CSV                             |
| GET    | `/api/violations/{id}/image` | Picture of the vehicle                       |
| GET    | `/api/videos`            | Videos in `uploads/`                             |
| POST   | `/api/reset`             | Reset counts                                     |
| POST   | `/api/violations/clear`  | Clear the violation log                          |
| GET    | `/api/signal`            | Current signal state                             |
| POST   | `/api/signal`            | `{"mode":"auto"}` or `{"mode":"manual","A":"GREEN","B":"RED"}` |
| POST   | `/api/settings`          | Speed limit, density, signal timing, rules, confidence, classes, FPS |
| POST   | `/api/calibration`       | PPM + counting-line calibration (live)           |
| POST   | `/api/source`            | Hot-swap video source (path / webcam / RTSP)     |
| POST   | `/api/model`             | Hot-swap YOLO detection model                    |
| POST   | `/api/upload`            | Upload a video file (multipart) and use it       |

All POST endpoints validate input and return `400` with an explanatory error
for unknown keys, bad values or out-of-range numbers.

## Settings page

Open **http://localhost:8000/settings** to configure everything from the
browser — no restarts needed:

- **Video source**: file path, webcam index, RTSP URL, or upload a video file
- **Detection**: YOLO model, confidence threshold, which vehicle classes to track
- **Analytics**: speed limit, counting line, full PPM calibration
- **Density**: voting window and LOW/HIGH thresholds
- **Signals**: green/yellow timings per approach
- **Violations**: toggle each rule on/off
- **System**: target processing FPS

Every change is validated server-side, applied to the running pipeline
immediately, and persisted to `config.json` so it survives restarts.

## Calibration

Speeds are only as good as the calibration, which is saved per video. In
*Settings > Counting and speed*, line these up with the picture:

1. **Horizon**: the row where the road edges would meet.
2. **Lane measuring row** and **lane width in picture**: make the bar exactly
   as wide as one lane at that row.
3. **Real lane width**: usually 3.5 m, or 3.75 m on motorways.
4. **Lens zoom**: 1x for normal cameras. Telephoto shots need more; adjust it
   until something of known length or speed reads correctly.

The model assumes a flat road and a fixed camera. Speeds are estimates and are
not suitable for enforcement.

## Testing

```bash
pip install pytest httpx
pytest -v
```

The suite covers every module (PPM math, 15-frame voting, line counting,
speed estimation, IoU tracking, all three violation rules, signal timing /
adaptive extension / manual override) plus every API endpoint and a
200-frame synthetic integration run of the full pipeline.

## Robustness notes

- A bad frame is skipped; it never stops the pipeline.
- Videos and models are swapped between frames, never during one.
- Files play on their own clock, so speed does not depend on processing speed.
- Live cameras reconnect automatically and always show the newest frame.
- If the GPU runs out of memory, detection continues on the CPU.
- Only official YOLO weights can be loaded, because model files can run code.

## Test footage

`uploads/highway.mp4` is the `vehicles.mp4` example from Roboflow Supervision.
