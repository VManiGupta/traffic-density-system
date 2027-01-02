"""Entry point: Real-Time Traffic Density Management System (LiveVision AI).

Usage:
    python main.py                          # uses config.json
    python main.py --source road.mp4        # override video source
    python main.py --source 0 --port 8080   # webcam on another port
"""
import argparse
import logging

import uvicorn

from app.api import create_app
from app.config import Config
from app.pipeline import TrafficPipeline
from app.store import SystemStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-Time Traffic Density Management System")
    parser.add_argument("--config", default="config.json",
                        help="path to JSON config (defaults to config.json)")
    parser.add_argument("--source", default=None,
                        help="video source override: file, RTSP URL or webcam index")
    parser.add_argument("--host", default="127.0.0.1",
                        help="use 0.0.0.0 to open the dashboard from your phone "
                             "(anyone on the network can then control it)")
    parser.add_argument("--port", type=int, default=8000, help="port")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    config = Config.load(args.config)
    if args.source:
        config.set("source", args.source)

    store = SystemStore()
    pipeline = TrafficPipeline(store, config, config_path=args.config,
                               paused=True)   # waits for the Start button
    pipeline.start()

    app = create_app(store, pipeline)
    print(f"\n  Traffic Density Dashboard  ->  http://localhost:{args.port}\n")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning",
                    timeout_graceful_shutdown=2)
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()