"""
Advanced Driver Monitoring System (ADMS)
Entry point — run this file to start monitoring.

Requirements:
    pip install opencv-python mediapipe numpy scipy pygame fpdf2

Usage:
    python main.py                   # webcam (default camera 0)
    python main.py --camera 1        # alternate camera index
    python main.py --video path.mp4  # video file
    python main.py --no-dashboard    # headless mode (no live window)
"""

import argparse
import cv2
import sys
from core.monitor import ADMSMonitor


def parse_args():
    parser = argparse.ArgumentParser(description="Advanced Driver Monitoring System")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--video", type=str, default=None, help="Path to video file (overrides --camera)")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable live dashboard window")
    parser.add_argument("--report-dir", type=str, default="reports", help="Directory for trip reports")
    parser.add_argument("--fps-limit", type=int, default=30, help="Processing FPS cap (default: 30)")
    return parser.parse_args()


def main():
    args = parse_args()

    source = args.video if args.video else args.camera
    monitor = ADMSMonitor(
        source=source,
        show_dashboard=not args.no_dashboard,
        report_dir=args.report_dir,
        fps_limit=args.fps_limit,
    )

    print("\n=== ADMS Started ===")
    print("Press  Q  to quit and generate trip report.")
    print("Press  S  to take a snapshot.")
    print("Press  R  to reset trip statistics.\n")

    try:
        monitor.run()
    except KeyboardInterrupt:
        print("\nInterrupted — saving trip report...")
        monitor.shutdown()
    except Exception as e:
        print(f"Fatal error: {e}")
        monitor.shutdown()
        sys.exit(1)

    print("Trip report saved. Goodbye.")


if __name__ == "__main__":
    main()
