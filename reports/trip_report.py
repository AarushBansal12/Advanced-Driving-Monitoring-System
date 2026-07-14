"""
reports/trip_report.py
TripReport — records per-frame statistics and exports a PDF trip summary.
Uses fpdf2 (pip install fpdf2).
"""

import os
import json
from datetime import datetime, timedelta
from typing import Optional
from collections import defaultdict

from core.algorithms import DetectionResult


class TripReport:
    """
    Accumulates frame-level DetectionResult snapshots and
    exports a PDF summary at end of trip.
    """

    def __init__(self, sample_interval_sec: float = 1.0):
        self._interval    = sample_interval_sec
        self._last_sample = 0.0
        self._samples: list[dict] = []
        self._event_log:  list[dict] = []
        self._prev_alerts: set[str] = set()

    def record(self, r: DetectionResult, elapsed_sec: float):
        # Sample metrics at fixed interval
        if elapsed_sec - self._last_sample >= self._interval:
            self._samples.append(dict(
                t=elapsed_sec,
                ear=r.avg_ear,
                mar=r.mar,
                perclos=r.perclos,
                pitch=r.pitch,
                yaw=r.yaw,
                fatigue=r.fatigue_score,
                blinks=r.blink_count,
            ))
            self._last_sample = elapsed_sec

        # Log state-change events
        active = set()
        if r.fatigue_score > 65:     active.add("DROWSY")
        if r.perclos_alert:          active.add("HIGH_PERCLOS")
        if r.yawning:                active.add("YAWN")
        if r.head_nodding:           active.add("HEAD_NOD")
        if r.gaze_off_road:          active.add("GAZE_OFF")
        if r.phone_detected:         active.add("PHONE")
        if r.eating_detected:        active.add("EATING")

        new_events = active - self._prev_alerts
        for ev in new_events:
            self._event_log.append(dict(t=elapsed_sec, event=ev))
        self._prev_alerts = active

    def reset(self):
        self._samples.clear()
        self._event_log.clear()
        self._prev_alerts.clear()
        self._last_sample = 0.0

    # ── Statistics ────────────────────────────────────────────────────────

    def _stats(self) -> dict:
        if not self._samples:
            return {}
        vals = lambda key: [s[key] for s in self._samples]
        avg  = lambda key: sum(vals(key)) / len(self._samples)
        maxi = lambda key: max(vals(key))

        event_counts = defaultdict(int)
        for e in self._event_log:
            event_counts[e["event"]] += 1

        return dict(
            total_samples   = len(self._samples),
            duration_sec    = self._samples[-1]["t"] if self._samples else 0,
            avg_ear         = avg("ear"),
            avg_mar         = avg("mar"),
            avg_perclos     = avg("perclos"),
            avg_fatigue     = avg("fatigue"),
            max_fatigue     = maxi("fatigue"),
            total_blinks    = self._samples[-1]["blinks"] if self._samples else 0,
            event_counts    = dict(event_counts),
        )

    # ── PDF export ────────────────────────────────────────────────────────

    def save(self, path: str, trip_start: Optional[datetime] = None):
        try:
            from fpdf import FPDF
        except ImportError:
            self._save_json(path.replace(".pdf", ".json"))
            return

        stats = self._stats()
        pdf   = _TripPDF(stats, self._samples, self._event_log, trip_start)
        pdf.build(path)
        print(f"[Report] PDF saved → {path}")

    def _save_json(self, path: str):
        """Fallback if fpdf2 is not installed."""
        data = dict(stats=self._stats(), events=self._event_log[:200])
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[Report] JSON saved → {path}")


class _TripPDF:
    """PDF builder using fpdf2."""

    def __init__(self, stats, samples, events, trip_start):
        self._stats   = stats
        self._samples = samples
        self._events  = events
        self._start   = trip_start or datetime.now()

    def build(self, path: str):
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # ── Header ──────────────────────────────────────────────────────
        pdf.set_font("Helvetica", "B", 20)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 12, "Advanced Driver Monitoring - Trip Report", ln=True, align="C")

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(100, 100, 100)
        dur = timedelta(seconds=int(self._stats.get("duration_sec", 0)))
        pdf.cell(0, 6,
            f"Trip started: {self._start.strftime('%Y-%m-%d %H:%M:%S')}   |   "
            f"Duration: {str(dur)}   |   "
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            ln=True, align="C")
        pdf.ln(6)

        # ── Fatigue Summary box ──────────────────────────────────────────
        avg_f = self._stats.get("avg_fatigue", 0)
        max_f = self._stats.get("max_fatigue", 0)
        level = "LOW" if avg_f < 30 else "MODERATE" if avg_f < 65 else "HIGH"
        r, g, b = (80, 180, 80) if level == "LOW" else \
                  (240, 160, 0) if level == "MODERATE" else (220, 60, 60)

        pdf.set_fill_color(r, g, b)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 12, f"Overall Fatigue Level: {level}  (avg {avg_f:.1f} / max {max_f:.1f})",
                 ln=True, fill=True, align="C")
        pdf.ln(4)

        # ── Key Metrics table ────────────────────────────────────────────
        pdf.set_text_color(30, 30, 30)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Key Metrics", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_fill_color(240, 240, 245)

        rows = [
            ("Average EAR",        f"{self._stats.get('avg_ear', 0):.3f}",
             "< 0.21 = eyes closed"),
            ("Average MAR",        f"{self._stats.get('avg_mar', 0):.3f}",
             "> 0.60 = yawning"),
            ("Average PERCLOS",    f"{self._stats.get('avg_perclos', 0)*100:.1f} %",
             "> 20 % = fatigued"),
            ("Total blinks",       str(self._stats.get("total_blinks", 0)), ""),
            ("Average fatigue score", f"{avg_f:.1f} / 100", ""),
            ("Peak fatigue score",    f"{max_f:.1f} / 100", ""),
        ]
        fill = False
        for label, value, note in rows:
            pdf.set_fill_color(240, 240, 245) if fill else pdf.set_fill_color(255, 255, 255)
            pdf.cell(70, 7, label, border=1, fill=fill)
            pdf.cell(30, 7, value, border=1, fill=fill)
            pdf.cell(0,  7, note,  border=1, fill=fill, ln=True)
            fill = not fill
        pdf.ln(4)

        # ── Event log ───────────────────────────────────────────────────
        ec = self._stats.get("event_counts", {})
        if ec:
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, "Alert Event Summary", ln=True)
            pdf.set_font("Helvetica", "", 10)
            for ev, count in sorted(ec.items(), key=lambda x: -x[1]):
                pdf.cell(0, 6, f"  {ev.replace('_', ' ').title()}: {count} occurrences", ln=True)
            pdf.ln(4)

        # ── Timeline (text-based for portability) ───────────────────────
        if self._events:
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, "Alert Timeline (first 40 events)", ln=True)
            pdf.set_font("Helvetica", "", 9)
            for e in self._events[:40]:
                t   = timedelta(seconds=int(e["t"]))
                pdf.cell(0, 5, f"  [{str(t)}]  {e['event'].replace('_', ' ').title()}", ln=True)

        pdf.output(path)
