"""
ui/alert.py
AlertManager — plays audio alerts with cooldown so they don't spam.
Uses pygame mixer if available, falls back to system beep.
"""

import time
import threading
import os


class AlertManager:
    """
    Evaluates DetectionResult and fires audio/visual alerts.
    Each alert type has an independent cooldown timer.
    """

    # Cooldown in seconds for each alert type
    _COOLDOWNS = {
        "drowsy":       8.0,
        "perclos":     12.0,
        "yawn":         6.0,
        "nod":          5.0,
        "gaze":         4.0,
        "phone":        6.0,
        "eating":       8.0,
    }

    def __init__(self):
        self._last_alert: dict[str, float] = {}
        self._pygame_ok = self._init_pygame()
        self._lock = threading.Lock()

    def _init_pygame(self) -> bool:
        try:
            import pygame
            pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            return True
        except Exception:
            return False

    def evaluate(self, result):
        """Check result and fire appropriate alerts."""
        if result.fatigue_score > 65:
            self._fire("drowsy", frequency=880, duration_ms=600, repeats=3)
        elif result.perclos_alert:
            self._fire("perclos", frequency=660, duration_ms=400, repeats=2)
        elif result.yawning:
            self._fire("yawn", frequency=520, duration_ms=300, repeats=1)
        elif result.head_nodding:
            self._fire("nod", frequency=480, duration_ms=300, repeats=2)
        elif result.gaze_off_road:
            self._fire("gaze", frequency=440, duration_ms=200, repeats=1)
        elif result.phone_detected:
            self._fire("phone", frequency=600, duration_ms=400, repeats=2)
        elif result.eating_detected:
            self._fire("eating", frequency=400, duration_ms=300, repeats=1)

    def _fire(self, alert_type: str, frequency: int, duration_ms: int, repeats: int):
        now      = time.time()
        cooldown = self._COOLDOWNS.get(alert_type, 5.0)
        with self._lock:
            last = self._last_alert.get(alert_type, 0.0)
            if now - last < cooldown:
                return
            self._last_alert[alert_type] = now

        # Fire in background thread so it doesn't block frame processing
        t = threading.Thread(target=self._play,
                             args=(frequency, duration_ms, repeats), daemon=True)
        t.start()

    def _play(self, frequency: int, duration_ms: int, repeats: int):
        if self._pygame_ok:
            self._play_pygame(frequency, duration_ms, repeats)
        else:
            self._play_beep(repeats)

    def _play_pygame(self, frequency: int, duration_ms: int, repeats: int):
        try:
            import pygame
            import numpy as np
            sample_rate = 22050
            n_samples   = int(sample_rate * duration_ms / 1000)
            t           = np.linspace(0, duration_ms / 1000, n_samples, False)
            wave        = (np.sin(2 * np.pi * frequency * t) * 28000).astype(np.int16)
            # Apply fade-out
            fade        = np.linspace(1, 0, n_samples)
            wave        = (wave * fade).astype(np.int16)
            sound       = pygame.sndarray.make_sound(wave)
            for _ in range(repeats):
                sound.play()
                pygame.time.wait(duration_ms + 60)
        except Exception as e:
            print(f"[Alert] pygame error: {e}")

    def _play_beep(self, repeats: int):
        for _ in range(repeats):
            print("\a", end="", flush=True)  # terminal bell
            time.sleep(0.3)

    def stop(self):
        if self._pygame_ok:
            try:
                import pygame
                pygame.mixer.quit()
            except Exception:
                pass
