
"""Non-blocking offline speech recognition using Vosk."""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import List, Optional

import sounddevice as sd
from vosk import KaldiRecognizer, Model

from canvas_app.common.packet import WordEvent
from canvas_app.common.vocabulary import VOSK_GRAMMAR


class SpeechListener:
    """Capture microphone audio and recognize words in a background thread."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        sample_rate: int = 16000,
        device: Optional[int] = None,
        queue_size: int = 100,
    ) -> None:
        if model_path is None:
            project_root = Path(__file__).resolve().parents[2]
            model_path = str(
                project_root / "models" / "vosk-model-small-en-us-0.15"
            )

        if not Path(model_path).is_dir():
            raise FileNotFoundError(
                f"Vosk model directory not found: {model_path}"
            )

        self.sample_rate = sample_rate
        self.device = device

        self._model = Model(model_path)
        self._recognizer = KaldiRecognizer(
            self._model,
            sample_rate,
            json.dumps(VOSK_GRAMMAR),
        )
        self._recognizer.SetWords(True)

        self._audio_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._events: List[WordEvent] = []
        self._events_lock = threading.Lock()

        self._worker: Optional[threading.Thread] = None
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        self._closed = False

        self._audio_origin: Optional[float] = None
        self._clock_offset: Optional[float] = None

        self.overflow_count = 0
        self.last_error: Optional[str] = None

    def _audio_callback(
        self,
        indata,
        frames,
        time_info,
        status,
    ) -> None:
        """Queue audio with its estimated start time in perf_counter units."""
        if status:
            self.last_error = str(status)

        callback_time = time.perf_counter()

        try:
            adc_time = float(time_info.inputBufferAdcTime)
            current_time = float(time_info.currentTime)

            # Map PortAudio's stream clock to Python's monotonic clock.
            if adc_time > 0 and current_time > 0:
                clock_offset = callback_time - current_time
                block_start = adc_time + clock_offset
            else:
                # Fallback: callback occurs after the audio block was captured.
                block_start = callback_time - (frames / self.sample_rate)

            self._audio_queue.put_nowait(
                (indata.copy().tobytes(), block_start)
            )

        except queue.Full:
            self.overflow_count += 1
        except Exception as exc:
            self.last_error = repr(exc)

    def _publish_result(
        self,
        result_json: str,
        fallback_timestamp: float,
    ) -> None:
        """Convert a Vosk result into timestamped WordEvent objects."""
        try:
            result = json.loads(result_json)
        except json.JSONDecodeError:
            return

        words = result.get("result", [])
        new_events = []

        for item in words:
            word = item.get("word", "").strip().lower()
            if not word:
                continue

            if self._audio_origin is not None:
                start = self._audio_origin + float(item.get("start", 0.0))
                end = self._audio_origin + float(item.get("end", 0.0))
            else:
                start = fallback_timestamp
                end = fallback_timestamp

            new_events.append(
                WordEvent(word=word, start=start, end=end)
            )

        if not words:
            text = result.get("text", "").strip().lower()
            for word in text.split():
                new_events.append(
                    WordEvent(
                        word=word,
                        start=fallback_timestamp,
                        end=fallback_timestamp,
                    )
                )

        if new_events:
            with self._events_lock:
                self._events.extend(new_events)

    def _recognition_worker(self) -> None:
        """Consume queued audio and run Vosk outside the camera thread."""
        try:
            while True:
                item = self._audio_queue.get()

                if item is None:
                    break

                audio_bytes, block_start = item

                if self._audio_origin is None:
                    self._audio_origin = block_start

                if self._recognizer.AcceptWaveform(audio_bytes):
                    self._publish_result(
                        self._recognizer.Result(),
                        time.perf_counter(),
                    )

            self._publish_result(
                self._recognizer.FinalResult(),
                time.perf_counter(),
            )

        except Exception as exc:
            self.last_error = repr(exc)

    def start(self) -> None:
        """Start microphone capture and background recognition."""
        if self._running:
            return

        if self._closed:
            raise RuntimeError(
                "This SpeechListener has been closed. Create a new one."
            )

        self._worker = threading.Thread(
            target=self._recognition_worker,
            name="SpeechRecognitionWorker",
            daemon=True,
        )
        self._worker.start()

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                device=self.device,
                callback=self._audio_callback,
            )
            self._stream.start()
            self._running = True

        except Exception:
            self._audio_queue.put(None)
            self._worker.join(timeout=3.0)
            raise

    def drain_events(self) -> List[WordEvent]:
        """Return newly recognized words and clear the pending event list."""
        with self._events_lock:
            events = self._events
            self._events = []

        return events

    def close(self) -> None:
        """Stop microphone capture and flush pending recognition."""
        if self._closed:
            return

        self._closed = True

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        if self._worker is not None:
            self._audio_queue.put(None)
            self._worker.join(timeout=5.0)

            if self._worker.is_alive():
                self.last_error = (
                    "Speech recognition worker did not stop in time."
                )

        self._running = False

    def __enter__(self) -> "SpeechListener":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
