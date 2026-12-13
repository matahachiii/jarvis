"""
Microphone: record from the default input device between start() and stop().

The audio arrives in small blocks in a separate audio thread (a callback from the sound driver);
stop() glues them together into one numpy vector (16 kHz, mono, float32 in [-1, 1]).
Needs the Microphone permission for the app that runs Jarvis
(System Settings > Privacy & Security > Microphone > Terminal).

loudness_db(audio) measures how loud a recording is, for the push-to-talk gate
"nothing heard -> don't ask the brain". It uses the LOUDEST 50 ms WINDOW (RMS), not the peak:
measured on the 18 test set clips (step 4.1), the click of the Enter key reaches peaks of
-24 dB, almost as high as speech (-6 to -17 dB), while its loudest 50 ms stays at -34 dB or
lower (speech: -18 to -27 dB). A short click hardly moves a 50 ms average; a spoken syllable does.

LiveMicrophone (Phase 4 step 3, always-on): ONE input stream that stays open for the whole session.
Closing a stream can deadlock inside PortAudio/CoreAudio (caught with `sample` on 2026-12-07: the main
thread in Pa_StopStream -> AudioOutputUnitStop waits for a CoreAudio lock that CoreAudio's own audio
thread holds while it waits in PortAudio's startStopCallback; Control+C cannot help). So the always-on
mic is opened once and closed once, at the end, by close_stream_safely(): in a helper thread with a
time limit; if it hangs, the caller can still quit (os._exit) instead of freezing.

Level checkpoint (Enter = start/stop, prints duration and loudness):  python -m jarvis.voice.microphone
"""

import queue
import threading
from collections import deque

import numpy as np
import sounddevice as sd

SILENCE_DB = -120.0   # what loudness_db() returns for empty or all-zero audio (instead of -infinity)


def loudness_db(audio, sample_rate: int = 16_000, window_s: float = 0.05) -> float:
    """
    Loudness of the loudest window (default 50 ms) in dBFS: 0 dB = the maximum, -20 dB = 10x quieter.
    Audio shorter than one window is measured as a whole. Empty or silent audio gives SILENCE_DB.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    size = max(1, int(sample_rate * window_s))
    if len(audio) == 0:
        return SILENCE_DB
    if len(audio) < size:
        windows = audio.reshape(1, -1)
    else:
        count = len(audio) // size                 # the last incomplete window is left out
        windows = audio[:count * size].reshape(count, size)
    rms = float(np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1)).max())
    if rms <= 0:
        return SILENCE_DB
    return max(SILENCE_DB, 20 * np.log10(rms))


def peak_db(audio) -> float:
    """Loudest single sample in dBFS (for information only: an Enter click can look like speech here)."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    return SILENCE_DB if peak <= 0 else max(SILENCE_DB, 20 * np.log10(peak))


class Microphone:
    """Push-to-talk recorder: start() opens the microphone, stop() closes it and returns the audio."""

    def __init__(self, sample_rate: int = 16_000):
        self.sample_rate = sample_rate
        self._chunks: list[np.ndarray] = []
        self._stream = None

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def _callback(self, indata, frames, time_info, status) -> None:
        self._chunks.append(indata.copy())   # called by the audio thread every few milliseconds

    def start(self) -> None:
        """Open the microphone and start collecting audio. Calling it twice does nothing."""
        if self.recording:
            return
        self._chunks = []
        self._stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32",
                                      callback=self._callback)
        self._stream.start()

    def stop(self) -> np.ndarray:
        """Close the microphone and return everything recorded since start() (empty if not recording)."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(self._chunks)[:, 0]   # list of (n, 1) blocks -> one flat vector
        self._chunks = []
        return audio


def close_stream_safely(stream, timeout_s: float = 5.0) -> bool:
    """Stop and close an audio stream in a helper thread. False if that did not finish in time (the deadlock)."""
    done = threading.Event()

    def worker() -> None:
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass
        finally:
            done.set()

    threading.Thread(target=worker, daemon=True).start()
    return done.wait(timeout_s)


def _sounddevice_input(**kwargs):
    return sd.InputStream(**kwargs)


class LiveMicrophone:
    """
    Always-on microphone: start() once, read() block after block (80 ms), close() once.
    The sound driver's thread only puts blocks in a queue; read() takes them out, counts the stream time
    (time_s = seconds of audio read so far) and keeps the last history_s seconds for history().
    discard(extra_s) forgets everything queued (heard while Jarvis was speaking) plus the next extra_s
    seconds (his echo in the room), without closing the stream.
    """

    def __init__(self, sample_rate: int = 16_000, block: int = 1280, history_s: float = 8.0,
                 stream_factory=None):
        self.sample_rate, self.block = sample_rate, block
        self._factory = stream_factory or _sounddevice_input
        self._queue: queue.Queue = queue.Queue()
        self._history = deque(maxlen=max(1, int(history_s * sample_rate / block) + 1))
        self._skip = 0                      # samples still to drop after discard(extra_s)
        self._stream = None
        self.samples_read = 0

    @property
    def time_s(self) -> float:
        return self.samples_read / self.sample_rate

    def start(self) -> None:
        if self._stream is not None:
            return
        self._stream = self._factory(samplerate=self.sample_rate, channels=1, dtype="float32",
                                     blocksize=self.block, callback=self._callback)
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        self._queue.put(indata[:, 0].copy())    # audio thread: only hand the block over

    def read(self, timeout_s: float = 0.5):
        """The next block (1-D float32), or None if nothing arrived within timeout_s."""
        while True:
            try:
                block = self._queue.get(timeout=timeout_s)
            except queue.Empty:
                return None
            block = np.asarray(block, dtype=np.float32).reshape(-1)
            if self._skip:
                dropped = min(self._skip, len(block))
                self._skip -= dropped
                block = block[dropped:]
                if not len(block):
                    continue
            self.samples_read += len(block)
            self._history.append(block)
            return block

    def history(self, seconds: float) -> np.ndarray:
        """The last `seconds` of audio that read() returned (less if there is not that much)."""
        if not self._history:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(list(self._history))
        return audio[-int(seconds * self.sample_rate):] if seconds > 0 else audio[:0]

    def discard(self, extra_s: float = 0.0) -> int:
        """Forget all queued audio and the next extra_s seconds; the history is cleared. Returns blocks dropped."""
        dropped = 0
        while True:
            try:
                self._queue.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        self._history.clear()
        self._skip = int(extra_s * self.sample_rate)
        return dropped

    def close(self, timeout_s: float = 5.0) -> bool:
        """Close the stream (once). False if closing hung: then quit with os._exit, never wait for it."""
        stream, self._stream = self._stream, None
        if stream is None:
            return True
        return close_stream_safely(stream, timeout_s)


def main() -> None:
    """Checkpoint: record (Enter = start/stop) and print duration, loudest 50 ms and peak of each recording."""
    print("Level checkpoint. Enter = start, Enter = stop. Control+C to quit.")
    mic = Microphone()
    number = 0
    while True:
        try:
            input(f"\n[Enter] start recording {number + 1} ")
            mic.start()
            input("  recording... [Enter] stop ")
            audio = mic.stop()
        except (KeyboardInterrupt, EOFError):
            mic.stop()
            print()
            break
        number += 1
        print(f"  #{number}: {len(audio) / mic.sample_rate:.2f} s, loudest 50 ms {loudness_db(audio):6.1f} dB, "
              f"peak {peak_db(audio):6.1f} dB")


if __name__ == "__main__":
    main()
