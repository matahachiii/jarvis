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

Level checkpoint (Enter = start/stop, prints duration and loudness):  python -m jarvis.voice.microphone
"""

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
