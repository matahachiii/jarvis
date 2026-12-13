"""
Wake word: detect "Hey Jarvis" in a stream of microphone audio, fully on this Mac (Phase 4 step 1).

Engine: pyopen-wakeword 1.1.0 (rhasspy) with the built-in openWakeWord model "hey_jarvis" (v0.1, TFLite).
The TFLite library ships inside the wheel: +10 MB on disk, only numpy as a dependency.
The audio never leaves the Mac.

How it works: the audio is cut into steps of 80 ms (1280 samples at 16 kHz). For every step the model
looks at the last ~1.3 s and gives ONE probability (0..1) that "hey jarvis" was just said.
WakeWordDetector turns those probabilities into detections:
  - threshold:  probability >= threshold is a hit (default 0.5, as in openWakeWord)
  - patience:   that many hits in a row make one detection (default 1)
  - cooldown_s: after a detection, nothing is detected for this many seconds (one "Hey Jarvis" = one detection)
  - the first 5 steps after a reset are ignored (openWakeWord does the same: unreliable at the start)

CPU: the TFLite models run on ONE thread (threads=1, see limit_tflite_threads). With the library
default (every core: 8 threads on the M1) idle listening cost 16.8 and 18.4 % of one core (step 1,
live runs 1-2): waking 8 threads 12 times per second for a tiny model costs more than the work itself.
With 1 thread: 12.1 %; the open microphone alone: 0.44 %.

Two engines for the same three models (melspectrogram -> speech embedding -> "hey jarvis"):
  engine="tflite"  pyopen-wakeword's TFLite models and library (in the wheel)
  engine="onnx"    openWakeWord's ONNX versions of the models (v0.5.1, data/models/openwakeword/,
                   not in git) on onnxruntime, which the venv already has for faster-whisper.
                   CPU attempt 2 (step 1). Same training, not bit-identical: the scores differ a little.
Chosen (2026-12-07): tflite on 1 thread; ~12 % of one core live is accepted (offline it computes
at 2.4 %: live, macOS runs this light work on the slow, frugal efficiency cores).

Two stages (VerifiedWakeWord, plan A after the first benchmark: the model alone missed whispers and
woke up on "Hey Travis", "Hey Charles" and twice on a TV series):
  1. the wake word model with a LOW threshold (0.1) marks a candidate
  2. 0.6 s after the model's probability drops below that threshold again (the end of the "bump", at
     most 1.0 s after the candidate) the STT (faster-whisper, already loaded for the questions)
     transcribes the audio from 2.0 s before the candidate to then; only if it heard "jarvis" does
     Jarvis wake up. (Step 1 used candidate + 0.6 s: once the candidate came so early that the STT
     only heard "Hey"; waiting for the end of the bump fixes that, step 3.)

Live checkpoint (Terminal.app):  python -u -m jarvis.voice.wakeword
"""

import ctypes
import queue
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
STEP_SAMPLES = 1280                      # 80 ms: one probability per step
STEP_S = STEP_SAMPLES / SAMPLE_RATE
WARMUP_STEPS = 5                         # ignored after a reset

ONNX_DIR = Path(__file__).resolve().parents[2] / "data" / "models" / "openwakeword"
MEL_CONTEXT = 480                        # earlier samples the mel model needs: 1280 + 480 = 1760 -> 8 frames
MEL_WINDOW = 76                          # mel frames per embedding (775 ms)
WAKE_WINDOW = 16                         # embeddings per "hey jarvis" score (1.28 s)

VERIFY_BEFORE_S = 2.0                    # stage 2 audio: from this long before the candidate...
VERIFY_AFTER_S = 0.6                     # ...to this long after the END of its bump (the rest of "Jarvis")
MAX_BUMP_S = 1.0                         # a bump (steps >= threshold after the candidate) counts this long at most


def to_int16_bytes(audio) -> bytes:
    """float32 audio in [-1, 1] (microphone, soundfile) -> 16-bit PCM bytes, what the model expects."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def limit_tflite_threads(base_class, num_threads: int | None) -> None:
    """
    Make every TFLite interpreter that pyopen-wakeword creates use `num_threads` threads
    (None = undo: the library default again, every core).

    pyopen-wakeword 1.1.0 (pinned) creates its interpreters with NO options:
    `self.lib.TfLiteInterpreterCreate(model, None)`, right after TfLiteWakeWord.__init__ loaded the
    TFLite library into `self.lib`. This wraps that __init__: afterwards, `self.lib.TfLiteInterpreterCreate`
    is replaced (for that object only) by a version that passes options with SetNumThreads(num_threads).
    The calculation itself does not change, only how many threads share it.
    """
    original = getattr(base_class.__init__, "jarvis_original", base_class.__init__)
    if num_threads is None:
        base_class.__init__ = original
        return

    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        lib = self.lib
        lib.TfLiteInterpreterOptionsCreate.argtypes = []
        lib.TfLiteInterpreterOptionsCreate.restype = ctypes.c_void_p
        lib.TfLiteInterpreterOptionsSetNumThreads.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.TfLiteInterpreterOptionsSetNumThreads.restype = None
        options = lib.TfLiteInterpreterOptionsCreate()
        if not options:
            raise RuntimeError("TfLiteInterpreterOptionsCreate returned NULL")
        lib.TfLiteInterpreterOptionsSetNumThreads(options, num_threads)
        self.jarvis_options = options           # kept as long as the object (a few bytes)
        create = lib.TfLiteInterpreterCreate

        def create_with_options(model, _no_options):
            return create(model, options)

        lib.TfLiteInterpreterCreate = create_with_options

    __init__.jarvis_original = original
    __init__.jarvis_threads = num_threads
    base_class.__init__ = __init__


def onnx_session(path: Path, threads: int):
    """An onnxruntime session on `threads` threads, without spinning threads and memory arena (idle CPU, RAM)."""
    import onnxruntime as ort    # only when the onnx engine is used

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = threads
    options.enable_cpu_mem_arena = False
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class OnnxFeatures:
    """
    Like pyopen-wakeword's OpenWakeWordFeatures, on onnxruntime: process_streaming(80 ms of 16-bit audio)
    yields one speech embedding (1 x 96). Same steps as openWakeWord's AudioFeatures: the mel model sees
    the new 1280 samples plus the 480 before them (-> 8 frames, then /10 + 2), the embedding model the
    last 76 frames. After a reset the history is "silence" (the frames of an all-zero signal).
    """

    def __init__(self, folder: Path = ONNX_DIR, threads: int = 1, mel=None, embedding=None):
        self.mel = mel or onnx_session(folder / "melspectrogram.onnx", threads)
        self.embedding = embedding or onnx_session(folder / "embedding_model.onnx", threads)
        self._mel_input = self.mel.get_inputs()[0].name
        self._embedding_input = self.embedding.get_inputs()[0].name
        silence = self._mel(np.zeros(STEP_SAMPLES + MEL_CONTEXT, dtype=np.float32))
        self._silent_mels = np.tile(silence[-1], (MEL_WINDOW, 1))
        self.silence_embedding = self._embed(self._silent_mels)
        self.reset()

    def _mel(self, samples: np.ndarray) -> np.ndarray:
        out = self.mel.run(None, {self._mel_input: samples[None, :]})[0]
        return (np.asarray(out, dtype=np.float32).reshape(-1, 32) / 10 + 2).astype(np.float32)

    def _embed(self, mels: np.ndarray) -> np.ndarray:
        out = self.embedding.run(None, {self._embedding_input: mels[None, :, :, None]})[0]
        return np.asarray(out, dtype=np.float32).reshape(1, 96)

    def reset(self) -> None:
        self._samples = np.zeros(MEL_CONTEXT, dtype=np.float32)
        self._mels = self._silent_mels.copy()

    def process_streaming(self, chunk: bytes):
        new = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
        samples = np.concatenate([self._samples, new])
        self._samples = samples[-MEL_CONTEXT:]
        self._mels = np.concatenate([self._mels, self._mel(samples)])[-MEL_WINDOW:]
        yield self._embed(self._mels)


class OnnxWakeModel:
    """Like pyopen-wakeword's OpenWakeWord: process_streaming(embedding) yields the "hey jarvis" probability."""

    def __init__(self, silence_embedding: np.ndarray, folder: Path = ONNX_DIR, threads: int = 1, session=None):
        self.session = session or onnx_session(folder / "hey_jarvis_v0.1.onnx", threads)
        self._input = self.session.get_inputs()[0].name
        self._silence = np.asarray(silence_embedding, dtype=np.float32).reshape(1, 96)
        self.reset()

    def reset(self) -> None:
        self._embeddings = np.tile(self._silence, (WAKE_WINDOW, 1))

    def process_streaming(self, embedding: np.ndarray):
        self._embeddings = np.concatenate([self._embeddings, embedding.reshape(-1, 96)])[-WAKE_WINDOW:]
        out = self.session.run(None, {self._input: self._embeddings[None, :, :]})[0]
        yield float(np.asarray(out).reshape(-1)[0])


@dataclass
class Detection:
    """One "Hey Jarvis"."""

    at_s: float          # stream time (s since the last reset) at the END of the step that completed it
    probability: float   # highest probability among the hits that made this detection


class WakeWordDetector:
    """
    Feed audio of any length with feed(); it returns the detections in that audio.
    Audio that does not fill a whole 80 ms step is kept for the next call.
    `model` and `features` can be replaced by fakes in the unit tests.
    """

    def __init__(self, threshold: float = 0.5, patience: int = 1, cooldown_s: float = 2.0,
                 threads: int | None = 1, engine: str = "tflite", model=None, features=None):
        if engine not in ("tflite", "onnx"):
            raise ValueError(f"Unknown wake word engine '{engine}' (use \"tflite\" or \"onnx\")")
        if (model is None or features is None) and engine == "onnx":
            if threads is None:
                threads = 1
            features = features or OnnxFeatures(threads=threads)
            model = model or OnnxWakeModel(features.silence_embedding, threads=threads)
        elif model is None or features is None:
            from pyopen_wakeword import Model, OpenWakeWord, OpenWakeWordFeatures  # only when really used
            from pyopen_wakeword.wakeword import TfLiteWakeWord

            limit_tflite_threads(TfLiteWakeWord, threads)      # before the interpreters are created
            model = model or OpenWakeWord.from_builtin(Model.HEY_JARVIS)
            features = features or OpenWakeWordFeatures.from_builtin()
        self.model, self.features = model, features
        self.threshold, self.patience, self.cooldown_s = threshold, patience, cooldown_s
        self.threads, self.engine = threads, engine
        label = "default threads" if threads is None else f"{threads} thread{'s' if threads != 1 else ''}"
        source = "openWakeWord onnx, onnxruntime" if engine == "onnx" else "pyopen-wakeword, tflite"
        self.name = f"openwakeword/hey_jarvis ({source}, {label})"
        self.reset()

    def reset(self) -> None:
        """Forget all audio heard so far (stream time back to 0)."""
        self.model.reset()
        self.features.reset()
        self.steps = 0                                  # 80 ms steps scored since the reset
        self.last_probabilities: list[float] = []       # one per step of the last feed() call
        self._pending = np.zeros(0, dtype=np.float32)   # leftover audio, shorter than one step
        self._hits = 0
        self._best = 0.0
        self._quiet_until = 0.0                         # cooldown: no detection before this stream time

    @property
    def time_s(self) -> float:
        """Stream time at the end of the last scored step."""
        return self.steps * STEP_S

    def _score_step(self, chunk: np.ndarray) -> float:
        """Probability for one 80 ms step."""
        prob = 0.0
        for features in self.features.process_streaming(to_int16_bytes(chunk)):
            for value in self.model.process_streaming(features):
                # Normally exactly one value per step. The very first call also scores the silent
                # padding the engine starts with: the LAST value belongs to this step.
                prob = float(value)
        self.steps += 1
        return 0.0 if self.steps <= WARMUP_STEPS else prob

    def feed(self, audio) -> list[Detection]:
        """Score all complete 80 ms steps in (leftover + audio); return the detections among them."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(self._pending):
            audio = np.concatenate([self._pending, audio])
        count = len(audio) // STEP_SAMPLES
        self._pending = audio[count * STEP_SAMPLES:].copy()

        self.last_probabilities = []
        detections = []
        for index in range(count):
            prob = self._score_step(audio[index * STEP_SAMPLES:(index + 1) * STEP_SAMPLES])
            self.last_probabilities.append(prob)
            at_s = self.time_s
            if at_s <= self._quiet_until:
                self._hits, self._best = 0, 0.0
                continue
            if prob >= self.threshold:
                self._hits += 1
                self._best = max(self._best, prob)
            else:
                self._hits, self._best = 0, 0.0
            if self._hits >= self.patience:
                detections.append(Detection(round(at_s, 3), round(self._best, 3)))
                self._quiet_until = at_s + self.cooldown_s
                self._hits, self._best = 0, 0.0
        return detections


def says_jarvis(text: str) -> bool:
    """Stage 2: did the STT hear the word Jarvis? ("Hey, Jarvis." / "Jarvis's" yes; "drivers", "Travis" no)"""
    return re.search(r"\bjarvis", text.lower()) is not None


@dataclass
class Verdict:
    """One stage-1 candidate and what stage 2 made of it."""

    at_s: float          # stage 1: end of the step where the model passed its (low) threshold
    probability: float
    accepted: bool       # stage 2: the STT heard "jarvis"
    text: str            # what the STT heard ("" on an error)
    stt_s: float         # time the STT took
    window_s: float      # length of the audio the STT got


class VerifiedWakeWord:
    """
    Two-stage wake word: `detector` (with a low threshold) proposes candidates, `stt` checks them.
    feed() keeps the last few seconds of audio. A candidate is checked once its bump has ended (a step
    below the threshold, or MAX_BUMP_S after the candidate) and VERIFY_AFTER_S of audio after the end
    of the bump has arrived. finish() checks the candidates still waiting (end of a recording).
    Any STT error = rejected.
    """

    def __init__(self, detector: WakeWordDetector, stt, before_s: float = VERIFY_BEFORE_S,
                 after_s: float = VERIFY_AFTER_S, max_bump_s: float = MAX_BUMP_S):
        self.detector, self.stt = detector, stt
        self.before_s, self.after_s, self.max_bump_s = before_s, after_s, max_bump_s
        self.keep = int((before_s + max_bump_s + after_s + 1.0) * SAMPLE_RATE)   # audio kept, in samples
        self.reset()

    def reset(self) -> None:
        self.detector.reset()
        self._audio = np.zeros(0, dtype=np.float32)
        self._start = 0                          # sample number (since the reset) of self._audio[0]
        self._waiting: list[dict] = []           # {"candidate": Detection, "bump_end": s, "ended": bool}

    def feed(self, audio) -> list[Verdict]:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        self._audio = np.concatenate([self._audio, audio])
        extra = len(self._audio) - self.keep
        if extra > 0:
            self._audio = self._audio[extra:]
            self._start += extra
        first_step = self.detector.steps
        for candidate in self.detector.feed(audio):
            self._waiting.append({"candidate": candidate, "bump_end": candidate.at_s, "ended": False})
        for index, prob in enumerate(self.detector.last_probabilities):
            step_end = (first_step + index + 1) * STEP_S
            for item in self._waiting:
                if item["ended"] or step_end <= item["candidate"].at_s + 1e-9:
                    continue
                if prob >= self.detector.threshold and step_end - item["candidate"].at_s <= self.max_bump_s + 1e-9:
                    item["bump_end"] = step_end
                else:
                    item["ended"] = True
        return self._check(final=False)

    def finish(self) -> list[Verdict]:
        return self._check(final=True)

    def _check(self, final: bool) -> list[Verdict]:
        end = self._start + len(self._audio)
        verdicts, still_waiting = [], []
        for item in self._waiting:
            candidate = item["candidate"]
            stop = int(round((item["bump_end"] + self.after_s) * SAMPLE_RATE))
            if (not item["ended"] or stop > end) and not final:
                still_waiting.append(item)
                continue
            begin = max(int(round((candidate.at_s - self.before_s) * SAMPLE_RATE)), self._start)
            window = self._audio[begin - self._start:min(stop, end) - self._start]
            start = time.perf_counter()
            try:
                text = self.stt.transcribe(window).text
            except Exception:
                text = None
            verdicts.append(Verdict(candidate.at_s, candidate.probability, bool(text) and says_jarvis(text),
                                    text or "", round(time.perf_counter() - start, 3),
                                    round(len(window) / SAMPLE_RATE, 2)))
        self._waiting = still_waiting
        return verdicts


def main() -> None:
    """Checkpoint: listen to the microphone, show probabilities >= 0.1 and every detection."""
    import sounddevice as sd

    start = time.perf_counter()
    detector = WakeWordDetector()
    print(f"Wake word ready: {detector.name} (loaded in {time.perf_counter() - start:.2f} s, "
          f"threshold {detector.threshold})")
    print('Say "Hey Jarvis". Probabilities >= 0.1 are shown. Control+C to quit.')

    blocks: queue.Queue = queue.Queue()

    def callback(indata, frames, time_info, status) -> None:
        blocks.put(indata[:, 0].copy())         # audio thread: only hand the block over

    found = 0
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=STEP_SAMPLES, callback=callback):
            while True:
                try:
                    audio = blocks.get(timeout=0.5)
                except queue.Empty:
                    continue
                first_step = detector.steps
                detections = detector.feed(audio)
                for number, prob in enumerate(detector.last_probabilities, start=first_step + 1):
                    if prob >= 0.1:
                        print(f"  {number * STEP_S:7.2f} s  p = {prob:.2f}")
                for detection in detections:
                    found += 1
                    print(f"  >>> HEY JARVIS #{found} at {detection.at_s:.2f} s (p = {detection.probability:.2f})")
    except KeyboardInterrupt:
        print()
    except Exception as error:
        print(f"Microphone error: {error}\nCheck System Settings > Sound > Input and the Microphone "
              "permission for Terminal.")
    print(f"{found} detection(s) in {detector.time_s:.0f} s of audio.")


if __name__ == "__main__":
    main()
