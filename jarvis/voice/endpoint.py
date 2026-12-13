"""
End of speech (Phase 4 step 2): notice when sir has stopped talking, instead of a second Enter.

SileroVAD: the Silero VAD v6 model that faster-whisper already ships (faster_whisper/assets/
silero_vad_v6.onnx, 1.2 MB, run with onnxruntime: nothing to install). It gives, for every 32 ms frame
(512 samples at 16 kHz), the probability that it holds speech. Streaming: audio of any length can be
fed; the model state (h, c) and the 64 samples of context before each frame are carried from call to
call, so the result is the same as faster-whisper's one-shot call on the whole recording.

EndOfSpeech turns those probabilities into a decision, frame by frame:
  waiting   nothing said yet
  speaking  speech started: `start_frames` frames in a row >= threshold
  done      after speech, `silence_s` have passed since the first frame below neg_threshold, without a
            frame >= threshold in between (a shorter pause, e.g. "set the volume to... thirty percent",
            does not end it), or the recording reached max_s.
            Frames between neg_threshold and threshold neither start nor reset the silence (the same
            rule as faster-whisper's get_speech_timestamps: temp_end).

Settings chosen before the first benchmark (2026-12-13): threshold 0.5 and neg_threshold 0.35
(faster-whisper's defaults), start_frames 3 (~0.1 s: a click is no speech), silence_s 0.6, max_s 10.

Patience (attempt 1, after the first benchmark cut off 4 of 10 questions in sir's thinking pause:
"set the volume to...", "what's the weather like", "12% of", "what the ETF is"): when the silence reaches
silence_s, `is_unfinished(audio so far)` may say the sentence is not finished yet (unfinished_text():
the STT's text ends on a word a question cannot end on, or on "..."). Then it waits until
patient_silence_s of silence (or sir talks again: the silence starts over, and is checked again).
The STT is needed for the answer anyway; live it runs while the recording goes on.
"""

import re

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
FRAME = 512                       # samples per VAD frame (32 ms)
FRAME_S = FRAME / SAMPLE_RATE
CONTEXT = 64                      # samples of the previous frame the model sees before each frame


def silero_path() -> Path:
    """The Silero VAD model inside the installed faster-whisper package (found without importing it)."""
    spec = importlib.util.find_spec("faster_whisper")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("faster-whisper is not installed: the Silero VAD model comes with it")
    return Path(list(spec.submodule_search_locations)[0]) / "assets" / "silero_vad_v6.onnx"


class SileroVAD:
    """Speech probability per 32 ms frame, streaming. `session` can be a fake in the unit tests."""

    def __init__(self, path: Path | None = None, session=None):
        if session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            options.log_severity_level = 4
            session = ort.InferenceSession(str(path or silero_path()), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        self.session = session
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)

    def process(self, audio) -> list[float]:
        """Probabilities for every complete 32 ms frame in (leftover + audio); the rest waits for more audio."""
        audio = np.concatenate([self._pending, np.asarray(audio, dtype=np.float32).reshape(-1)])
        count = len(audio) // FRAME
        self._pending = audio[count * FRAME:].copy()
        if count == 0:
            return []
        frames = audio[:count * FRAME].reshape(count, FRAME)
        contexts = np.vstack([self._context[None, :], frames[:-1, -CONTEXT:]])
        batch = np.concatenate([contexts, frames], axis=1)                 # (count, 576)
        probs, self._h, self._c = self.session.run(None, {"input": batch, "h": self._h, "c": self._c})
        self._context = frames[-1, -CONTEXT:].copy()
        return [float(p) for p in np.asarray(probs).reshape(-1)]


# Words a spoken question (almost) never ends on: when the text stops on one of these, sir is pausing.
UNFINISHED_WORDS = {
    "a", "an", "the", "to", "of", "off", "for", "in", "on", "at", "by", "with", "from", "about", "into",
    "and", "or", "but", "so", "because", "than", "as", "if", "that", "which", "who", "what", "what's",
    "whats", "when", "where", "how", "is", "are", "was", "were", "be", "can", "could", "would", "should",
    "will", "do", "does", "my", "your", "his", "her", "their", "our", "this", "these", "those", "some",
    "any", "like", "very", "more", "um", "uh", "uhm", "er", "erm", "hmm",
}


def unfinished_text(text: str) -> bool:
    """True if this transcript sounds cut off: it ends on "..." or on a word from UNFINISHED_WORDS."""
    stripped = text.strip()
    if stripped.endswith("...") or stripped.endswith("…"):
        return True
    words = re.findall(r"[a-z0-9%']+", stripped.lower())
    return bool(words) and words[-1].strip("'") in UNFINISHED_WORDS


@dataclass
class Decision:
    state: str                    # "waiting", "speaking" or "done"
    reason: str = ""              # for "done": "silence", "silence after waiting" or "max length"
    checks: int = 0               # times is_unfinished() was asked
    waited: int = 0               # times it said "unfinished" (and Jarvis kept listening)
    speech_start_s: float | None = None   # start of the first frame of speech
    last_speech_s: float | None = None    # end of the last frame >= threshold
    done_at_s: float | None = None        # end of the frame where it was decided


class EndOfSpeech:
    """Feed the recording as it comes in; feed() returns the Decision after the new audio."""

    def __init__(self, vad: SileroVAD, threshold: float = 0.5, neg_threshold: float = 0.35,
                 start_frames: int = 3, silence_s: float = 0.6, max_s: float = 10.0,
                 is_unfinished=None, patient_silence_s: float = 1.6):
        self.vad = vad
        self.threshold, self.neg_threshold = threshold, neg_threshold
        self.start_frames, self.silence_s, self.max_s = start_frames, silence_s, max_s
        self.is_unfinished, self.patient_silence_s = is_unfinished, patient_silence_s
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self.frames = 0
        self.probabilities: list[float] = []
        self._run = 0                     # frames >= threshold in a row (before speech started)
        self._quiet_since = None          # frame number where the current silence began (after speech)
        self._patient = False             # this silence was checked and found "unfinished"
        self._audio: list[np.ndarray] = []
        self.decision = Decision("waiting")

    def feed(self, audio) -> Decision:
        if self.decision.state == "done":
            return self.decision
        if self.is_unfinished is not None:
            self._audio.append(np.asarray(audio, dtype=np.float32).reshape(-1).copy())
        for prob in self.vad.process(audio):
            self.frames += 1
            self.probabilities.append(prob)
            now = self.frames * FRAME_S
            d = self.decision
            if prob >= self.threshold:
                d.last_speech_s = now
            if d.state == "waiting":
                self._run = self._run + 1 if prob >= self.threshold else 0
                if self._run >= self.start_frames:
                    d.state = "speaking"
                    d.speech_start_s = round(now - self.start_frames * FRAME_S, 3)
            else:
                if prob >= self.threshold:
                    self._quiet_since, self._patient = None, False
                elif prob < self.neg_threshold and self._quiet_since is None:
                    self._quiet_since = self.frames - 1          # silence starts at this frame's start
                if self._quiet_since is not None:
                    silent_s = (self.frames - self._quiet_since) * FRAME_S
                    if self._patient and silent_s >= self.patient_silence_s - 1e-9:
                        d.state, d.reason, d.done_at_s = "done", "silence after waiting", round(now, 3)
                    elif not self._patient and silent_s >= self.silence_s - 1e-9:
                        if self._unfinished(now):
                            self._patient = True
                            d.waited += 1
                        else:
                            d.state, d.reason, d.done_at_s = "done", "silence", round(now, 3)
            if d.state != "done" and now >= self.max_s - 1e-9:
                d.state, d.reason, d.done_at_s = "done", "max length", round(now, 3)
            if d.state == "done":
                d.last_speech_s = round(d.last_speech_s, 3) if d.last_speech_s is not None else None
                break
        return self.decision

    def _unfinished(self, now_s: float) -> bool:
        """Ask is_unfinished() about the audio up to now (False without a checker or on an error)."""
        if self.is_unfinished is None:
            return False
        self.decision.checks += 1
        audio = np.concatenate(self._audio)[:int(round(now_s * SAMPLE_RATE))]
        try:
            return bool(self.is_unfinished(audio))
        except Exception:
            return False
