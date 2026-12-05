"""GigaAM-v4 (Sber ai-sage) dual-head streaming RNN-T behind ``SttService``, on
RTen with no onnxruntime and no torch.

A natively streaming transducer: each step takes one chunk of new audio
(0.32 s at the exported 320 ms future context), carries the frontend's
normalisation state and the encoder's per-layer caches into the next, and its
tokens are never revised. So every token commits the step it is decoded, and a
step costs the same at minute one as at minute sixty.

The model runs on RTen (``rten.Model``), the pure-Rust ONNX runtime: the
adapter's only dependency beyond numpy is the ``rten`` wheel. The graphs come
from ``gigaam.load_model("v4_rnnt", streaming=True).to_onnx(...)`` as laid out
by ``dev/gigaam/export_gigaam_onnx.py``, which also verifies RTen runs every
exported graph before stamping the model directory:

- ``<prefix>_stream_frontend.onnx``: log-mel rows in, encoder features out,
  carrying the feature normalisation state.
- ``<prefix>_stream_step.onnx``: the cache-aware encoder step.
- ``<prefix>_<head>_{decoder,joint}.onnx``: per head (``e2e`` = punctuated
  text, ``raw`` = plain), the RNN-T prediction net and joint.
- ``<prefix>.streaming.json``: the upstream export manifest (cache specs, the
  chunk geometry).
- ``myna.json``: what Myna adds — the mel parameters, the heads and their
  piece lists, and what the export was made from.
- ``pieces_<head>.json``: SentencePiece pieces by id; the blank is the id one
  past the last piece.

The mel front end is numpy, mirroring torchaudio's ``MelSpectrogram`` with
``center=False`` (the streaming models' extractor) frame for frame: frame k
windows samples ``[k * hop, k * hop + n_fft)`` and is computed once its window
lies wholly in the audio.

Checked against the upstream torch stream by ``dev/gigaam/parity.py``.
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from myna.core import (
    PHASE_PREPARING,
    PHASE_READY,
    AudioFormat,
    Capabilities,
    Disposition,
    EventSink,
    PcmChunk,
    SessionConfig,
    TranscriptionDone,
    TranscriptionError,
    TranscriptionFinal,
    TranscriptionProgress,
)
from myna.testbed.adapter import Candidate, runtime_versions

RATE = 16_000
FORMAT = AudioFormat(sample_rate_hz=RATE, channels=1, sample_width_bytes=2)

# NeMo's greedy RNN-T default: tokens one encoder frame may emit.
MAX_SYMBOLS = 10

# The heads a dual-head export ships, in its order; the first is the
# punctuated one.
HEADS = ("e2e", "raw")

_LOAD_HEARTBEAT_S = 2.0

# The log-mel the v4 streaming export's config names, as defaults the export's
# ``myna.json`` confirms or replaces. torchaudio: a 20 ms window and hop, HTK
# triangles over 0..8 kHz, no norm, log(clamp(x, 1e-9, 1e9)).
DEFAULT_MEL = {
    "sample_rate": RATE,
    "n_fft": 320,
    "win_length": 320,
    "hop_length": 160,
    "n_mels": 64,
    "mel_scale": "htk",
    "norm": None,
    "f_min": 0.0,
    "f_max": float(RATE / 2),
}

Floats = NDArray[np.float32]

_DTYPES: dict[str, Any] = {
    "float32": np.float32,
    "float": np.float32,
    "float16": np.float16,
    "int64": np.int64,
    "int32": np.int32,
}


def mel_filterbank(sample_rate: int, n_mels: int, n_fft: int, f_min: float, f_max: float) -> Floats:
    """The HTK triangle bank, torchaudio's ``melscale_fbanks(norm=None)``:
    rows are rfft bins, columns mels."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(freq: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(
            freq < min_log_hz,
            freq / f_sp,
            min_log_mel + np.log(np.maximum(freq, min_log_hz) / min_log_hz) / logstep,
        )

    def mel_to_hz(mels: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(
            mels < min_log_mel, mels * f_sp, min_log_hz * np.exp(logstep * (mels - min_log_mel))
        )

    corners = np.linspace(
        float(hz_to_mel(np.array(f_min))), float(hz_to_mel(np.array(f_max))), n_mels + 2
    )
    points = mel_to_hz(corners)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    rising = (freqs[:, None] - points[None, :-2]) / (points[1:-1] - points[:-2])[None, :]
    falling = (points[None, 2:] - freqs[:, None]) / (points[2:] - points[1:-1])[None, :]
    bank: Floats = np.minimum(rising, falling).clip(0.0).astype(np.float32)
    return bank


class LogMel:
    """torchaudio's ``MelSpectrogram(center=False)`` + ``SpecScaler``, in numpy.

    Frame k windows samples ``[k * hop, k * hop + n_fft)`` with a periodic
    Hann; a frame exists once its window lies wholly in the audio. The power
    spectrum goes through the HTK triangle bank and ``log(clamp(x, 1e-9, 1e9))``.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.n_fft = int(config["n_fft"])
        self.hop = int(config["hop_length"])
        self.win = int(config["win_length"])
        self.n_mels = int(config["n_mels"])
        sample_rate = int(config["sample_rate"])
        f_min = float(config["f_min"])
        f_max = float(config["f_max"])
        if config.get("mel_scale", "htk") != "htk":
            raise ValueError(f"unsupported mel scale: {config.get('mel_scale')!r}")
        if config.get("norm") not in (None, "", "none", "None"):
            raise ValueError(f"unsupported mel norm: {config.get('norm')!r}")
        # np.hanning(M + 1) is the periodic Hann of length M, torch's default.
        self._window = np.hanning(self.win + 1)[: self.win].astype(np.float32)
        self._bank = mel_filterbank(sample_rate, self.n_mels, self.n_fft, f_min, f_max)

    def frames_for(self, samples: int) -> int:
        """Complete frames a signal of ``samples`` samples holds."""
        return max(0, (samples - self.n_fft) // self.hop + 1)

    def __call__(self, window: Floats, frames: int) -> Floats:
        """Mel rows for the first ``frames`` frames of ``window``, which must
        hold ``(frames - 1) * hop + n_fft`` samples: [n_mels, frames]."""
        if frames <= 0:
            return np.zeros((self.n_mels, 0), np.float32)
        strided = np.lib.stride_tricks.sliding_window_view(window, self.n_fft)
        windows = strided[:: self.hop][:frames] * self._window
        spectrum = np.fft.rfft(windows, axis=1)
        power = (spectrum.real**2 + spectrum.imag**2) @ self._bank
        rows: Floats = np.log(np.clip(power, 1e-9, 1e9)).astype(np.float32).T
        return rows


class MelQueue:
    """Log-mel rows over a growing signal, each identical to the row a pass
    over the whole signal gives it, minus the rows a step has already taken."""

    def __init__(self, mel: LogMel) -> None:
        self._mel = mel
        self._audio = np.zeros(0, np.float32)
        self._consumed = 0  # samples trimmed from the front already
        self._rows: Floats | None = None
        self.rows = 0  # frames computed

    def push(self, samples: Floats) -> None:
        self._audio = np.concatenate([self._audio, samples])
        total = self._consumed + len(self._audio)
        ready = self._mel.frames_for(total)
        new = ready - self.rows
        if new > 0:
            lo = self.rows * self._mel.hop - self._consumed
            span = (new - 1) * self._mel.hop + self._mel.n_fft
            rows = self._mel(self._audio[lo : lo + span], new)
            self._rows = rows if self._rows is None else np.concatenate([self._rows, rows], axis=1)
            self.rows = ready
        drop = ready * self._mel.hop - self._consumed
        self._audio = self._audio[drop:]
        self._consumed += drop

    def pending(self) -> int:
        """Rows computed but not yet taken."""
        return 0 if self._rows is None else self._rows.shape[1]

    def take(self, count: int) -> Floats:
        """The first ``count`` pending rows, and forget them."""
        rows = np.zeros((self._mel.n_mels, 0), np.float32)
        if self._rows is not None:
            rows = self._rows[:, :count].copy()
            rest = self._rows[:, count:]
            self._rows = rest if rest.shape[1] else None
        return rows


@dataclass
class HeadState:
    """Greedy RNN-T state for one output head, carried across steps."""

    h: Floats
    c: Floats
    blank: int
    prev: int = -1
    prediction: Floats | None = None
    tokens: list[int] = field(default_factory=list)
    published_len: int = 0

    def __post_init__(self) -> None:
        if self.prev < 0:
            self.prev = self.blank


PredictFn = Callable[[int, Floats, Floats], tuple[Floats, Floats, Floats]]
JointFn = Callable[[Floats, Floats], Floats]


class GreedyDecoder:
    """Upstream's ``RNNTGreedyDecoding``: at each frame, emit until blank or
    ``max_symbols``; only an emission advances the prediction net, so its
    projection is recomputed once per emission, not per attempt."""

    def __init__(self, max_symbols: int = MAX_SYMBOLS) -> None:
        self.max_symbols = max_symbols

    def decode(self, frames: Floats, state: HeadState, predict: PredictFn, joint: JointFn) -> None:
        """Append the tokens ``frames`` (features, time) decodes into ``state``."""
        if state.prediction is None:
            state.prediction, state.h, state.c = predict(state.prev, state.h, state.c)
        for t in range(frames.shape[1]):
            frame = np.ascontiguousarray(frames[None, :, t : t + 1])
            for _ in range(self.max_symbols):
                assert state.prediction is not None
                logits = joint(frame, state.prediction.transpose(0, 2, 1))
                token = int(np.argmax(logits.reshape(-1)))
                if token == state.blank:
                    break
                state.tokens.append(token)
                state.prev = token
                state.prediction, state.h, state.c = predict(token, state.h, state.c)


def detokenize(pieces: list[str], tokens: list[int]) -> str:
    """Text for ``tokens``, word starts as spaces."""
    return "".join(pieces[t] for t in tokens).replace("▁", " ")


class Stream:
    """One session: its mel queue, the frontend state, the encoder caches and
    both heads' decoder state. The model's graphs are shared across streams."""

    def __init__(self, model: Any, head: str = HEADS[0], max_symbols: int = MAX_SYMBOLS) -> None:
        if head not in model.head_names:
            raise ValueError(f"unknown head {head!r}; the model has {model.head_names}")
        self.model = model
        self.head = head
        self.mel = MelQueue(model.mel)
        self.front: list[Floats] = model.front_states()
        self.caches: list[Floats] = model.encoder_states()
        self.position = 0
        self.cache_valid = 0
        self.heads = {
            name: HeadState(
                h=np.zeros((1, 1, model.pred_hidden), np.float32),
                c=np.zeros((1, 1, model.pred_hidden), np.float32),
                blank=model.blank,
            )
            for name in model.head_names
        }
        self.decoder = GreedyDecoder(max_symbols)
        self._finished = False

    def feed(self, samples: Floats) -> str:
        """Append audio; step every chunk it completes; return the new text of
        this stream's head."""
        self.mel.push(samples)
        while self.mel.pending() >= self.model.chunk_rows:
            self._step(self.mel.take(self.model.chunk_rows), self.model.chunk_rows)
        return self._delta()

    def finish(self) -> str:
        """Zero-pad the remainder to a whole chunk so the last words get the
        right context they wait for, step it, and return the remaining text."""
        if self._finished:
            return ""
        self._finished = True
        rows = self.mel.pending()
        if rows:
            block = self.mel.take(rows)
            padded = np.zeros((block.shape[0], self.model.chunk_rows), np.float32)
            padded[:, :rows] = block
            self._step(padded, rows)
        return self._delta(final=True)

    def _step(self, block: Floats, counts: int) -> None:
        features, lengths, self.front = self.model.frontend_step(
            block[None], np.array([counts], np.int64), self.front
        )
        encoded, encoded_lengths, self.position, self.cache_valid, self.caches = (
            self.model.step_run(
                features,
                lengths,
                self.model.chunk_frames,
                self.position,
                self.cache_valid,
                self.caches,
            )
        )
        frames = np.ascontiguousarray(encoded[0, :, : int(encoded_lengths.reshape(-1)[0])])
        for name, state in self.heads.items():
            self.decoder.decode(
                frames, state, self.model.predictor_for(name), self.model.joint_for(name)
            )

    def _delta(self, final: bool = False) -> str:
        """The new text of this stream's head: everything after the published
        prefix, holding back a trailing replacement character — the piece
        stream can end mid-fragment until the next token completes it."""
        state = self.heads[self.head]
        text = detokenize(self.model.pieces[self.head], state.tokens)
        shown = text if final else text.rstrip("\ufffd")
        delta = shown[state.published_len :]
        state.published_len = len(shown)
        return delta


class _Model:
    """The RTen graphs and the exported metadata, shared by every stream."""

    def __init__(self, model_dir: Path, context_ms: int | None = None) -> None:
        import rten

        def graph(name: str) -> Any:
            return rten.Model(str(model_dir / name))

        manifest = json.loads((model_dir / "streaming.json").read_text())
        mine = json.loads((model_dir / "myna.json").read_text())
        self.prefix: str = manifest["model_name"]
        self.frontend = graph(manifest["frontend"]["file"])
        self.step = graph(manifest["step"]["file"])

        self.head_names = tuple(mine["heads"])
        self.pieces = {
            name: json.loads((model_dir / path).read_text())
            for name, path in mine["pieces"].items()
        }
        self.blank = len(next(iter(self.pieces.values())))
        self._head_graphs = {
            name: (
                graph(f"{self.prefix}_{name}_decoder.onnx"),
                graph(f"{self.prefix}_{name}_joint.onnx"),
            )
            for name in self.head_names
        }
        self.pred_hidden = int(self._head_graphs[self.head_names[0]][0].get_inputs()[1].shape[-1])

        self.mel = LogMel({**DEFAULT_MEL, **mine.get("mel", {})})

        self.subsampling = int(manifest["subsampling_factor"])
        self.frame_ms = float(manifest["frame_shift_ms"])
        exported = int(manifest["future_context_ms"])
        self.dynamic_context = any(node.name == "context_frames" for node in self.step.get_inputs())
        requested = exported if context_ms is None else int(context_ms)
        if not self.dynamic_context and requested != exported:
            raise ValueError(
                f"this export's context is fixed at {exported} ms; {requested} ms needs "
                "a dynamic-context export"
            )
        if requested % self.frame_ms:
            raise ValueError(f"context {requested} ms is not a multiple of {self.frame_ms:g} ms")
        self.chunk_frames = int(requested / self.frame_ms)
        self.chunk_rows = self.subsampling * self.chunk_frames

        self.frontend_specs = manifest["frontend"]["states"]
        self.cache_specs = manifest["states"]

    def front_states(self) -> list[Floats]:
        return [np.zeros(item["shape"], _DTYPES[item["dtype"]]) for item in self.frontend_specs]

    def encoder_states(self) -> list[Floats]:
        return [np.zeros(item["shape"], _DTYPES[item["dtype"]]) for item in self.cache_specs]

    def frontend_step(
        self, block: Floats, counts: NDArray[np.int64], front: list[Floats]
    ) -> tuple[Floats, NDArray[Any], list[Floats]]:
        """Mel rows and their real count in, encoder features and the next
        frontend state out."""
        feed: dict[str, Any] = {"features": np.ascontiguousarray(block), "feature_lengths": counts}
        feed.update({f"front_{i}": state for i, state in enumerate(front)})
        outputs = self.frontend.run(None, feed)
        return (
            np.asarray(outputs[0], np.float32),
            outputs[1],
            [np.asarray(value, np.float32) for value in outputs[2:]],
        )

    def step_run(
        self,
        features: Floats,
        lengths: NDArray[Any],
        context_frames: int,
        position: int,
        cache_valid: int,
        caches: list[Floats],
    ) -> tuple[Floats, NDArray[Any], int, int, list[Floats]]:
        """One encoder step: features in, encoded frames and the next caches
        out. RTen hands int64 outputs back as int32, so the scalars are read
        through ``int()``."""
        feed: dict[str, Any] = {
            "features": np.ascontiguousarray(features),
            "feature_lengths": np.asarray(lengths, np.int64),
            "position": np.array([position], np.int64),
            "cache_valid": np.array([cache_valid], np.int64),
        }
        if self.dynamic_context:
            feed["context_frames"] = np.array([context_frames], np.int64)
        feed.update({f"cache_{i}": state for i, state in enumerate(caches)})
        outputs = self.step.run(None, feed)
        return (
            np.asarray(outputs[0], np.float32),
            outputs[1],
            int(outputs[2].reshape(-1)[0]),
            int(outputs[3].reshape(-1)[0]),
            [np.asarray(value, np.float32) for value in outputs[4:]],
        )

    def predictor_for(self, name: str) -> PredictFn:
        """The head's prediction net: (token, h, c) in, (projection, h, c) out."""
        model = self._head_graphs[name][0]

        def predict(token: int, h: Floats, c: Floats) -> tuple[Floats, Floats, Floats]:
            outputs = model.run(None, {"x": np.array([[token]], np.int64), "hi": h, "ci": c})
            return tuple(np.asarray(value, np.float32) for value in outputs)  # type: ignore[return-value]

        return predict

    def joint_for(self, name: str) -> JointFn:
        """The head's joint: encoder frame [1, dim, 1] and prediction
        [1, 1, hidden] in, logits over the vocabulary out."""
        model = self._head_graphs[name][1]

        def joint(frame: Floats, prediction: Floats) -> Floats:
            outputs = model.run(
                None,
                {
                    "enc": np.ascontiguousarray(frame),
                    "dec": np.ascontiguousarray(prediction.transpose(0, 2, 1)),
                },
            )
            return np.asarray(outputs[0], np.float32)

        return joint


def _append_to(texts: list[str]) -> Callable[[str], Awaitable[None]]:
    async def append(text: str) -> None:
        texts.append(text)

    return append


def _default_model_dir() -> str:
    env = os.environ.get("MODEL_DIR")
    if env:
        return env
    return str(Path.home() / ".cache" / "myna" / "models" / "gigaam-v4-rnnt")


class GigaAMAdapter:
    """GigaAM-v4 streaming RNN-T on RTen behind ``SttService``."""

    def __init__(
        self,
        model_dir: str | None = None,
        *,
        streaming: bool = True,
        head: str = HEADS[0],
        context_ms: int | None = None,
    ) -> None:
        """``streaming=False`` decodes exactly the same way and holds every
        commit back for one final at the end: the batch emission mode, for
        clients and benchmarks that compare the two."""
        self._model_dir = Path(model_dir or _default_model_dir())
        self._streaming = streaming
        self._head = head
        self._context_ms = context_ms
        self._model: _Model | None = None
        self._model_lock = asyncio.Lock()

    @property
    def streaming(self) -> bool:
        return self._streaming

    @property
    def candidate(self) -> Candidate:
        return Candidate(
            model=self._model_dir.name,
            engine="rten-cpu",
            streaming_strategy="native-transducer",
        )

    def capabilities(self) -> Capabilities:
        return Capabilities(
            models=(self._model_dir.name,),
            languages=("ru", "en"),
            input_formats=(FORMAT,),
            punctuation=self._head == "e2e",
            translation=False,
            streaming=self._streaming,
            runtime={**runtime_versions(("rten", "rten")), "head": self._head},
        )

    async def _load_model(self) -> _Model:
        async with self._model_lock:
            if self._model is None:
                self._model = await asyncio.to_thread(_Model, self._model_dir, self._context_ms)
            return self._model

    async def unload(self) -> None:
        """Release the RTen graphs (idle unload). Idempotent."""
        async with self._model_lock:
            self._model = None
        gc.collect()

    async def _load_with_heartbeat(self, emit: EventSink) -> _Model:
        load = asyncio.ensure_future(self._load_model())
        await emit(TranscriptionProgress(phase=PHASE_PREPARING))
        while not load.done():
            done, _ = await asyncio.wait({load}, timeout=_LOAD_HEARTBEAT_S)
            if not done:
                await emit(TranscriptionProgress(phase=PHASE_PREPARING))
        model = await load
        await emit(TranscriptionProgress(phase=PHASE_READY))
        return model

    async def run_session(
        self,
        config: SessionConfig,
        audio: AsyncIterator[PcmChunk],
        emit: EventSink,
    ) -> None:
        fmt = config.audio_format
        if fmt.channels != 1 or fmt.sample_width_bytes != 2 or fmt.sample_rate_hz != RATE:
            await emit(
                TranscriptionError(
                    code="unsupported_audio_format",
                    message=(
                        f"need {RATE} Hz mono S16LE, got {fmt.sample_rate_hz} Hz "
                        f"{fmt.channels}ch {8 * fmt.sample_width_bytes}-bit"
                    ),
                )
            )
            return
        try:
            model = await self._load_with_heartbeat(emit)
            stream = Stream(model, head=self._head)
            committed: list[str] = []
            held: list[str] = []

            async def commit(text: str) -> None:
                if not committed:
                    text = text.lstrip()
                if text:
                    await emit(
                        TranscriptionFinal(
                            text=text,
                            disposition=Disposition.COMMITTED,
                            segment_index=len(committed),
                        )
                    )
                    committed.append(text)

            # Batch decodes the same way and holds the text back.
            step = commit if self._streaming else _append_to(held)
            async for chunk in audio:
                samples = np.frombuffer(chunk.data, "<i2").astype(np.float32) / 32768.0
                await step(await asyncio.to_thread(stream.feed, samples))
            await step(await asyncio.to_thread(stream.finish))
            await commit("".join(held))
            await emit(TranscriptionDone(text="".join(committed)))
        except Exception as exc:
            await emit(
                TranscriptionError(code="inference_failed", message=f"{type(exc).__name__}: {exc}")
            )
