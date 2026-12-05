#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "gigaam @ git+https://github.com/salute-developers/GigaAM@e9bbf2e773eedd217c6f0d3b89b9728c41332b7d",
#     # torch 2.9 is the newest line the CPU index still ships torchaudio for,
#     # and GigaAM's mel front end imports it.
#     "torch==2.9.1",
#     "torchaudio==2.9.1",
#     "rten>=0.29.0a1,<0.30",
# ]
#
# [tool.uv]
# # The export runs torch on CPU only; the RTen check needs no accelerator.
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchaudio = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Export a GigaAM-v4 streaming checkpoint to the ONNX graphs Myna's
``gigaam`` adapter serves — on RTen, never onnxruntime.

    dev/gigaam/export_gigaam_onnx.py [--context-ms 320] [--out DIR]
                                     [--no-check-rten] [--threads N]

Downloads Sber's ``v4_rnnt`` checkpoint at its upstream MD5 (a copy already in
the staging dir is used if its bytes match), exports the dynamic-context
streaming graphs with GigaAM's own exporter (``GigaAMStreaming.to_onnx``), and
writes ``gigaam-v4-rnnt`` into the model cache (``$XDG_CACHE_HOME/myna/models``),
stamped with what it was made from:

- ``v4_rnnt_dynamic_stream_frontend.onnx``: log-mel in, encoder features out,
  carrying the feature normalisation state.
- ``v4_rnnt_dynamic_stream_step.onnx``: the cache-aware encoder step, its
  future context a runtime input (``context_frames``), so 160/320/640 ms all
  run on this one export.
- ``v4_rnnt_dynamic_{e2e,raw}_{decoder,joint}.onnx``: per head, the RNN-T
  prediction net and joint; ``e2e`` writes punctuated text, ``raw`` plain.
- ``v4_rnnt_dynamic_encoder.onnx`` and friends: GigaAM's whole-utterance
  graphs, exported alongside; the adapter does not use them.
- ``v4_rnnt_dynamic.streaming.json``: the upstream manifest (cache specs, the
  chunk geometry).
- ``pieces_{e2e,raw}.json`` and ``myna.json``: what Myna adds — SentencePiece
  pieces by id (the blank is the id one past the last piece), the mel
  parameters the numpy front end mirrors, and the provenance.

``--check-rten`` (the default) loads every graph the adapter serves with the
pinned ``rten`` wheel and steps each once with zero inputs: RTen must run
every operator the export uses, or the script fails before a broken model
directory can reach a snap or a bench.

The mel front end is numpy (``myna.testbed.gigaam.LogMel``), mirroring
torchaudio's ``MelSpectrogram`` with ``center=False`` — the streaming
extractor. A ``center=True`` config fails the export loudly rather than
shipping a model whose mel the adapter cannot reproduce.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

CKPT_URL = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/v4_rnnt.ckpt"
CKPT_MD5 = "af1027b4fa8b306c7aa1974e4b740fe0"
CKPT_NAME = "v4_rnnt.ckpt"
GIGAAM_SHA = "e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"
GIGAAM_REPO = "https://github.com/salute-developers/GigaAM"
# The transformers-format copy of the same weights, recorded for provenance.
HF_REPO = "ai-sage/GigaAM-v4"
HF_REVISION = "rnnt"
HF_SHA = "9fe3ebf50c9e0cce5eed60d546938632238b6a96"

HEADS = ("e2e", "raw")


def stage_checkpoint(stage: Path, retries: int = 3) -> Path:
    """The checkpoint at its pinned MD5: a matching copy in ``stage`` is kept,
    a mismatched one is replaced."""
    path = stage / CKPT_NAME
    expected = bytes.fromhex(CKPT_MD5)

    def digest_of(candidate: Path) -> str:
        md5 = hashlib.md5()
        with candidate.open("rb") as source:
            for block in iter(lambda: source.read(1 << 22), b""):
                md5.update(block)
        return md5.hexdigest()

    if path.is_file() and digest_of(path) == CKPT_MD5:
        return path
    stage.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        temp = path.with_suffix(f".part{attempt}")
        try:
            with urllib.request.urlopen(CKPT_URL) as source, temp.open("wb") as output:
                md5 = hashlib.md5()
                total = 0
                while block := source.read(1 << 22):
                    md5.update(block)
                    total += len(block)
                    output.write(block)
                    if total % (100 << 20) < (1 << 22):
                        print(f"  {total >> 20} MiB", flush=True)
            if md5.digest() != expected:
                raise ValueError(f"{CKPT_URL} hashed {md5.hexdigest()}, expected {CKPT_MD5}")
            temp.replace(path)
            print(f"verified {CKPT_NAME}: {total >> 20} MiB, md5 {CKPT_MD5}")
            return path
        except Exception as exc:  # noqa: BLE001 - report and retry, or re-raise
            temp.unlink(missing_ok=True)
            if attempt == retries:
                raise
            print(f"attempt {attempt} failed ({exc}); retrying", flush=True)
    raise AssertionError("unreachable")


def export(out: Path, context_ms: int, check_rten: bool) -> None:
    import torch  # noqa: PLC0415 - the heavy imports wait for the CLI

    import gigaam

    stage = out.parent / ".gigaam-ckpt"
    ckpt = stage_checkpoint(stage)
    print(f"checkpoint staged at {ckpt}")

    stream_model = gigaam.load_model(
        str(ckpt),
        fp16_encoder=False,
        device="cpu",
        download_root=str(stage),
        streaming=True,
        future_context_ms=context_ms,
    )
    if getattr(stream_model.model.preprocessor, "center", True):
        raise SystemExit(
            "the model's feature extractor is centred; the streaming adapter's "
            "numpy mel frames non-centred windows and cannot reproduce it"
        )
    out.mkdir(parents=True, exist_ok=True)
    prefix = stream_model.to_onnx(str(out), torch.float32, dynamic_context=True)
    print(f"exported streaming graphs as {prefix}")

    manifest = json.loads((out / f"{prefix}.streaming.json").read_text())
    if int(manifest["future_context_ms"]) != context_ms:
        raise SystemExit("the exporter ignored the requested context")

    pieces: dict[str, list[str]] = {}
    for name in HEADS:
        tokenizer = stream_model.model.decodings[name].tokenizer
        if tokenizer.charwise:
            pieces[name] = list(tokenizer.vocab)
        else:
            pieces[name] = [tokenizer.model.IdToPiece(i) for i in range(len(tokenizer.model))]
        (out / f"pieces_{name}.json").write_text(
            json.dumps(pieces[name], ensure_ascii=False) + "\n"
        )

    mel = stream_model.model.preprocessor.featurizer[0]
    spectrogram = mel.spectrogram
    mel_scale = getattr(mel, "mel_scale", mel)
    norm = getattr(mel_scale, "norm", None)
    if norm not in (None, "none", "None"):
        raise SystemExit(
            f"the model's mel filterbank is normalised ({norm!r}); the adapter's numpy bank is not"
        )
    sample_rate = int(getattr(spectrogram, "sample_rate", mel.sample_rate))
    mel_config = {
        "sample_rate": sample_rate,
        "n_fft": int(spectrogram.n_fft),
        "win_length": int(spectrogram.win_length),
        "hop_length": int(spectrogram.hop_length),
        "n_mels": int(getattr(mel_scale, "n_mels", mel.n_mels)),
        "mel_scale": str(getattr(mel_scale, "mel_scale", "htk")),
        "norm": None,
        "f_min": float(getattr(mel_scale, "f_min", 0.0)),
        "f_max": float(getattr(mel_scale, "f_max", None) or sample_rate / 2),
    }

    ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    myna = {
        "heads": list(HEADS),
        "pieces": {name: f"pieces_{name}.json" for name in HEADS},
        "mel": mel_config,
        "source": {
            "ckpt": {
                "url": CKPT_URL,
                "md5": CKPT_MD5,
                "sha256": ckpt_sha,
                "bytes": ckpt.stat().st_size,
            },
            "gigaam_repo": GIGAAM_REPO,
            "gigaam_sha": GIGAAM_SHA,
            "hf_repo": HF_REPO,
            "hf_revision": HF_REVISION,
            "hf_sha": HF_SHA,
            "context_ms": context_ms,
            "dynamic_context": True,
            "torch": torch.__version__,
            "rten_checked": check_rten,
            "exported_by": "dev/gigaam/export_gigaam_onnx.py",
        },
    }
    (out / "myna.json").write_text(json.dumps(myna, indent=2) + "\n")
    print(f"wrote {out / 'myna.json'}")

    if check_rten:
        check_with_rten(out, prefix, manifest, myna)


def _static_dim(spec: list, fallback: int) -> int:
    return spec[-1] if isinstance(spec[-1], int) and spec[-1] > 0 else fallback


def check_with_rten(out: Path, prefix: str, manifest: dict, myna: dict) -> None:
    """Step every graph the adapter serves once, on RTen, with zero inputs:
    RTen must run every operator the export uses, or the model directory does
    not ship."""
    import numpy as np  # noqa: PLC0415
    import rten  # noqa: PLC0415

    def zeros(spec: list[dict]) -> list[np.ndarray]:
        dtypes = {
            "float32": np.float32,
            "float16": np.float16,
            "float": np.float32,
            "int64": np.int64,
            "int32": np.int32,
        }
        return [np.zeros(item["shape"], dtypes.get(item["dtype"], np.float32)) for item in spec]

    mel = myna["mel"]
    dim = int(manifest["encoder_dim"])
    chunk_frames = int(manifest["future_context_ms"] / manifest["frame_shift_ms"])
    rows = int(manifest["subsampling_factor"]) * chunk_frames
    blank = len(json.loads((out / f"pieces_{HEADS[0]}.json").read_text()))

    frontend = rten.Model(str(out / manifest["frontend"]["file"]))
    front_states = zeros(manifest["frontend"]["states"])
    feed: dict[str, np.ndarray] = {
        "features": np.zeros((1, mel["n_mels"], rows), np.float32),
        "feature_lengths": np.array([rows], np.int64),
        **{f"front_{i}": state for i, state in enumerate(front_states)},
    }
    if len(frontend.get_inputs()) != len(feed):
        raise SystemExit("frontend inputs drifted from the manifest")
    outputs = frontend.run(None, feed)
    if len(outputs) != 2 + len(front_states):
        raise SystemExit("frontend outputs drifted from the manifest")
    print("rten ok: frontend")

    step_graph = rten.Model(str(out / manifest["step"]["file"]))
    dynamic = "context_frames" in {node.name for node in step_graph.get_inputs()}
    feed = {
        "features": np.zeros((1, chunk_frames, dim), np.float32),
        "feature_lengths": np.array([chunk_frames], np.int64),
        "position": np.array([0], np.int64),
        "cache_valid": np.array([0], np.int64),
        **{f"cache_{i}": state for i, state in enumerate(zeros(manifest["states"]))},
    }
    if dynamic:
        feed["context_frames"] = np.array([chunk_frames], np.int64)
    outputs = step_graph.run(None, feed)
    if len(outputs) != 4 + len(manifest["states"]):
        raise SystemExit("step outputs drifted from the manifest")
    print("rten ok: encoder step")

    for name in HEADS:
        decoder = rten.Model(str(out / f"{prefix}_{name}_decoder.onnx"))
        inputs = decoder.get_inputs()
        hidden = _static_dim(inputs[1].shape, 320)
        outputs = decoder.run(
            None,
            {
                "x": np.array([[blank]], np.int64),
                "hi": np.zeros((1, 1, hidden), np.float32),
                "ci": np.zeros((1, 1, hidden), np.float32),
            },
        )
        if len(outputs) != 3:
            raise SystemExit(f"{name} decoder outputs drifted")
        joint = rten.Model(str(out / f"{prefix}_{name}_joint.onnx"))
        outputs = joint.run(
            None,
            {
                "enc": np.zeros((1, dim, 1), np.float32),
                "dec": np.zeros((1, hidden, 1), np.float32),
            },
        )
        if outputs[0].shape[-1] != blank + 1:
            raise SystemExit(f"{name} joint vocabulary drifted from the pieces")
        print(f"rten ok: {name} decoder/joint")

    print("RTen runs every graph the adapter serves.")


def main() -> None:
    default_out = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "myna" / "models"
    parser = argparse.ArgumentParser(
        prog="export_gigaam_onnx.py",
        description="Export a GigaAM-v4 streaming checkpoint to the ONNX graphs "
        "Myna's gigaam adapter serves, verified on RTen.",
    )
    parser.add_argument("--context-ms", type=int, default=320, choices=(160, 320, 640))
    parser.add_argument("--out", type=Path, default=default_out / "gigaam-v4-rnnt")
    parser.add_argument(
        "--no-check-rten",
        action="store_true",
        help="skip stepping the graphs with rten (not recommended)",
    )
    parser.add_argument("--threads", type=int, default=8, help="torch CPU threads")
    args = parser.parse_args()

    import torch  # noqa: PLC0415

    torch.set_num_threads(args.threads)
    export(args.out, args.context_ms, not args.no_check_rten)
    print(f"\nServe it with:\n  myna-server --adapter gigaam --model {args.out}")


if __name__ == "__main__":
    main()
