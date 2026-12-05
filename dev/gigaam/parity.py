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
#     "websockets>=16.0",
# ]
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
"""Check a Myna GigaAM export driven through the adapter's own code against
the upstream torch stream on the same clips.

    parity.py EXPORT_DIR CLIP.wav [--context-ms 320] [--seconds 60]
              [--head e2e] [--packets-s 0.32]

Runs in the export environment (gigaam + torch + rten). Both sides get the
same packets: the upstream ``GigaAMStreaming.transcribe_partial`` and the
adapter's ``Stream.feed`` on exactly the same PCM. Prints both heads' texts,
the first packet whose tokens diverge, and each side's real-time factor.

The bar is fp32 token identity, Nemotron-parity style: same tokens, same text,
both heads, deltas included. A numeric flip means the numpy mel or a graph
differs from torch and the export must not ship.
"""

import argparse
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server" / "src"))

from myna.testbed.gigaam import Stream, _Model, detokenize  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("export", type=Path)
parser.add_argument("clip")
parser.add_argument("--context-ms", type=int, default=320, choices=(160, 320, 640))
parser.add_argument("--seconds", type=float, default=60.0)
parser.add_argument(
    "--packets-s", type=float, default=None, help="packet length in seconds (default: the context)"
)
parser.add_argument("--head", default="e2e", choices=("e2e", "raw"))
parser.add_argument("--threads", type=int, default=8)
args = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(args.threads)
import gigaam  # noqa: E402

with wave.open(args.clip) as w:
    assert w.getframerate() == 16000 and w.getnchannels() == 1, "need 16 kHz mono"
    pcm = np.frombuffer(w.readframes(int(args.seconds * 16000)), "<i2")
audio = pcm.astype(np.float32) / 32768.0

model = _Model(args.export, args.context_ms)
stream = Stream(model, head=args.head)

upstream = gigaam.load_model(
    str(args.export.parent / ".gigaam-ckpt" / "v4_rnnt.ckpt"),
    fp16_encoder=False,
    device="cpu",
    streaming=True,
    future_context_ms=model.chunk_frames * model.frame_ms,
)
heads = list(upstream.model.decodings)

packet_s = args.packets_s or model.chunk_frames * model.frame_ms / 1000
packet_size = int(packet_s * 16000)
packets = [audio[i : i + packet_size] for i in range(0, len(audio), packet_size)]

up_text = {name: "" for name in heads}
first_divergence = None
up_elapsed = mine_elapsed = 0.0

for index, packet in enumerate(packets):
    started = time.perf_counter()
    result = upstream.transcribe_partial(torch.from_numpy(packet))
    up_elapsed = time.perf_counter() - started
    started = time.perf_counter()
    stream.feed(packet)
    mine_elapsed = time.perf_counter() - started
    for name in heads:
        up_text[name] += result[name].text
    mine_text = detokenize(model.pieces[args.head], stream.heads[args.head].tokens)
    if mine_text != up_text[args.head] and first_divergence is None:
        first_divergence = index
        print(f"diverged at packet {index}:")
        print(f"  adapter: {mine_text!r}")
        print(f"  torch:   {up_text[args.head]!r}")

tail = upstream.flush()
stream.finish()
for name in heads:
    up_text[name] += tail[name].text

for name in heads:
    mine = detokenize(model.pieces[name], stream.heads[name].tokens)
    mark = "OK" if mine == up_text[name] else "MISMATCH"
    print(f"{name} ({mark}):")
    print(f"  torch:   {up_text[name]!r}")
    print(f"  adapter: {mine!r}")

rtf = mine_elapsed / packet_size * 16000
print(f"\nlast-packet adapter RTF: {rtf:.4f} (torch {up_elapsed / packet_size * 16000:.4f})")

if first_divergence is not None or any(
    detokenize(model.pieces[name], stream.heads[name].tokens) != up_text[name] for name in heads
):
    sys.exit(1)
print("parity: token-identical on both heads.")
