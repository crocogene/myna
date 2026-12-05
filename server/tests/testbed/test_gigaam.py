"""The GigaAM adapter's own logic, without RTen or a model: the numpy log-mel
and its framing, chunk stepping with the zero-padded flush, greedy RNN-T with
the deferred publication, and the session's events. The real graphs are
checked against the upstream torch stream by ``dev/gigaam/parity.py``, and the
export verifies RTen runs every graph at all."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

np = pytest.importorskip("numpy", reason="adapter extras not installed")

from myna.core import (  # noqa: E402
    PHASE_PREPARING,
    PHASE_READY,
    AudioFormat,
    Disposition,
    PcmChunk,
    SessionConfig,
    TranscriptionDone,
    TranscriptionError,
    TranscriptionFinal,
    TranscriptionProgress,
)
from myna.testbed import gigaam  # noqa: E402
from myna.testbed.gigaam import (  # noqa: E402
    FORMAT,
    MAX_SYMBOLS,
    GigaAMAdapter,
    GreedyDecoder,
    HeadState,
    LogMel,
    MelQueue,
    Stream,
    detokenize,
    mel_filterbank,
)

Floats = gigaam.Floats

# A toy window the mel framing tests run on: 10-sample windows hopping 4.
HOP, N_FFT, N_MELS = 4, 10, 2


def toy_mel(config: dict | None = None) -> LogMel:
    return LogMel(
        {
            "sample_rate": 16_000,
            "n_fft": N_FFT,
            "win_length": N_FFT,
            "hop_length": HOP,
            "n_mels": N_MELS,
            "mel_scale": "htk",
            "f_min": 0.0,
            "f_max": 8000.0,
            **(config or {}),
        }
    )


def test_the_filterbank_is_triangles():
    bank = mel_filterbank(16_000, n_mels=4, n_fft=8, f_min=0.0, f_max=8_000.0)
    assert bank.shape == (5, 4)  # rfft bins of n_fft 8 over 0..8 kHz
    assert (bank >= 0).all()
    # The DC bin sits in no triangle, the corners may not either; the
    # interior of the bank is covered, and low bins belong to low mels.
    assert (bank[0] == 0).all()
    assert (bank.max(axis=1)[1:-1] > 0).all()
    # The Nyquist bin sits in no triangle either; the last covered bin still
    # belongs to a higher mel than the first covered one.
    assert bank[-1].max() == 0.0
    assert int(np.argmax(bank[1])) < int(np.argmax(bank[-2]))


def test_the_window_is_a_periodic_hann():
    mel = toy_mel()
    np.testing.assert_allclose(
        mel._window,
        0.5 - 0.5 * np.cos(2 * np.pi * np.arange(mel.win) / mel.win),
        rtol=1e-6,
        atol=1e-6,
    )
    assert mel.frames_for(0) == 0
    assert mel.frames_for(N_FFT - 1) == 0
    assert mel.frames_for(N_FFT) == 1
    assert mel.frames_for(N_FFT + 3 * HOP) == 4


@settings(max_examples=60, deadline=None)
@given(
    pieces=st.lists(st.integers(1, 400), min_size=1, max_size=30),
    seed=st.integers(0, 2**16),
)
def test_mel_frames_match_a_pass_over_the_whole_signal(pieces, seed):
    signal = np.random.default_rng(seed).standard_normal(sum(pieces)).astype(np.float32)
    mel = toy_mel()
    whole = mel(signal, mel.frames_for(len(signal)))
    queue = MelQueue(mel)
    at = 0
    for n in pieces:
        queue.push(signal[at : at + n])
        at += n
    assert queue.rows == whole.shape[1]
    np.testing.assert_allclose(queue.take(queue.pending()), whole, rtol=1e-5, atol=1e-5)


def test_a_queue_holds_rows_back_and_takes_them_in_order():
    mel = toy_mel()
    signal = np.random.default_rng(3).standard_normal(N_FFT + 6 * HOP).astype(np.float32)
    whole = mel(signal, mel.frames_for(len(signal)))
    queue = MelQueue(mel)
    queue.push(signal[: N_FFT + 2 * HOP])  # three frames
    assert queue.pending() == 3
    first = queue.take(2)
    assert first.shape == (N_MELS, 2)
    assert queue.pending() == 1
    queue.push(signal[N_FFT + 2 * HOP :])
    assert queue.rows == whole.shape[1]
    rest = queue.take(queue.pending())
    np.testing.assert_allclose(first, whole[:, :2], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rest, whole[:, 2:], rtol=1e-5, atol=1e-5)


def test_silence_is_the_log_floor():
    mel = toy_mel()
    rows = mel(np.zeros(N_FFT, np.float32), 1)
    assert rows.shape == (N_MELS, 1)
    np.testing.assert_allclose(rows, np.log(1e-9), rtol=1e-6)


BLANK = 3
PIECES = {"e2e": ["▁a", "b", "c"], "raw": ["▁a", "b", "c"]}
FRAME_VALUE = 10.0


def scripted_joint(script: list[int]):
    """A joint that returns the next token of ``script`` as its argmax, then
    blank forever; it records the encoder frame and the prediction it was
    asked about."""
    calls: list[tuple[float, float]] = []

    def joint(frame, prediction):
        calls.append((float(frame[0, 0, 0]), float(prediction[0, 0, 0])))
        logits = np.zeros(BLANK + 1, np.float32)
        logits[script.pop(0) if script else BLANK] = 1.0
        return logits

    return joint, calls


def fresh_head() -> HeadState:
    return HeadState(
        h=np.zeros((1, 1, 1), np.float32), c=np.zeros((1, 1, 1), np.float32), blank=BLANK
    )


def scripted_predict():
    """A prediction net that marks its projection with the token, so the test
    can see which token the joint was conditioned on."""
    seen: list[int] = []

    def predict(token, h, c):
        seen.append(token)
        projection = np.full((1, 1, 1), float(token), np.float32)
        return projection, h + 1, c + 1

    return predict, seen


def test_greedy_emits_until_blank_and_only_emissions_advance_the_prediction_net():
    head = fresh_head()
    predict, seen = scripted_predict()
    joint, calls = scripted_joint([0, BLANK, BLANK, 2, BLANK])
    frames = np.array([[FRAME_VALUE, 20.0, 30.0]], np.float32)
    GreedyDecoder().decode(frames, head, predict, joint)
    assert head.tokens == [0, 2]
    # The first projection is the blank's, the next two are the emissions'.
    assert seen == [BLANK, 0, 2]
    # Frames with a token are asked twice (once more after the emission);
    # blank-only frames once.
    assert calls == [
        (FRAME_VALUE, float(BLANK)),
        (FRAME_VALUE, 0.0),
        (20.0, 0.0),
        (30.0, 0.0),
        (30.0, 2.0),
    ]


def test_greedy_moves_on_after_max_symbols_at_one_frame():
    head = fresh_head()
    predict, _ = scripted_predict()
    joint, _ = scripted_joint([0] * MAX_SYMBOLS + [BLANK])
    frames = np.array([[FRAME_VALUE, 20.0]], np.float32)
    GreedyDecoder().decode(frames, head, predict, joint)
    assert head.tokens == [0] * MAX_SYMBOLS


def test_greedy_carries_its_state_across_calls():
    head = fresh_head()
    predict, _ = scripted_predict()
    joint, _ = scripted_joint([2, BLANK])
    GreedyDecoder().decode(np.zeros((1, 1), np.float32), head, predict, joint)
    predict, seen = scripted_predict()
    joint, calls = scripted_joint([BLANK])
    GreedyDecoder().decode(np.ones((1, 1), np.float32), head, predict, joint)
    assert seen == []  # no emission, no prediction-net call
    # The joint was conditioned on the previous call's emission without the
    # prediction net running again.
    assert calls == [(1.0, 2.0)]


def test_detokenize_joins_pieces_and_marks_word_starts():
    assert detokenize(PIECES["e2e"], [0, 1, 2]) == " abc"
    assert detokenize(PIECES["e2e"], []) == ""


class FakeModel:
    """Echoes each chunk through a one-feature 'encoder' and counts steps, so
    a test can see what each step got."""

    def __init__(self):
        self.mel = toy_mel()
        self.chunk_frames = 2
        self.chunk_rows = 8
        self.pred_hidden = 1
        self.blank = BLANK
        self.pieces = PIECES
        self.head_names = ("e2e", "raw")
        self.front: list[Floats] = []
        self.blocks: list[Floats] = []
        self.counts: list[int] = []
        self.emitted: set[float] = set()

    def front_states(self):
        return [np.zeros((1, 1), np.float32)]

    def encoder_states(self):
        return [np.zeros((1, 1), np.float32)]

    def frontend_step(self, block, counts, front):
        self.blocks.append(block[0].copy())
        self.counts.append(int(counts[0]))
        frames = block.shape[-1] // 4
        # The real frontend pads the conv itself: physical frames out, the
        # count of *valid* ones derived from the real audio length.
        valid = -(-int(counts[0]) // 4)
        features = np.arange(frames, dtype=np.float32)[None, None, :] + 1
        return features, np.array([valid], np.int64), [state + 1 for state in front]

    def step_run(self, features, lengths, context, position, valid, caches):
        encoded = features[:, :, : int(lengths[0])]
        return (
            encoded,
            np.array([encoded.shape[-1]], np.int64),
            position + 1,
            valid + 1,
            [cache + 1 for cache in caches],
        )

    def predictor_for(self, name):
        def predict(token, h, c):
            projection = np.full((1, 1, 1), float(token), np.float32)
            return projection, h, c

        return predict

    def joint_for(self, name):
        def joint(frame, prediction):
            logits = np.zeros(BLANK + 1, np.float32)
            value = float(frame[0, 0, 0])
            # Emit "a" once per frame, then blank.
            logits[BLANK if value in self.emitted else 0] = 1.0
            self.emitted.add(value)
            return logits

        return joint


def a_stream() -> Stream:
    return Stream(FakeModel())  # type: ignore[arg-type]


def test_a_stream_steps_each_full_chunk_and_carries_the_states_through():
    model = FakeModel()
    stream = Stream(model)  # type: ignore[arg-type]
    # 38 samples = 8 mel rows at hop 4 and n_fft 10: one chunk.
    text = stream.feed(np.zeros(7 * HOP + N_FFT, np.float32))
    assert model.blocks[0].shape == (N_MELS, 8)
    assert model.counts == [8]
    assert stream.position == 1 and stream.cache_valid == 1
    assert stream.front[0] == 1 and stream.caches[0] == 1
    assert text == " a a"  # one emission per encoder frame, two frames


def test_a_stream_holds_back_a_partial_chunk():
    model = FakeModel()
    stream = Stream(model)  # type: ignore[arg-type]
    assert stream.feed(np.zeros(N_FFT + HOP, np.float32)) == ""
    assert model.blocks == []


def test_the_flush_pads_the_remainder_to_a_whole_chunk_with_the_real_count():
    model = FakeModel()
    stream = Stream(model)  # type: ignore[arg-type]
    stream.feed(np.zeros(N_FFT + 2 * HOP, np.float32))  # 3 rows, held
    assert model.blocks == []
    assert stream.finish() == " a"
    assert model.blocks[0].shape == (N_MELS, 8)  # padded to a whole chunk
    assert model.counts == [3]  # the real length went in


def test_a_finished_stream_is_quiet():
    stream = a_stream()
    stream.finish()
    assert stream.finish() == ""


def test_an_unknown_head_is_rejected():
    with pytest.raises(ValueError, match="unknown head"):
        Stream(FakeModel(), head="zz")  # type: ignore[arg-type]


def test_a_delta_holds_a_trailing_replacement_character_back():
    model = FakeModel()
    model.pieces = {"e2e": ["a", "\ufffd", "b"], "raw": ["a", "\ufffd", "b"]}
    stream = Stream(model)  # type: ignore[arg-type]
    state = stream.heads["e2e"]
    state.tokens = [0, 1]
    assert stream._delta() == "a"
    state.tokens.append(2)
    assert stream._delta() == "\ufffdb"
    assert stream._delta(final=True) == ""


# --- the session -------------------------------------------------------------


class ScriptedStream:
    """Replays texts: one per ``feed``, the last for ``finish``."""

    texts: list[str] = []
    fail = False

    def __init__(self, model, head="e2e"):
        self.model, self.head = model, head

    def feed(self, samples):
        if ScriptedStream.fail:
            raise RuntimeError("encoder exploded")
        assert samples.dtype == np.float32
        return ScriptedStream.texts.pop(0)

    def finish(self):
        return ScriptedStream.texts.pop(0)


class LoadedModel:
    head_names = ("e2e", "raw")


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr(gigaam, "Stream", ScriptedStream)
    ScriptedStream.fail = False
    a = GigaAMAdapter("/nowhere/gigaam-v4-rnnt")

    async def load():
        a._model = LoadedModel()  # type: ignore[assignment]
        return a._model

    monkeypatch.setattr(a, "_load_model", load)
    return a


async def run(adapter, chunks=2, fmt=FORMAT):
    events = []

    async def emit(event):
        events.append(event)

    async def audio():
        for _ in range(chunks):
            yield PcmChunk(data=b"\x00\x40" * 160, format=fmt)

    await adapter.run_session(SessionConfig(audio_format=fmt), audio(), emit)
    return events


async def test_every_step_commits_and_done_is_their_concatenation(adapter):
    ScriptedStream.texts = [" Привет", "", " world."]
    events = await run(adapter)
    assert [type(e) for e in events[:2]] == [TranscriptionProgress, TranscriptionProgress]
    assert (events[0].phase, events[1].phase) == (PHASE_PREPARING, PHASE_READY)
    finals = [e for e in events if isinstance(e, TranscriptionFinal)]
    assert [(f.text, f.segment_index, f.disposition) for f in finals] == [
        ("Привет", 0, Disposition.COMMITTED),
        (" world.", 1, Disposition.COMMITTED),
    ]
    assert events[-1] == TranscriptionDone(text="Привет world.")


async def test_batch_holds_every_step_for_one_final(adapter):
    adapter._streaming = False
    ScriptedStream.texts = [" Привет", "", " world."]
    events = await run(adapter)
    finals = [e for e in events if isinstance(e, TranscriptionFinal)]
    assert [(f.text, f.segment_index) for f in finals] == [("Привет world.", 0)]
    assert events[-1] == TranscriptionDone(text="Привет world.")
    assert not adapter.capabilities().streaming


async def test_leading_space_only_text_is_not_a_commit(adapter):
    ScriptedStream.texts = [" ", " Hi", ""]
    events = await run(adapter)
    finals = [e for e in events if isinstance(e, TranscriptionFinal)]
    assert [(f.text, f.segment_index) for f in finals] == [("Hi", 0)]
    assert events[-1] == TranscriptionDone(text="Hi")


async def test_silence_ends_with_an_empty_done(adapter):
    ScriptedStream.texts = ["", "", ""]
    events = await run(adapter)
    assert not [e for e in events if isinstance(e, TranscriptionFinal)]
    assert events[-1] == TranscriptionDone(text="")


async def test_a_failing_step_is_an_inference_error(adapter):
    ScriptedStream.fail = True
    events = await run(adapter)
    assert isinstance(events[-1], TranscriptionError)
    assert events[-1].code == "inference_failed"
    assert "encoder exploded" in events[-1].message


@pytest.mark.parametrize(
    "fmt",
    [
        AudioFormat(sample_rate_hz=48_000, channels=1, sample_width_bytes=2),
        AudioFormat(sample_rate_hz=16_000, channels=2, sample_width_bytes=2),
        AudioFormat(sample_rate_hz=16_000, channels=1, sample_width_bytes=4),
    ],
)
async def test_other_formats_are_refused_before_loading(adapter, fmt):
    events = await run(adapter, fmt=fmt)
    assert len(events) == 1
    assert events[0].code == "unsupported_audio_format"
    assert adapter._model is None


async def test_capabilities_and_candidate(adapter):
    caps = adapter.capabilities()
    assert caps.streaming and caps.punctuation and not caps.translation
    assert caps.languages == ("ru", "en")
    assert caps.models == ("gigaam-v4-rnnt",)
    assert caps.runtime == {"head": "e2e"}
    assert adapter.candidate.engine == "rten-cpu"
    assert adapter.candidate.streaming_strategy == "native-transducer"
    assert adapter.streaming


async def test_the_raw_head_is_not_punctuation(adapter):
    plain = GigaAMAdapter("/nowhere/gigaam-v4-rnnt", head="raw")
    assert plain.capabilities().punctuation is False


async def test_unload_forgets_the_model(adapter):
    ScriptedStream.texts = ["", ""]
    await run(adapter, chunks=1)
    await adapter.unload()
    assert adapter._model is None


def test_the_model_dir_defaults_to_the_environment(monkeypatch):
    monkeypatch.setenv("MODEL_DIR", "/snap/x/model")
    assert GigaAMAdapter().candidate.model == "model"
    monkeypatch.delenv("MODEL_DIR")
    assert GigaAMAdapter().candidate.model == "gigaam-v4-rnnt"
