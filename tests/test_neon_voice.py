"""Browser-only Gemini voice. Synthetic data, no mic or network."""
import base64
import io
import json
from pathlib import Path
import queue
import shutil
import subprocess
import wave
from unittest.mock import MagicMock, patch

import httpx
import pytest

from core.chat.llm_providers.base import LLMResponse
from core.chat.llm_providers.gemini import GeminiProvider, GeminiError
from core.conversation.browser_source import BrowserConversationSource
from core.conversation.neon import NeonTurn, LABEL, MODEL, SPEECH_MODEL, DEFAULT_STYLE
from core.conversation.manager import ConversationManager
from core.stt.stt_null import NullWhisperClient


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_capture_mixes_desktop_channels_and_preserves_mono():
    script = Path(__file__).parent / "js" / "conv-capture.test.mjs"
    subprocess.run(["node", str(script)], check=True, timeout=15)


def test_gemini_meter_reports_peak_and_speech_then_resets():
    sent = queue.Queue()
    gate = MagicMock()
    gate.is_speech.side_effect = [True] + [False] * 9
    src = BrowserConversationSource(MagicMock(neon_chat="test"), gate, sent.put)
    src.start()
    try:
        src.push_pcm(b"\x00\x80" + bytes(10 * 1024 - 2))
        assert sent.get(timeout=2) == {"type": "mic_level", "peak": 32768, "speech": True}
        assert sent.get(timeout=2) == {"type": "mic_level", "peak": 0, "speech": False}
    finally:
        src.close()


def _provider():
    return GeminiProvider(dict(provider="gemini", api_key="test", model=MODEL,
                               base_url="https://example.invalid/v1beta/interactions"))


def _turn():
    return NeonTurn(b"\x10\x20" * 512, 16000, "test")


def _response(*pieces):
    for piece in pieces:
        yield {"type": "content", "text": piece}
    yield {"type": "done", "response": LLMResponse(content="".join(pieces))}


def test_audio_only_on_current_input_and_instructions_across_tools():
    provider, turn = _provider(), _turn()
    messages = [{"role": "system", "content": "persona"}, {"role": "user", "content": "old"},
                {"role": "assistant", "content": "ok"}, {"role": "user", "content": LABEL}]
    turn.bind("gemini", provider, MODEL, "test", {}, messages[-1])
    body = provider._request(messages, None, {}, True)
    assert body["model"] == MODEL
    assert body["system_instruction"].startswith("persona")
    assert "speech_metadata" in body["system_instruction"]
    assert '"voice":"Sulafat"' in body["system_instruction"]
    assert "fixed Sulafat voice" in body["system_instruction"]
    assert "<long pause>" in body["system_instruction"]
    audio = body["input"][-1]["content"][-1]
    assert audio["type"] == "audio" and audio["mime_type"] == "audio/wav"
    with wave.open(io.BytesIO(base64.b64decode(audio["data"]))) as f:
        assert f.getparams()[:3] == (1, 2, 16000)
        assert f.readframes(512) == b"\x10\x20" * 512
    provider._previous, provider._pending = "previous", {"a": "lookup"}
    messages.append({"role": "tool", "tool_call_id": "a", "content": "ok"})
    follow = provider._request(messages, None, {}, True)
    assert follow["system_instruction"] == body["system_instruction"]
    assert audio["data"] not in json.dumps(follow)
    assert audio["data"] not in json.dumps(messages)
    provider.end_turn()
    typed = provider._request(messages[:3], None, {}, True)
    assert typed["system_instruction"] == "persona" and "audio" not in json.dumps(typed)


@pytest.mark.parametrize("key,model,chat,settings", [
    ("proxy", MODEL, "test", {}), ("gemini", "other", "test", {}),
    ("gemini", MODEL, "other", {}), ("gemini", MODEL, "test", {"private_chat": True}),
    ("gemini", MODEL, "test", None)])
def test_no_fallback_or_chat_change(key, model, chat, settings):
    row = {"role": "user", "content": LABEL}
    with pytest.raises(GeminiError):
        _turn().bind(key, _provider(), model, chat, settings, row)
    assert "_gemini_audio" not in row


def test_split_directives_never_spoken_or_saved_as_prose():
    turn = _turn()
    reply = "<heard>How are you?</heard>\n[[soft, amused]] Fine <chuckle> today."
    events = list(turn.direct(_response(*reply)))
    assert turn.transcript == "How are you?" and turn.style == "soft, amused"
    assert "".join(e["text"] for e in events[:-1]) == events[-1]["response"].content == "Fine  today."
    assert not any("heard" in e.get("speech_text", "") for e in events)
    next_events = list(turn.direct(_response("<heard>wrong</heard>[[warm]] Done.")))
    assert turn.transcript == "How are you?" and next_events[-1]["response"].content == "Done."


def test_malformed_caption_cannot_be_read_back():
    with pytest.raises(GeminiError):
        list(_turn().direct(_response("<heard>only the mic")))
    plain = list(_turn().direct(_response("Just words.")))
    assert plain[-1]["response"].content == "Just words."


def test_mic_usage_is_the_original_input_not_tool_replays():
    provider, turn = _provider(), _turn()
    for audio in (83, 167):
        usage = {"total_input_tokens": 300, "total_cached_tokens": 30,
                 "input_tokens_by_modality": [{"modality": "text", "tokens": 300 - audio},
                                              {"modality": "audio", "tokens": audio}]}
        events = [{"event_type": "interaction.completed",
                   "interaction": {"status": "completed", "usage": usage}}]
        result = list(turn.direct(provider._consume(events, False)))[-1]["response"]
        assert result.usage["prompt_tokens"] == 270
        assert turn.audio_usage() == {"mic": 83}


def test_speech_counts_multiple_requests_and_respects_emotion():
    provider, turn = _provider(), _turn()
    styles = []
    counts = iter([(4, 28), (11, 90), None])

    def handler(request):
        part = json.loads(request.content)["input"][0]["content"][0]
        styles.append(part["annotations"][0]["style"])
        pair = next(counts)
        result = {"status": "completed"}
        if pair:
            result["usage"] = {"total_input_tokens": pair[0], "total_output_tokens": pair[1]}
        done = {"event_type": "interaction.completed", "interaction": result}
        return httpx.Response(200, text=f"data: {json.dumps(done)}\n\n")

    with httpx.Client(transport=httpx.MockTransport(handler)) as provider._client:
        turn.bind("gemini", provider, MODEL, "test", {}, {"role": "user"})
        for style in ("", "delighted, laughing", ""):
            events = turn.direct(_response(f"[[{style}]] Hello."))
            text = "".join(e.get("speech_text", "") for e in events)
            list(turn.generate_stream(text, "ignored", 1.0))
    assert styles == [DEFAULT_STYLE, "delighted, laughing", DEFAULT_STYLE]
    assert turn.audio_usage()["tts"] == {"model": SPEECH_MODEL, "calls": 3,
                                         "reported": 2, "input": 15, "output": 118}


@pytest.mark.parametrize("whole_phrases,expected_files", [(False, 2), (True, 1)])
def test_speech_stream_has_only_directed_reply_and_decodable_chunks(whole_phrases, expected_files):
    provider = _provider()
    turn = NeonTurn(bytes(1024), 16000, "test", whole_phrases=whole_phrases)
    pcm = b"\x01\x02" * 6500
    def handler(request):
        assert str(request.url) == "https://example.invalid/v1beta/interactions"
        body = json.loads(request.content)
        assert body["generation_config"]["speech_config"] == [{"voice": "Sulafat"}]
        assert body["model"] == SPEECH_MODEL and not body["store"]
        assert body["input"][0]["content"] == [
            {"type": "text", "text": "OK <sigh> now.",
             "annotations": [{"type": "speech_metadata", "style": "gentle"}]}]
        assert "previous_interaction_id" not in body
        def audio(data):
            return {"type": "audio", "mime_type": "audio/l16", "data": base64.b64encode(data).decode()}
        events = [{"event_type": "step.start", "step": {"type": "model_output", "content": [audio(pcm[:12000])]}},
                  {"event_type": "step.delta", "delta": audio(pcm[12000:])},
                  {"event_type": "interaction.completed", "interaction": {"status": "completed"}}]
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))
    with httpx.Client(transport=httpx.MockTransport(handler)) as provider._client:
        turn.bind("gemini", provider, MODEL, "test", {}, {"role": "user"})
        events = turn.direct(_response("<heard>private input</heard>[[gentle]] OK <sig", "h> now."))
        speech = "".join(e.get("speech_text", "") for e in events)
        out = bytearray()
        chunks = list(turn.generate_stream(speech, "ignored", 1.0))
        assert len(chunks) == expected_files
        for chunk in chunks:
            with wave.open(io.BytesIO(chunk)) as w:
                assert w.getparams()[:3] == (1, 2, 24000)
                out.extend(w.readframes(w.getnframes()))
        assert out == pcm
        assert turn.audio_usage()["tts"]["calls"] == 1
        assert turn.audio_usage()["tts"]["reported"] == 0


@patch("core.voice_privacy.voice_lands", return_value=("test", False))
@pytest.mark.parametrize("manual_stop", [True, False])
def test_voice_interruption_policy_during_browser_playback(lands, manual_stop):
    system = MagicMock(conversation_mode_enabled=False)
    sm = system.llm_chat.session_manager
    sm.get_settings_for.return_value = {"llm_primary": "gemini", "llm_model": MODEL}
    sm.get_active_chat_name.return_value = "test"
    system.enter_conversation_mode_external.side_effect = lambda acquire, **kw: acquire()
    sent = []
    src = ConversationManager(system, gate=MagicMock()).start_browser(
        sent.append, "test", whole_phrases=True, manual_stop=manual_stop)
    try:
        stream = MagicMock(cancel_flag=False)
        stream.chat_stream.return_value = iter([
            {"type": "tts_chunk", "audio_b64": "AA==", "stream_id": "s"},
            {"type": "final"}])
        system.llm_chat.begin_stream.return_value = stream, "sid", "test"
        assert src.driver.engine.begin_response()
        automatic_stops = []

        def playback(timeout):
            # The text is finished, but the first file is still playing.
            for _ in range(10):
                src.driver.push_frame(bytes(1024), True)
            automatic_stops.extend(m for m in sent if m["type"] == "barge_stop")
            if manual_stop:
                src.stop()  # the Stop button can still cut the sink

        with patch.object(src, "wait", side_effect=playback) as wait:
            src.driver._run_turn(bytes(1600))
            wait.assert_called_once()
        assert any(m["type"] == "tts_chunk" for m in sent)
        assert len(automatic_stops) == (0 if manual_stop else 1)
        assert sum(m["type"] == "barge_stop" for m in sent) == 1
        assert system.cancel_generation.called == (not manual_stop)
        if manual_stop:
            assert src.driver.engine.state == "idle"
    finally:
        src.close()


@patch("core.voice_privacy.voice_lands", return_value=("test", False))
def test_browser_only_bypasses_transcription_by_explicit_choice(lands):
    system = MagicMock(conversation_mode_enabled=False, whisper_client=NullWhisperClient())
    sm = system.llm_chat.session_manager
    sm.get_settings_for.return_value = {"llm_primary": "gemini", "llm_model": MODEL}
    sm.get_active_chat_name.return_value = "test"
    system.enter_conversation_mode_external.side_effect = lambda acquire, **kw: acquire()
    mgr = ConversationManager(system, gate=MagicMock())
    assert mgr.start_browser(lambda _: None) is None
    assert mgr.start_browser(lambda _: None, "wrong") is None
    src = mgr.start_browser(lambda _: None, "test", whole_phrases=True)
    try:
        stream = MagicMock(cancel_flag=False)
        seen = []
        def chat(text):
            assert stream.neon_turn.whole_phrases
            seen.append((text, stream.neon_turn.chat))
            yield {"type": "final"}
        stream.chat_stream.side_effect = chat
        system.llm_chat.begin_stream.return_value = stream, "sid", "test"
        src.driver._transcribe_fn = MagicMock(side_effect=AssertionError("no STT"))
        with patch.object(src, "wait"), patch("core.stt.utterance.heard") as hook:
            src.driver._run_turn(bytes(1600))
            assert seen == [(LABEL, "test")]
            lands.return_value = ("test", True)
            src.driver._run_turn(bytes(1600))
            assert len(seen) == 1
            hook.assert_not_called()
        src.driver._transcribe_fn.assert_not_called()
    finally:
        src.close()


@patch("core.voice_privacy.voice_lands", return_value=("test", False))
def test_browser_hears_about_the_provider_error_without_a_settings_guess(lands):
    system = MagicMock(conversation_mode_enabled=False, whisper_client=NullWhisperClient())
    sm = system.llm_chat.session_manager
    sm.get_settings_for.return_value = {"llm_primary": "gemini", "llm_model": MODEL}
    sm.get_active_chat_name.return_value = "test"
    system.enter_conversation_mode_external.side_effect = lambda acquire, **kw: acquire()
    sent = []
    src = ConversationManager(system, gate=MagicMock()).start_browser(sent.append, "test")
    try:
        stream = MagicMock(cancel_flag=False)
        stream.chat_stream.side_effect = GeminiError("gateway_timeout · Deadline expired")
        system.llm_chat.begin_stream.return_value = stream, "sid", "test"
        with patch.object(src, "wait"):
            src.driver._run_turn(bytes(1600))
        assert {"type": "notice", "msg": "gateway_timeout · Deadline expired"} in sent
    finally:
        src.close()


@pytest.mark.parametrize("partial", [False, True])
def test_speech_worker_surfaces_sanitized_failure_after_zero_or_more_frames(partial):
    from core.tts.stream_pump import StreamingTTSPump
    provider, turn = _provider(), _turn()
    calls = []
    def handler(request):
        calls.append(request)
        events = []
        if partial:
            events.append({"event_type": "step.delta", "delta": {"type": "audio", "mime_type": "audio/l16",
                           "data": base64.b64encode(bytes(12000)).decode()}})
        events.append({"event_type": "interaction.failed", "interaction": {"errors": [
            {"code": "service_unavailable", "message": "Service unavailable. api_key=private"}]}})
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))

    with httpx.Client(transport=httpx.MockTransport(handler)) as provider._client:
        turn.bind("gemini", provider, MODEL, "test", {}, {"role": "user"})
        pump = StreamingTTSPump(MagicMock(), provider_override=turn, voice_override=turn.voice,
                                chat_settings={"private_chat": False}, force=True)
        events = pump.push("Give me an answer.") + list(pump.flush_and_close())
    notices = [e["message"] for e in events if e["type"] == "notice"]
    assert len(calls) == len(notices) == 1
    assert "service_unavailable" in notices[0] and "private" not in notices[0]
    assert any(e["type"] == "tts_chunk" for e in events) == partial


def test_cloud_renderer_failure_does_not_retry_or_invoke_house_voice():
    from core.tts.stream_pump import StreamingTTSPump
    system, turn = MagicMock(), _turn()
    turn.generate_stream = MagicMock(side_effect=GeminiError("test failure"))
    pump = StreamingTTSPump(system, provider_override=turn, voice_override=turn.voice,
                            chat_settings={"private_chat": False}, force=True)
    events = pump.push("Keep the text of this reply.") + list(pump.flush_and_close())
    turn.generate_stream.assert_called_once()
    system.tts._provider.generate.assert_not_called()
    system.tts._provider.generate_stream.assert_not_called()
    assert any(e["type"] == "notice" and "Cloud speech" in e["message"] for e in events)


def test_even_forced_cloud_voice_checks_chat_privacy():
    from core.tts.stream_pump import StreamingTTSPump
    turn = _turn()
    turn.generate_stream = MagicMock()
    pump = StreamingTTSPump(None, provider_override=turn, chat_settings={"private_chat": True}, force=True)
    assert pump.push("must remain local")[0]["type"] == "notice"
    assert not list(pump.flush_and_close())
    turn.generate_stream.assert_not_called()
