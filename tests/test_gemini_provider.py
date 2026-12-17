"""Gemini Interactions wire tests. No Google credentials or network needed."""
import json
import time
from types import SimpleNamespace

import httpx
import pytest

import config
from core.chat import budget
from core.chat.llm_providers import gemini_session as sessions
from core.chat.llm_providers.base import ToolCall
from core.chat.llm_providers.gemini import GeminiProvider, GeminiError, WATCH, filter_video_tool
from core.chat.llm_providers.openai_compat import OpenAICompatProvider
from functions import web

TOOLS = [t for t in web.TOOLS if t["function"]["name"] == WATCH]
URL = "https://youtu.be/jNQXAC9IVRw?t=5"
CANONICAL = "https://www.youtube.com/watch?v=jNQXAC9IVRw"


def provider(**options):
    return GeminiProvider({"provider": "gemini", "api_key": "k", "model": "gemini-4-neon",
                           "youtube_enabled": True, **options})


def wire(p, *replies):
    pending = iter(replies)
    bodies = []

    def handle(request):
        assert request.url.path == "/v1beta/interactions"
        body = json.loads(request.content)
        bodies.append(body)
        reply = next(pending)
        if isinstance(reply, httpx.Response):
            return reply
        if body["stream"]:
            events = [{"event_type": "step.start", "index": i, "step": step}
                      for i, step in enumerate(reply["steps"])]
            events.append({"event_type": "interaction.completed", "interaction": reply})
            return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))
        return httpx.Response(200, json=reply)

    p._client = httpx.Client(transport=httpx.MockTransport(handle))
    return bodies


def reply(id_, *calls, status=None):
    return {"id": id_, "status": status or ("requires_action" if calls else "completed"),
            "steps": list(calls) or [
                {"type": "thought", "summary": [{"type": "text", "text": "plan"}]},
                {"type": "model_output", "content": [{"type": "text", "text": "OK"}]}],
            "usage": {"total_input_tokens": 20, "total_cached_tokens": 4,
                      "total_output_tokens": 2, "total_thought_tokens": 7, "total_tokens": 29}}


def call(id_, url=URL):
    return {"type": "function_call", "id": id_, "name": WATCH, "arguments": {"url": url}}


def user(text):
    return {"role": "user", "content": text}


def assistant():
    return {"role": "assistant", "content": "OK"}


discover = GeminiProvider.model_window


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(sessions, "_saved", {})
    monkeypatch.setattr(budget, "_last", {})
    monkeypatch.setattr(config, "LLM_MAX_HISTORY", 0)
    monkeypatch.setattr(GeminiProvider, "model_window", lambda self, model: 1_000_000)
    monkeypatch.setattr(config, "CONTEXT_LIMIT", 131070)


@pytest.mark.parametrize("response,expected", [(httpx.Response(200, json={"inputTokenLimit": 1000000}), 1000000),
                                               (httpx.Response(404), None),
                                               (httpx.Response(200, json={"inputTokenLimit": True}), None)])
def test_model_window_uses_effective_model_and_caches(monkeypatch, response, expected):
    from core.chat.llm_providers import gemini
    monkeypatch.setattr(gemini, "_windows", {})
    requests = []
    def handle(request):
        requests.append(request)
        return response
    p = provider()
    p._client = httpx.Client(transport=httpx.MockTransport(handle))
    assert discover(p, "models/other") == expected
    assert discover(p, "other") == expected
    assert len(requests) == 1 and requests[0].method == "GET"
    assert requests[0].url.path == "/v1beta/models/other"
    assert not requests[0].content


def begin(p, history, source="web", chat="chat", settings=None, tools=TOOLS, eligible=True):
    turn = sessions.ChatTurn(chat, p, p.model, settings or {}, tools, source, eligible)
    messages = [{"role": "system", "content": "current instructions"}, *history, user("next")]
    p.begin_chat(turn, messages + [dict(user("time"), _ghost=True, _inject=True)], messages[-1], messages)
    return turn, messages


def finish(p, turn, rows):
    p.finish_chat(turn, SimpleNamespace(get_messages_for_llm=lambda context_limit: rows))
    p.end_turn()


def send(history=(), source="web", **kwargs):
    p = provider()
    turn, messages = begin(p, history, source, **kwargs)
    bodies = wire(p, reply(f"turn-{len(history)}"))
    p.chat_completion(messages, TOOLS)
    rows = messages[1:] + [assistant()]
    finish(p, turn, rows)
    return bodies[0], rows


@pytest.mark.parametrize("stream", [True, False])
def test_neon_wire_and_usage(stream):
    p = provider(base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    bodies = wire(p, reply("first"))
    options = dict(generation_params={"temperature": .6, "reasoning_effort": "xhigh", "max_tokens": 100})
    if stream:
        events = list(p.chat_completion_stream([user("hi")], **options))
        assert [e["type"] for e in events] == ["thinking", "content", "done"]
        result = events[-1]["response"]
    else:
        result = p.chat_completion([user("hi")], **options)
    assert result.content == "OK" and result.thinking == "plan"
    assert result.usage == dict(prompt_tokens=16, completion_tokens=2, reasoning_tokens=7,
                                total_tokens=29, cache_read_tokens=4)
    assert bodies == [dict(model=p.model, stream=stream, store=True,
                           generation_config=dict(thinking_summaries="auto", thinking_level="xhigh",
                                                  max_output_tokens=100),
                           input=[dict(type="user_input", content=[dict(type="text", text="hi")])])]


@pytest.mark.parametrize("model,effort,expected", [
    ("gemini-4-neon", "minimal", "low"), ("gemini-3.1-pro", "minimal", "low"),
    ("gemini-3.8-flash", "xhigh", "high"), ("gemini-2.5-flash", "low", None)])
def test_thinking_controls(model, effort, expected):
    p = provider(model=model, reasoning_effort=effort, thinking_enabled=False)
    config = p._request([], None, {}, False)["generation_config"]
    assert config.get("thinking_level") == expected and config["thinking_summaries"] == "none"
    assert "thinking_config" not in config and "reasoning_effort" not in config


def test_no_idle_cutoff_and_no_replay(monkeypatch):
    first, rows = send()
    assert "previous_interaction_id" not in first
    later = time.monotonic() + 86400
    monkeypatch.setattr(time, "monotonic", lambda: later)
    second, rows = send(rows, "voice")
    assert second["previous_interaction_id"] == "turn-0"
    assert second["input"] == [{"type": "user_input", "content": [{"type": "text", "text": "next"}]}]
    assert "current instructions" in second["system_instruction"] and second["tools"]
    tick, rows = send(rows, "cadence")
    assert tick["previous_interaction_id"] == "turn-2"
    assert send(rows)[0]["previous_interaction_id"] == "turn-4"


@pytest.mark.parametrize("window,threshold", [(1000000, 10000), (10000, 8000), (None, 5000)])
@pytest.mark.parametrize("gap", [0, 1])
def test_projected_threshold_then_resume(monkeypatch, window, threshold, gap):
    monkeypatch.setattr(config, "CONTEXT_LIMIT", 5000)
    monkeypatch.setattr(GeminiProvider, "model_window", lambda self, model: window)
    _, rows = send()
    saved = next(iter(sessions._saved.values()))
    assert saved.used == 29  # cache hits already included
    saved.used = threshold - min(8192, threshold // 4) - budget.estimate_messages([user("next")], provider()) - gap
    body, rows = send(rows)
    if gap:
        assert body["previous_interaction_id"] == "turn-0" and len(body["input"]) == 1
    else:
        assert "previous_interaction_id" not in body and len(body["input"]) == 3
    body, _ = send(rows)
    assert body["previous_interaction_id"] == "turn-2" and len(body["input"]) == 1


def test_local_turn_limit_does_not_cause_a_rebuild_per_turn(monkeypatch):
    from core.chat.history import ConversationHistory
    monkeypatch.setattr(config, "LLM_MAX_HISTORY", 4)
    history = ConversationHistory()
    for i in range(6):
        p = provider()
        local = history.get_messages_for_llm(context_limit=0)
        assert len(local) <= 4
        turn, messages = begin(p, local)
        bodies = wire(p, reply(f"item-{i}"))
        p.chat_completion(messages)
        if i:
            assert bodies[0]["previous_interaction_id"] == f"item-{i-1}"
            assert len(bodies[0]["input"]) == 1
        history.add_user_message("next")
        history.add_assistant_final(f"answer-{i}")
        p.finish_chat(turn, history)
        p.end_turn()
    meter = budget.meter("chat", 100)
    assert meter["stored"] and meter["used"] == 29 and meter["limit"] == 262140
    local = history.get_messages_for_llm(context_limit=0)
    local[0] = user("edited")
    assert "previous_interaction_id" not in send(local)[0]


@pytest.mark.parametrize("options,expected", [({}, 262140), ({"interaction_idle_minutes": 30}, 262140),
                                              ({"interaction_idle_minutes": 0}, 0),
                                              ({"stored_context_multiplier": 0}, 0),
                                              ({"interaction_idle_minutes": 0, "stored_context_multiplier": 1.5}, 196605)])
def test_multiplier_for_new_and_existing_installations(options, expected):
    turn, _ = begin(provider(**options), [])
    assert turn.rollover == expected


def test_meter_follows_request_across_rollover_and_new_chain(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_LIMIT", 5000)
    monkeypatch.setattr(GeminiProvider, "model_window", lambda self, model: 6000)
    rows = []
    for i, remote in enumerate([False, True, False, True]):
        p = provider()
        turn, messages = begin(p, rows)
        if not p.continuing:
            fitted = budget.fit(messages, TOOLS, p, "gemini", p.model, 512,
                                chat="chat", live=messages[-1], fresh=True, limit=turn.fresh_limit)
            messages = fitted.messages
        pending = budget.meter("chat", 0)
        assert pending["stored"] == remote and pending["estimated"]
        response = reply(str(i))
        if i == 1:
            response["usage"]["total_tokens"] = 4700
        bodies = wire(p, response)
        p.chat_completion(messages, TOOLS)
        rows.extend([user("next"), assistant()])
        finish(p, turn, rows)
        assert ("previous_interaction_id" in bodies[0]) == remote
        meter = budget.meter("chat", 0)
        assert meter["stored"] == remote
        assert meter["estimated"] != remote
        assert meter["limit"] == (4800 if remote else 3840)
        assert meter["used"] == (response["usage"]["total_tokens"] if remote else fitted.estimate)
        assert budget.report("chat", rows)["meter"] == meter
        assert not budget.meter("other", 0)["stored"]


def test_missing_usage_falls_back():
    p = provider()
    turn, messages = begin(p, [])
    wire(p, dict(reply("no-usage"), usage=None))
    p.chat_completion(messages)
    finish(p, turn, [user("next"), assistant()])
    assert not sessions._saved


def test_intervening_background_exchange_goes_once_as_history():
    _, rows = send()
    rows += [user("scheduled check"), {"role": "assistant", "content": "new observation"}]
    body, rows = send(rows)
    assert body["previous_interaction_id"] == "turn-0"
    assert [step["content"][0]["text"] for step in body["input"]] == [
        "scheduled check", "new observation", "next"]
    body, _ = send(rows)
    assert body["previous_interaction_id"] == "turn-4"
    assert len(body["input"]) == 1


@pytest.mark.parametrize("change", ["edit", "private", "model", "account", "chat", "permissions",
                                    "clear", "regen", "disabled", "tools", "turn-only"])
def test_incompatible_state_rebuilds(change):
    _, rows = send()
    opts, args = {}, {}
    if change == "edit":
        rows[0]["content"] = "changed"
    if change == "private":
        args["settings"] = {"private_chat": True}
    if change == "permissions":
        args["settings"] = {"memory_scope": "none"}
    if change == "chat":
        args["chat"] = "elsewhere"
    if change == "regen":
        args["eligible"] = False
    if change == "model":
        opts["model"] = "gemini-3.8-flash"
    if change == "account":
        opts["api_key"] = "different"
    if change == "disabled":
        opts["interaction_idle_minutes"] = 0
    if change == "tools":
        args["tools"] = []
    if change == "clear":
        sessions.forget("chat")
    if change == "turn-only":
        opts["stored_context_multiplier"] = 0

    p = provider(**opts)
    _, messages = begin(p, rows, **args)
    assert "previous_interaction_id" not in p._request(messages, TOOLS, {}, False)


def test_cancel_incomplete_or_failed_turn_never_commits():
    _, rows = send()
    p = provider()
    turn, messages = begin(p, rows)
    p.end_turn()
    assert not sessions._saved
    wire(p, reply("partial", status="incomplete"))
    p.chat_completion(messages)
    finish(p, turn, messages[1:] + [assistant()])
    assert not sessions._saved


@pytest.mark.parametrize("error", [httpx.Response(404, text="Previous interaction not found"),
                                   httpx.Response(400, text="Input token count exceeded")])
def test_missing_previous_rebuilds_once_without_replaying_tools(error):
    _, rows = send()
    p = provider()
    turn, messages = begin(p, rows)
    def rebuild():
        return budget.fit(messages, chat="chat", max_tokens=100, live=messages[-1],
                          limit=turn.fresh_limit, fresh=True), {"max_tokens": 100}
    p.begin_chat(turn, messages, messages[-1], messages, rebuild=rebuild)
    bodies = wire(p, error, reply("new"))
    p.chat_completion(messages[-1:])
    finish(p, turn, messages[1:] + [assistant()])
    meter = budget.meter("chat", 0)
    assert not meter["stored"] and meter["limit"] == 131070 and meter["estimated"]
    assert bodies[1]["generation_config"]["max_output_tokens"] == 100
    assert len(bodies) == 2 and "previous_interaction_id" in bodies[0]
    assert "previous_interaction_id" not in bodies[1] and len(bodies[1]["input"]) == 3


def sse(*events):
    return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))


@pytest.mark.parametrize("shape", ["stream", "failed", "final", "blocking", "http", "json-on-stream"])
def test_upstream_failure_survives_in_chat_without_echoing_request(shape):
    from core.chat.llm_errors import history_row
    p = provider(api_key="private-key")
    error = {"code": "gateway_timeout", "message": "Deadline expired before operation could complete. "
             "private-key v1_secret-id private transcript https://example.invalid/?key=secret"}
    failed = {"id": "v1_secret-id", "status": "failed", "errors": [error]}
    response = {
        "stream": sse({"event_type": "interaction.created", "interaction": {"id": failed["id"]}},
                      {"event_type": "error", "error": error}),
        "failed": sse({"event_type": "interaction.failed", "interaction": failed}),
        "final": sse({"event_type": "interaction.completed", "interaction": failed}),
        "blocking": httpx.Response(200, json=failed),
        "json-on-stream": httpx.Response(200, json={"error": error}),
        "http": httpx.Response(504, json={"error": {**error, "status": "DEADLINE_EXCEEDED"}}),
    }[shape]
    bodies = wire(p, response)
    with pytest.raises(GeminiError) as caught:
        if shape == "blocking":
            p.chat_completion([user("private transcript")])
        else:
            list(p.chat_completion_stream([user("private transcript")]))
    text, meta = history_row(caught.value, "gemini")
    assert "gateway_timeout" in text and "Deadline expired" in text
    if shape == "http":
        assert "504" in text and "DEADLINE_EXCEEDED" in text
    for secret in ("private-key", "secret-id", "private transcript", "example.invalid", "key=secret"):
        assert secret not in str(caught.value) + text + str(meta)
    assert len(bodies) == 1 and not p._completed


def test_stream_rejection_rebuilds_once_with_audio_and_publishes_successor(caplog):
    _, rows = send()
    p = provider()
    turn, messages = begin(p, rows, "conversation")
    messages[-1]["_gemini_audio"] = True
    p.microphone = {"type": "audio", "data": "fake-wave"}
    def rebuild():
        return budget.fit(messages, chat="chat", live=messages[-1], limit=turn.fresh_limit,
                          fresh=True), {}
    p.begin_chat(turn, messages, messages[-1], messages, rebuild=rebuild)
    error = {"code": "not_found", "message": "Previous interaction turn-0 expired"}
    bodies = wire(p, sse({"event_type": "error", "error": error}), reply("recovered"))
    events = list(p.chat_completion_stream(messages[-1:]))
    assert [e["type"] for e in events] == ["thinking", "content", "done"]
    assert "not_found" in caplog.text and "turn-0" not in caplog.text
    assert len(bodies) == 2 and bodies[0]["previous_interaction_id"] == "turn-0"
    assert "previous_interaction_id" not in bodies[1] and len(bodies[1]["input"]) == 3
    assert json.dumps(bodies[1]).count("fake-wave") == 1
    assert not budget.meter("chat", 0)["stored"]
    finish(p, turn, rows + [user("caption"), assistant()])
    assert send(rows + [user("caption"), assistant()])[0]["previous_interaction_id"] == "recovered"


@pytest.mark.parametrize("first", [
    {"event_type": "step.delta", "delta": {"type": "text", "text": "partial"}},
    {"event_type": "step.start", "step": call("pending")},
    {"event_type": "step.delta", "delta": {"type": "thought_summary", "content": {"text": "partial"}}},
])
def test_stream_rejection_after_output_never_replays(first):
    _, rows = send()
    p = provider()
    turn, messages = begin(p, rows)
    p.begin_chat(turn, messages, messages[-1], messages, rebuild=lambda: pytest.fail("replay"))
    error = {"code": "invalid_request", "message": "Previous interaction not found"}
    bodies = wire(p, sse(first, {"event_type": "error", "error": error}))
    with pytest.raises(GeminiError, match="invalid_request"):
        list(p.chat_completion_stream(messages))
    assert len(bodies) == 1 and not sessions._saved


@pytest.mark.parametrize("code,message", [
    ("gateway_timeout", "Deadline expired before operation could complete."),
    ("invalid_request", "The previous_interaction_id field conflicts with another option."),
    ("permission_denied", "Previous interaction not found or inaccessible."),
    ("resource_exhausted", "Input token count exceeded the project's per-minute quota."),
    ("not_found", "Interaction model not found."),
    ("invalid_request", "Input token count exceeded the project quota."),
])
def test_explicit_sse_error_never_replays_ambiguous_failure(code, message):
    _, rows = send()
    p = provider()
    turn, messages = begin(p, rows)
    p.begin_chat(turn, messages, messages[-1], messages, rebuild=lambda: pytest.fail("replay"))
    event = json.dumps({"code": code, "message": message})
    bodies = wire(p, httpx.Response(200, text=f"event: error\ndata: {event}\n\n"))
    with pytest.raises(GeminiError) as caught:
        list(p.chat_completion_stream(messages))
    assert code in str(caught.value) and message in str(caught.value)
    assert len(bodies) == 1 and not sessions._saved


def test_nested_error_scrubs_untrusted_details_and_never_dumps_media():
    p = provider(extra_headers={"X-Private": "header-value"})
    data = {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "Bad argument",
                      "details": [{"reason": "BAD_FIELD", "metadata": {"raw": "do-not-show"},
                                   "fieldViolations": [{"description": "Invalid field header-value "
                                                        "Bearer abcdefghijkl\n" + "x" * 4096}]}]}}
    wire(p, httpx.Response(400, json=data))
    with pytest.raises(GeminiError) as caught:
        p.chat_completion([user("hello")])
    text = str(caught.value)
    assert all(word in text for word in ("INVALID_ARGUMENT", "Bad argument", "BAD_FIELD", "Invalid field"))
    assert not any(word in text for word in ("header-value", "abcdefgh", "\n", "do-not-show", "xxxx"))


def test_voice_continues_text_and_scopes_ghost():
    _, rows = send()
    p = provider()
    turn, messages = begin(p, rows, "conversation")
    messages[-1]["_gemini_audio"] = True
    p.microphone = {"type": "audio", "data": "test"}
    messages.append(dict(user("time"), _ghost=True, _inject=True))
    bodies = wire(p, reply("spoken"))
    p.chat_completion(messages)
    assert bodies[0]["previous_interaction_id"] == "turn-0"
    assert bodies[0]["input"][0]["content"][-1] == p.microphone
    assert "time" in bodies[0]["system_instruction"] and "time" not in json.dumps(bodies[0]["input"])
    rows += [user("caption"), assistant()]
    finish(p, turn, rows)
    body, _ = send(rows)
    assert body["previous_interaction_id"] == "spoken" and "audio" not in json.dumps(body["input"])


def execute(p, id_, url):
    snapshot = {WATCH: web.execute}
    bound = p.watch_executor(id_, snapshot)
    assert snapshot[WATCH] is web.execute
    return bound[WATCH](WATCH, {"url": url}, None)


@pytest.mark.parametrize("stream", [False, True])
def test_video_in_native_tool_result_then_followup(stream):
    p = provider()
    turn, messages = begin(p, [])
    bodies = wire(p, reply("tools", call("one"), call("two", CANONICAL)), reply("done"))
    def run():
        if stream:
            return list(p.chat_completion_stream(messages, TOOLS))[-1]["response"]
        return p.chat_completion(messages, TOOLS)
    calls = run().get_tool_calls_as_dicts()
    messages.append({"role": "assistant", "content": "", "tool_calls": calls})
    for tc in calls:
        receipt, success = execute(p, tc["id"], URL)
        assert success
        messages.append(p.format_tool_result(tc["id"], WATCH, receipt))
    assert run().content == "OK"
    results = bodies[1]["input"]
    assert [r["call_id"] for r in results] == ["one", "two"]
    assert bodies[1]["previous_interaction_id"] == "tools"
    assert results[0]["result"][-1] == {"type": "video", "uri": CANONICAL}
    assert len(results[1]["result"]) == 1
    rows = messages[1:] + [assistant()]
    finish(p, turn, rows)
    assert not budget.meter("chat", 0)["stored"]
    follow, _ = send(rows)
    assert budget.meter("chat", 0)["stored"]
    assert follow["previous_interaction_id"] == "done" and CANONICAL not in json.dumps(follow)


@pytest.mark.parametrize("url", ["https://youtube.com.fake/watch?v=jNQXAC9IVRw", "file:///etc/passwd",
                                "https://youtube.com@127.0.0.1/watch?v=jNQXAC9IVRw", "junk " + URL,
                                URL + " " + URL, "https://youtu.be/short", None])
def test_reject_invalid_tool_urls(url):
    p = provider()
    p._pending = {"one": WATCH}
    assert not execute(p, "one", url)[1] and not p._videos


def test_shared_limits_disabled_and_unbound_calls():
    p = provider(youtube_max_urls=1)
    row = user(URL)
    p.attach_videos(row, URL, URL)
    assert row["_gemini_videos"] == ["jNQXAC9IVRw"]
    p._pending = {"one": WATCH}
    assert not execute(p, "one", "https://youtu.be/abcdefghijk")[1]
    assert not execute(p, "bogus", URL)[1]
    assert not web.execute(WATCH, {"url": URL}, None)[1]
    off = provider(youtube_enabled=False)
    off._pending = {"one": WATCH}
    assert not execute(off, "one", URL)[1]
    assert filter_video_tool(None, TOOLS) == filter_video_tool(off, TOOLS) == []
    assert "tools" not in off._request([row], TOOLS, {}, False)


def test_rejected_tool_result_does_not_retry():
    p = provider()
    bodies = wire(p, reply("tool", call("one")), httpx.Response(404, text="previous interaction not found"))
    p.chat_completion([user("watch")], TOOLS)
    receipt, _ = execute(p, "one", URL)
    with pytest.raises(GeminiError, match="not retried"):
        p.chat_completion([p.format_tool_result("one", WATCH, receipt)], TOOLS)
    assert len(bodies) == 2 and not p._previous and not p._videos


SIG = {"google": {"thought_signature": "EtICCs8CAWkUfROJ"}}


def test_to_dict_carries_extra_content_only_when_set():
    assert ToolCall("c", "f", "{}", SIG).to_dict()["extra_content"] == SIG
    assert "extra_content" not in ToolCall("c", "f", "{}").to_dict()


def _history(first_extra=None):
    tc = [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}},
          {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Rome"}'}}]
    if first_extra:
        tc[0]["extra_content"] = first_extra
    return [{"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": tc},
            {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "18C"},
            {"role": "tool", "tool_call_id": "call_2", "name": "get_weather", "content": "18C"}]


def test_other_providers_never_send_extra_content():
    p = OpenAICompatProvider({"provider": "openai", "base_url": "http://localhost:1234/v1",
                              "api_key": "k", "model": "qwen3-32b"})
    calls = p._sanitize_messages(_history(SIG))[1]["tool_calls"]
    assert all("extra_content" not in c for c in calls)


@pytest.mark.parametrize("allowed,private,attached", [(True, False, True), (False, False, False), (True, True, False)])
def test_agent_loop_checks_toolset_and_privacy(allowed, private, attached):
    from core.chat.chat_tool_calling import ToolCallingEngine
    from core.chat.function_manager import FunctionManager, scope_private

    p = provider()
    engine = ToolCallingEngine(FunctionManager())
    bodies = wire(p, reply("tools", call("native")), reply("done"))
    messages = [user("watch")]
    response = p.chat_completion(messages, TOOLS)
    calls = response.get_tool_calls_as_dicts()
    messages.append({"role": "assistant", "tool_calls": calls, "content": ""})
    token = scope_private.set(private)
    try:
        engine.execute_tool_calls(calls, messages, None, p, allowed_tools={WATCH} if allowed else set())
    finally:
        scope_private.reset(token)
    p.chat_completion(messages, TOOLS)
    parts = bodies[-1]["input"][0]["result"]
    assert any(x["type"] == "video" for x in parts) is attached


def test_pasted_video_and_tool_are_one_budget():
    p = provider(youtube_max_urls=2)
    first = user(URL)
    p.attach_videos(first, URL, URL)
    p._pending = {"again": WATCH, "other": WATCH}
    assert execute(p, "again", CANONICAL)[1] and not p._videos
    assert execute(p, "other", "https://www.youtube.com/shorts/abcdefghijk")[1]
    assert p._videos == {"other": "abcdefghijk"}


def test_parallel_argument_deltas_and_thoughts_are_separate():
    p = provider()
    events = [{"event_type": "step.start", "index": i, "step": call(str(i))} for i in range(2)]
    for i, part in [(0, '{"url":'), (1, '{"url":"b"}'), (0, '"a"}')]:
        events.append({"event_type": "step.delta", "index": i,
                       "delta": {"type": "arguments_delta", "arguments": part}})
    events.append({"event_type": "step.delta", "index": 2,
                   "delta": {"type": "thought_summary", "content": {"text": "plan"}}})
    events.append({"event_type": "interaction.completed",
                   "interaction": {"id": "test", "status": "requires_action"}})
    result = list(p._consume(events, False))[-1]["response"]
    assert [json.loads(c.arguments)["url"] for c in result.tool_calls] == ["a", "b"]
    assert result.content is None and result.thinking == "plan"


def test_autonomous_turn_cannot_seed():
    _, rows = send(source="cadence")
    assert not sessions._saved
    _, rows = send(rows)
    body, _ = send(rows, "agent")
    assert body["previous_interaction_id"] == "turn-2"


def test_local_stub_does_not_break_continuation_but_actual_edit_does():

    old = [user("query"), {"role": "tool", "content": "original"}, assistant()]
    fitted = [old[0], {"role": "tool", "content": "stub", "_stub": True}, old[2]]
    p = provider()
    turn = sessions.ChatTurn("chat", p, p.model, {}, TOOLS, None)
    live = user("new")
    p.begin_chat(turn, fitted + [live], live, old + [live])
    wire(p, reply("after-stub"))
    p.chat_completion(fitted + [live])
    finish(p, turn, old + [live, assistant()])
    body, rows = send(old + [live, assistant()])
    assert body["previous_interaction_id"] == "after-stub"
    rows[1] = dict(rows[1], content="different")
    assert "previous_interaction_id" not in send(rows)[0]


def test_filtered_link_or_retrieved_document_never_revived():
    _, rows = send()
    p = provider()
    turn = sessions.ChatTurn("chat", p, p.model, {}, TOOLS, None)
    live = user("redacted")
    p.attach_videos(live, URL, "redacted")
    assert "_gemini_videos" not in live
    messages = rows + [dict(user("document"), _inject=True), live]
    p.begin_chat(turn, messages, live, messages)
    body = p._request(messages, None, {}, False)
    assert "previous_interaction_id" not in body and CANONICAL not in json.dumps(body)
    assert not turn.enabled


HEARTBEAT_TOOLS = [{"type": "function", "function": {"name": "clock", "parameters": {"type": "object"}}}]
CHAT_SETTINGS = {"prompt": "test", "persona": "one", "toolset": "web", "memory_scope": "one"}


def heartbeat(monkeypatch, rows, *responses, share=True, overrides=None):
    """Run the real blocking loop. Keep the named chat separate from the active chat."""
    from core.continuity.execution_context import ExecutionContext
    from unittest.mock import MagicMock
    p = provider()
    bodies = wire(p, *responses)
    manager = MagicMock()

    def read(target, context_limit):
        assert target == "chat" and context_limit == 0
        return list(rows)
    manager.read_chat_messages.side_effect = read
    engine = MagicMock()
    engine.call_llm_with_metrics.side_effect = lambda provider, messages, params, tools: provider.chat_completion(
        messages, tools, params)
    engine.extract_function_call_from_text.return_value = None

    def execute(calls, messages, _, provider, **kwargs):
        assert kwargs["allowed_tools"] == {"clock"}
        assert calls[0]["function"]["name"] == "clock"
        messages.append(provider.format_tool_result(calls[0]["id"], "clock", "12:34"))
        return 1, []

    engine.execute_tool_calls.side_effect = execute
    monkeypatch.setattr(ExecutionContext, "_build_prompt", lambda self: "heartbeat instructions")
    monkeypatch.setattr(ExecutionContext, "_resolve_tools", lambda self: HEARTBEAT_TOOLS)
    monkeypatch.setattr(ExecutionContext, "_resolve_provider", lambda self: ("gemini", p, ""))
    monkeypatch.setattr(ExecutionContext, "_build_scopes", lambda self: {})
    monkeypatch.setattr(ExecutionContext, "_build_gen_params", lambda self: {"max_tokens": 200})
    monkeypatch.setattr(ExecutionContext, "_ghost_row", lambda self, text: None)
    task = dict(prompt="test", chat_target="chat", memory_scope="one", toolset="tick")
    task.update(overrides or {})
    ctx = ExecutionContext(MagicMock(), engine, task, session_manager=manager)
    ctx._prompt_privacy_required = False
    if share:
        ctx.share_heartbeat(CHAT_SETTINGS, "one")
    ctx.run("tick", history_messages=list(rows))
    return ctx, bodies


def test_heartbeat_native_tools_and_back_to_chat(monkeypatch):
    _, rows = send(settings=CHAT_SETTINGS)
    clock = {"type": "function_call", "id": "c", "name": "clock", "arguments": {}}
    ctx, bodies = heartbeat(monkeypatch, rows, reply("needs-tool", clock), reply("after-tool"))
    assert not sessions._saved  # awaiting durable append
    assert bodies[0]["previous_interaction_id"] == "turn-0"
    assert bodies[0]["input"] == [{"type": "user_input", "content": [{"type": "text", "text": "tick"}]}]
    assert bodies[0]["system_instruction"] == "heartbeat instructions"
    assert [t["name"] for t in bodies[0]["tools"]] == ["clock"]
    assert bodies[1]["previous_interaction_id"] == "needs-tool"
    assert [t["call_id"] for t in bodies[1]["input"]] == ["c"]
    rows.extend(ctx.new_messages)
    ctx.commit_heartbeat()
    ctx.session_manager.get_messages_for_llm.assert_not_called()
    assert budget.meter("chat", 0)["tool_delta"] == {"added": 1, "removed": 1}
    ctx, bodies = heartbeat(monkeypatch, rows, reply("second-tick"))
    assert bodies[0]["previous_interaction_id"] == "after-tool"
    assert len(bodies[0]["input"]) == 1
    rows.extend(ctx.new_messages)
    ctx.commit_heartbeat()
    assert not budget.meter("chat", 0)["tool_delta"]
    body, _ = send(rows, settings=CHAT_SETTINGS)
    assert body["previous_interaction_id"] == "second-tick"
    assert [t["name"] for t in body["tools"]] == [WATCH]
    assert len(body["input"]) == 1 and "12:34" not in json.dumps(body)


@pytest.mark.parametrize("reason", ["expired", "rollover", "first"])
def test_heartbeat_rebuilds_once_then_chat_continues(monkeypatch, reason):
    rows = []
    responses = [reply("fresh")]
    if reason != "first":
        _, rows = send(settings=CHAT_SETTINGS)
    if reason == "expired":
        responses.insert(0, httpx.Response(404, text="Previous interaction not found"))
    if reason == "rollover":
        next(iter(sessions._saved.values())).used = 262139
    ctx, bodies = heartbeat(monkeypatch, rows, *responses)
    assert len(bodies) == len(responses)
    assert "previous_interaction_id" not in bodies[-1]
    assert len(bodies[-1]["input"]) == len(rows) + 1
    rows.extend(ctx.new_messages)
    ctx.commit_heartbeat()
    assert not budget.meter("chat", 0)["stored"]
    assert send(rows, settings=CHAT_SETTINGS)[0]["previous_interaction_id"] == "fresh"


@pytest.mark.parametrize("mode", ["cancelled", "degraded", "missing-append", "edited", "chat-tools-changed"])
def test_heartbeat_does_not_publish_invalid_successors(monkeypatch, mode):
    _, rows = send(settings=CHAT_SETTINGS)
    ctx, _ = heartbeat(monkeypatch, rows, reply("tick"))
    if mode != "missing-append":
        rows.extend(ctx.new_messages)
    ctx.cancelled = mode == "cancelled"
    if mode == "degraded":
        ctx.degraded_reason = "incomplete"
    if mode == "edited":
        rows[0] = user("edited")
    ctx.commit_heartbeat()
    opts = {"tools": []} if mode == "chat-tools-changed" else {}
    assert "previous_interaction_id" not in send(rows, settings=CHAT_SETTINGS, **opts)[0]


@pytest.mark.parametrize("overrides", [None, {"prompt": "different"}, {"context_limit": 4096},
                                       {"privacy_required": True}, {"memory_scope": "elsewhere"}])
def test_other_tasks_cannot_borrow_chat_id(monkeypatch, overrides):
    from core.chat import function_manager
    monkeypatch.setattr(function_manager, "scope_setting_keys", lambda: ["memory_scope"])
    _, rows = send(settings=CHAT_SETTINGS)
    ctx, bodies = heartbeat(monkeypatch, rows, reply("separate"), share=overrides is not None,
                            overrides=overrides)
    assert "previous_interaction_id" not in bodies[0]
    rows.extend(ctx.new_messages)
    ctx.commit_heartbeat()
    assert next(iter(sessions._saved.values())).interaction == "turn-0"
