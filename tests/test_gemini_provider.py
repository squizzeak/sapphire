"""Gemini Interactions wire tests. No Google credentials or network needed."""
import json
from types import SimpleNamespace

import httpx
import pytest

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


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    now = SimpleNamespace(seconds=100)
    monkeypatch.setattr(sessions, "time", SimpleNamespace(monotonic=lambda: now.seconds))
    monkeypatch.setattr(sessions, "_saved", {})
    yield now
    for item in sessions._saved.values():
        item.timer.cancel()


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


def test_rolling_window_only_user_activity_renews(clock):
    first, rows = send()
    assert "previous_interaction_id" not in first
    clock.seconds += 1799
    second, rows = send(rows, "voice")
    assert second["previous_interaction_id"] == "turn-0"
    assert second["input"] == [{"type": "user_input", "content": [{"type": "text", "text": "next"}]}]
    assert "current instructions" in second["system_instruction"] and second["tools"]
    clock.seconds += 1799
    tick, rows = send(rows, "cadence")
    assert tick["previous_interaction_id"] == "turn-2"
    clock.seconds += 1
    after, rows = send(rows)
    assert "previous_interaction_id" not in after and len(after["input"]) == 7
    assert send(rows)[0]["previous_interaction_id"] == "turn-6"


@pytest.mark.parametrize("delay", [10, 1799, 1800])
def test_long_chat_keeps_the_same_visible_history_until_idle(monkeypatch, clock, delay):
    import config
    from core.chat import budget
    monkeypatch.setattr(config, "CONTEXT_LIMIT", 5000)
    monkeypatch.setattr(budget, "count_tokens", len)
    budget.forget("chat")
    p = provider()
    history = [m for i in range(24) for m in (user(str(i) + "x" * 240), assistant())]

    def fit(turn, rows):
        live = user("next")
        original = rows + [live]
        result = budget.fit(original, TOOLS, p, "gemini", p.model, 512,
                            chat="chat", live=live, expiry=lambda name: {"after": 1},
                            hold=turn.hold)
        turn.hold = result.history_hold()
        p.begin_chat(turn, result.messages, live, original)
        return result

    first = sessions.ChatTurn("chat", p, p.model, {}, TOOLS, "web")
    initial = fit(first, history)
    assert initial.out_of_view > 0
    wire(p, reply("after-tools"))
    p.chat_completion(initial.messages, TOOLS)
    rows = history + [user("next"), {"role": "assistant", "content": "", "tool_calls": [
        {"id": "t", "function": {"name": "search", "arguments": "{}"}}]},
        {"role": "tool", "name": "search", "tool_call_id": "t", "content": "x" * 300}, assistant()]
    finish(p, first, rows)
    clock.seconds += delay
    budget._sent[budget._k("chat")]["at"] -= delay
    turn = sessions.ChatTurn("chat", p, p.model, {}, TOOLS, "web")
    followup = fit(turn, rows)
    body = p._request(followup.messages, TOOLS, {}, False)
    assert followup.out_of_view == initial.out_of_view
    if delay == 1800:
        assert "previous_interaction_id" not in body
        assert followup.stubbed == 1
    else:
        assert body.get("previous_interaction_id") == "after-tools"
        assert body["input"] == [{"type": "user_input", "content": [{"type": "text", "text": "next"}]}]
    budget.forget("chat")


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
                                    "clear", "regen", "disabled", "tools", "expired"])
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
    if change == "expired":
        saved = next(iter(sessions._saved.values()))
        saved.timer.function()
        saved.timer.cancel()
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


def test_missing_previous_rebuilds_once_without_replaying_tools():
    _, rows = send()
    p = provider()
    _, messages = begin(p, rows)
    bodies = wire(p, httpx.Response(404, text="Previous interaction not found"), reply("new"))
    p.chat_completion(messages)
    assert len(bodies) == 2 and "previous_interaction_id" in bodies[0]
    assert "previous_interaction_id" not in bodies[1] and len(bodies[1]["input"]) == 3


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
    follow, _ = send(rows)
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


def test_autonomous_turn_cannot_start_or_prolong_an_expired_session(clock):
    _, rows = send(source="cadence")
    assert not sessions._saved
    _, rows = send(rows)
    clock.seconds += 1790
    p = provider()
    turn, messages = begin(p, rows, source="agent")
    wire(p, reply("late"))
    p.chat_completion(messages)
    clock.seconds += 11
    finish(p, turn, messages[1:] + [assistant()])
    assert not sessions._saved


def test_existing_stub_can_continue_but_new_expiry_resets():
    old = [user("query"), {"role": "tool", "content": "original"}, assistant()]
    fitted = [old[0], {"role": "tool", "content": "stub", "_stub": True}, old[2]]
    p = provider()
    turn = sessions.ChatTurn("chat", p, p.model, {}, TOOLS, None)
    live = user("new")
    p.begin_chat(turn, fitted + [live], live, old + [live])
    wire(p, reply("after-stub"))
    p.chat_completion(fitted + [live])
    finish(p, turn, old + [live, assistant()])
    body, rows = send(fitted + [live, assistant()])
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
    assert not turn.deadline
