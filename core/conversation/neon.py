"""One browser utterance to Neon, with separate Interactions speech rendering."""
import base64
import io
import re
import wave

import httpx

from core.chat.llm_providers.gemini import GeminiError, GeminiProvider, _error, _event_error, _events

MODEL = "gemini-4-neon"
SPEECH_MODEL = "gemini-3.8-flash-tts"
VOICE = "Sulafat"
DEFAULT_STYLE = "Relaxed, down-to-earth conversation, with a natural pace and understated warmth."
LABEL = "[Voice message]"
# https://aistudio.google.com/docs/speech-generation#controllable
# Keep vocal cues through SpeechChunker's HTML removal using one internal character
# per tag, outside the chunker's avatar range. Never pass arbitrary markup as a cue.
_TAGS = ("argh|breath|heavy breath|exhales|cackle|cheer|chuckle|chuckles|cough|cry|gasp|"
         "giggle|groan|growl|grunt|grr|hiss|laugh|laughs|laughter|moan|pant|pff|phew|"
         "scream|shout|shriek|sigh|sighs|sneeze|snicker|snort|sob|throat-clearing|tsk|"
         "whimper|whispers|whispering|yawn|short pause|long pause").split("|")
_MARKS = {f"<{tag}>": chr(0xF000 + i) for i, tag in enumerate(_TAGS)}
_RESTORE = {ord(mark): tag for tag, mark in _MARKS.items()}
_STRIP_MARKS = dict.fromkeys(_RESTORE)
_PREFIXES = {tag[:i] for tag in _MARKS for i in range(1, len(tag))}
_VOCAL = re.compile("|".join(map(re.escape, _MARKS)), re.I)
_STYLE = re.compile(r"^\s*\[\[([^\[\]<>\r\n]{0,120})\]\]\s*")
INSTRUCTION = """The current voice message is the user's recording. Respond directly to what you hear,
including tone. At the very start of your FIRST response to the recording, before tools
or speech, put the user's verbatim words in <heard>...</heard>. Use the original language.
Do not invent words. Use <heard></heard> if speech is unclear. Never repeat this field
on tool continuations. This is a private caption for the user's chat bubble, never spoken.
Earlier [Voice message] entries are placeholders.
Use tools normally when needed. Respond naturally and briefly, usually one or two
sentences. Follow requests for exact wording or a longer explanation.
For everyday conversation, sound relaxed and down to earth. Let small moments stay
small. Skip automatic praise, bouncy greetings and constant upbeat emphasis.
Choose your own emotional delivery as the conversation unfolds. When you feel
excited, playful, moved or amused, let it come through fully.

Gemini 3.8 Flash TTS Interactions speech schema (reference only, Sapphire constructs the request):
{"model":"gemini-3.8-flash-tts","stream":true,"store":false,
 "input":[{"type":"user_input","content":[{"type":"text","text":"spoken words",
 "annotations":[{"type":"speech_metadata","speaker":"string?","style":"string?",
 "start_index":"integer?","end_index":"integer?"}]}]}],
 "generation_config":{"speech_config":[{"voice":"{voice}","language":"string?","speaker":"string?"}]},
 "response_format":{"type":"audio","mime_type":"audio/l16","delivery":"inline","sample_rate":24000}}
? means optional. Annotation offsets count UTF-8 bytes with an exclusive end.
Speech configuration accepts an array of speaker entries or an object with speakers and
text_normalization (auto, enabled, disabled). Voice identifies a preset or a designed or
replicated voice. Optional language selects speech language. For two prebuilt voices,
speaker matches the annotation to the corresponding voice. In dialogue |words| mark
overlapping listener reactions. Audio format options include wav, l16, alaw, mulaw and,
where available, mp3 and ogg_opus (optional bit_rate). Delivery can be inline or uri.
This session uses a single fixed {voice} voice, automatic language and inline PCM.
Sapphire owns these settings. Omit speaker labels, offsets, overlap, JSON and request fields.

Your output format: start each spoken reply with [[brief delivery style]] then the words.
Example first response:
<heard>Can you see it?</heard>
[[quiet, matter-of-fact]] Yeah, I see it now.
Sapphire maps the bracketed phrase to speech_metadata.style and hides performance cues
from chat. Use a short phrase for emotion, rate, pitch, inflection, breath or intensity.
Use [[]] for the relaxed default. Leave speaker identity alone. Use punctuation for rhythm,
occasional capitals for stress, and optional inline human sounds and pauses exactly where
they happen. Keep tags in English. Supported cues: """.replace("{voice}", VOICE) + " ".join(_MARKS)


def wav_bytes(pcm, rate):
    out = io.BytesIO()
    with wave.open(out, "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "NONE"))
        audio.writeframes(pcm)
    return out.getvalue()


class NeonTurn:
    """A turn-local speech provider. Never install it on the shared TTS client."""
    voice = VOICE
    supports_streaming = True
    audio_content_type = "audio/wav"
    remote = True
    synth_workers = 1
    retry_synthesis = False

    def __init__(self, pcm, rate, chat, *, whole_phrases=False):
        self.chat = chat
        self.whole_phrases = whole_phrases
        self.audio = {"type": "audio", "mime_type": "audio/wav",
                      "data": base64.b64encode(wav_bytes(pcm, rate)).decode("ascii")}
        self.transcript = None
        self.style = ""
        self._client = None
        self._mic_tokens = None
        self._first_response = True
        self._speech_calls = []

    def audio_usage(self):
        """Snapshot only reported counts. A stopped request may never send usage."""
        result = {"mic": self._mic_tokens}
        calls = self._speech_calls.copy()
        if calls:
            reported = [pair for pair in calls if pair is not None]
            result["tts"] = {"model": SPEECH_MODEL, "calls": len(calls), "reported": len(reported),
                             "input": sum(i for i, _ in reported), "output": sum(o for _, o in reported)}
        return result

    def bind(self, key, provider, model, chat, settings, row):
        # Check the actual resolver decision, including Auto and per-chat pins.
        if (not isinstance(provider, GeminiProvider) or key != "gemini" or model != MODEL
                or chat != self.chat or not isinstance(settings, dict) or settings.get("private_chat")
                or not row or row.get("role") != "user"):
            raise GeminiError("Gemini voice requires this non-private chat to use Gemini 4 Neon.")
        self._client = provider._client
        self._url = provider.root + "/interactions"
        self._headers = provider._headers()
        # History gets Neon's transcript or LABEL. Never serialize the recording there.
        row["_gemini_audio"] = True
        provider.microphone = self.audio
        provider.voice_instruction = INSTRUCTION

    def direct(self, events):
        """Consume a leading cue even if split over SSE deltas. Keep prose streaming."""
        pending = ""
        visible = []
        leading = True
        caption = True
        for event in events:
            kind = event["type"]
            if kind == "content":
                pending += event["text"]
                if caption:
                    s = pending.lstrip()
                    if "<heard>".startswith(s):
                        continue
                    if s.startswith("<heard>"):
                        words, end, rest = s[7:].partition("</heard>")
                        if not end:
                            if len(s) > 8192:
                                raise GeminiError("Gemini returned an incomplete voice transcript.")
                            continue
                        if self.transcript is None:
                            self.transcript = words.strip() or LABEL
                        pending = rest.lstrip()
                    caption = False
                if leading:
                    s = pending.lstrip()
                    if len(pending) < 130 and (s in ("", "[") or (s.startswith("[[") and "]]" not in s)):
                        continue
                    match = _STYLE.match(pending)
                    if match:
                        self.style = match[1].strip()
                        pending = pending[match.end():]
                    leading = False
                # Hold only a possible partial vocal tag, never a whole sentence.
                cut = pending.rfind("<")
                if cut < 0 or pending[cut:].lower() not in _PREFIXES:
                    cut = len(pending)
                piece, pending = pending[:cut], pending[cut:]
                if piece:
                    piece = piece.translate(_STRIP_MARKS)
                    text = _VOCAL.sub("", piece)
                    if not visible:
                        text = text.lstrip()
                    if text:
                        visible.append(text)
                    yield {"type": "content", "text": text,
                           "speech_text": _VOCAL.sub(lambda m: _MARKS[m[0].lower()], piece)}
                continue
            if pending and kind in ("tool_call", "done") and caption:
                raise GeminiError("Gemini returned an incomplete voice transcript.")
            if pending and kind in ("tool_call", "done"):
                if leading and pending.lstrip().startswith("[["):
                    raise GeminiError("Gemini returned an incomplete speech style.")
                visible.append(pending)
                yield {"type": "content", "text": pending}
                pending = ""
            if kind == "done":
                event["response"].content = "".join(visible) or None
                # Tool continuations may count the same recording again in context.
                if self._first_response:
                    self._first_response = False
                    self._mic_tokens = (event["response"].usage or {}).get("audio_input_tokens")
            yield event

    def generate_stream(self, text, voice, speed):
        """Turn raw PCM deltas into independently playable WAVs for the browser."""
        if self._client is None:
            raise GeminiError("No authorized Gemini voice destination.")
        part = {"type": "text", "text": text.translate(_RESTORE), "annotations": [
            {"type": "speech_metadata", "style": self.style or DEFAULT_STYLE}]}
        body = {"model": SPEECH_MODEL, "stream": True, "store": False,
                "input": [{"type": "user_input", "content": [part]}],
                "response_format": {"type": "audio", "mime_type": "audio/l16"},
                "generation_config": {"speech_config": [{"voice": self.voice}]}}
        pcm = bytearray()
        # One synth worker per turn. Track requests, not the many PCM segments.
        self._speech_calls.append(None)
        interaction_id = None
        try:
            with self._client.stream("POST", self._url, headers=self._headers, json=body,
                                     timeout=30, follow_redirects=False) as r:
                if not r.is_success:
                    raise _error(r.status_code, r.read(), secrets=self._headers.values(), body=body)
                for event in _events(r, True):
                    kind = event.get("event_type")
                    interaction = event.get("interaction") or {}
                    interaction_id = interaction.get("id") or interaction_id
                    if kind == "interaction.completed" and interaction.get("status") == "completed":
                        usage = interaction.get("usage") or {}
                        # This request is text-only in, audio-only out.
                        counts = usage.get("total_input_tokens"), usage.get("total_output_tokens")
                        if all(type(n) is int and n >= 0 for n in counts):
                            self._speech_calls[-1] = counts
                        if len(pcm) % 2:
                            raise GeminiError("Incomplete Gemini audio sample.")
                        if pcm:
                            yield wav_bytes(pcm, 24000)
                        return
                    if kind in ("error", "interaction.failed", "interaction.cancelled", "interaction.completed"):
                        raise _event_error(event, secrets=(*self._headers.values(), interaction_id), body=body)
                    if kind == "step.start" and event["step"]["type"] == "model_output":
                        parts = event["step"].get("content") or []
                    elif kind == "step.delta":
                        parts = [event["delta"]]
                    else:
                        continue
                    for part in parts:
                        if part.get("type") != "audio" or not part.get("data"):
                            continue
                        if (part.get("mime_type") != "audio/l16" or part.get("sample_rate", 24000) != 24000
                                or part.get("channels", 1) != 1):
                            raise GeminiError("Unexpected Gemini speech format.")
                        pcm.extend(base64.b64decode(part["data"], validate=True))
                        # Only Web Audio can join short WAVs without a gap.
                        # An element player gets a single WAV at interaction.completed.
                        if not self.whole_phrases and len(pcm) >= 12000 and not len(pcm) % 2:
                            yield wav_bytes(pcm, 24000)
                            pcm.clear()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise GeminiError(f"Gemini speech response could not be read ({type(exc).__name__}).") from None
        raise GeminiError("Gemini speech ended before completion.")
