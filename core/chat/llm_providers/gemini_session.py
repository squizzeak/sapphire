"""Process-local Gemini continuation IDs. Local history is the recovery source."""
import hashlib
import json
import logging
import math
import threading
from dataclasses import dataclass

import config
from core import acting, idle, token_perms
from core.chat import budget
from .gemini import context_multiplier

logger = logging.getLogger(__name__)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).digest()


@dataclass(repr=False)
class _Saved:
    interaction: str
    scope: bytes
    history: bytes
    rows: int
    used: int
    instructions: int
    chat_tools: bytes | None
    tool_names: frozenset
    schema: int


_lock = threading.Lock()
_saved = {}


def forget(chat):
    _take(acting.key(chat, 'Gemini chat continuation'))


def _take(key):
    with _lock:
        return _saved.pop(key, None)


def can_share_heartbeat(settings, task, persona):
    """Only a personal heartbeat already authorized to read this named chat."""
    from core.chat.function_manager import scope_setting_keys
    if (not task.get('chat_target') or not settings or settings.get('private_chat')
            or task.get('privacy_required') or task.get('chat_private')
            or token_perms.caller_id() is not None
            or (persona or None) != (settings.get('persona') or None)
            or task.get('prompt') != settings.get('prompt')
            or task.get('context_limit') not in (None, 0, budget._limit())):
        return False
    # A different toolset can disable tools. Never bridge to another
    # person's memory, contacts or plugin data through a scoped override.
    return all(task.get(k) in (None, '', 'none', settings.get(k))
               for k in scope_setting_keys())


class ChatTurn:
    """Check out once. Only a completed, persisted reply can put an ID back."""

    def __init__(self, chat, provider, model, settings, tools, source, eligible=True,
                 max_tokens=None, *, heartbeat=False):
        self.chat = chat
        self.key = acting.key(chat, 'Gemini chat continuation')
        previous = _take(self.key)
        self.previous = None
        self.enabled = False
        self.output_limit = None
        self.tool_delta = None
        self.fresh_limit = self.rollover = 0
        multiplier = context_multiplier(provider.config)
        can_start = heartbeat or idle.is_person(source)
        if (not eligible or not chat or settings.get('private_chat') or
                token_perms.caller_id() is not None or
                (not previous and not can_start) or
                type(multiplier) not in (int, float) or not 1 <= multiplier < math.inf):
            return
        configured = budget._limit()
        self.fresh_limit, self.rollover = budget.stored_limits(
            configured, provider.model_window(model), multiplier)
        if not self.rollover:
            return
        self.provider = provider
        requested = max_tokens if type(max_tokens) is int and max_tokens > 0 else 8192
        self.reserve = min(requested, max(budget.REPLY_FLOOR, self.rollover // 4))
        self.requested = requested
        # The heartbeat has its own executable tools, never the chat's
        # authority. Preserve the chat fence across any number of heartbeats.
        self.chat_tools = None if heartbeat else fingerprint(tools or [])
        self.tool_names = frozenset(t["function"]["name"] for t in tools or [] if "function" in t)
        self.schema = budget.tools_tokens(tools)
        self.scope = fingerprint([
            provider.config.get('connection_key'), provider.root, provider.api_key,
            provider.config.get('extra_headers'), model, settings,
            provider.config.get('youtube_enabled'), provider.config.get('youtube_max_urls'),
            configured, multiplier,
        ])
        if (previous and previous.scope == self.scope and
                (heartbeat or previous.chat_tools is None or previous.chat_tools == self.chat_tools)):
            self.previous = previous
            if heartbeat:
                self.chat_tools = previous.chat_tools
        elif previous:
            logger.info("Gemini rebuilding chat context: scope changed")
            if not can_start:
                return
        self.enabled = True

    def resume(self, messages, live, original):
        if not self.enabled:
            return None
        at = next((i for i, row in enumerate(original) if row is live), None)
        if at is None or (at and original[at - 1].get('_inject')):
            # Retrieved documents and ephemeral media cannot enter saved state.
            self.enabled = False
            return None
        # Check the canonical local transcript, never a budgeter's changing
        # projection. Only hashes and counts survive the turn.
        local = [m for m in original[:at] if m.get('role') != 'system']
        # The optional turn cap in ConversationHistory drops the oldest
        # exchange when this reply lands. Compare the surviving rows on save,
        # but still validate the entire pre-turn view against the saved ID.
        limit = getattr(config, "LLM_MAX_HISTORY", 0)
        retained = local
        if limit:
            turns = [i for i, row in enumerate(local) if budget._is_person(row)]
            if len(turns) >= limit // 2:
                retained = local[turns[1]:] if len(turns) > 1 else []
        self.length = len(retained)
        self.digest = fingerprint(retained)
        self.instructions = budget.estimate_messages(
            [m for m in messages if m.get('role') == 'system' or m.get('_ghost')], self.provider)
        previous = self.previous
        if not previous:
            return None
        extra = local[previous.rows:]
        if (previous.history != fingerprint(local[:previous.rows]) or
                (extra and (extra[0].get('role') != 'user' or extra[-1].get('role') != 'assistant'))):
            logger.info("Gemini rebuilding chat context: transcript changed")
            return None
        # Include an intervening background exchange once, as ordinary history.
        delta = extra + original[at:]
        incoming = budget.estimate_messages(delta, self.provider)
        if self.provider.microphone:
            # 16 kHz mono 16-bit PCM, base64 encoded. Estimate audio separately
            # because the transcript contains only a microphone marker.
            incoming += math.ceil(len(self.provider.microphone.get('data', '')) * 3 / 4 / 32000 * 32)
        projected_input = (previous.used + incoming + max(0, self.instructions - previous.instructions)
                           + max(0, self.schema - previous.schema))
        projected = projected_input + self.reserve
        if projected >= self.rollover:
            logger.info("Gemini rebuilding chat context: projected=%d threshold=%d",
                        projected, self.rollover)
            return None
        if projected_input + self.requested > self.rollover:
            self.output_limit = self.rollover - projected_input
        logger.info("Gemini stored context: used=%d projected=%d threshold=%d",
                    previous.used, projected, self.rollover)
        if previous.tool_names != self.tool_names:
            self.tool_delta = dict(added=len(self.tool_names - previous.tool_names),
                                   removed=len(previous.tool_names - self.tool_names))
        budget.record_stored(self.chat, projected_input, self.rollover, estimated=True,
                             tool_delta=self.tool_delta)
        return previous.interaction, delta

    def continuation_fit(self, messages, live, tail, params):
        """The server holds the prefix. Send only this turn and its settings."""
        start = next((i for i, row in enumerate(messages) if row is live), 0)
        current = [m for m in messages[:start] if m.get('role') == 'system']
        current.extend(messages[start:])
        if self.output_limit:
            params = {**params, 'max_tokens': self.output_limit}
        return budget.Fit(budget.with_tail(current, tail), params.get('max_tokens')), params

    def save(self, interaction, read_rows, used, *, resumed):
        if not self.enabled or not interaction or type(used) is not int or used <= 0:
            return
        if resumed:
            budget.record_stored(self.chat, used, self.rollover, tool_delta=self.tool_delta)
        try:
            rows = read_rows()
            if (len(rows) <= self.length or fingerprint(rows[:self.length]) != self.digest
                    or rows[self.length].get('role') != 'user'
                    or rows[-1].get('role') != 'assistant'):
                return
            saved = _Saved(interaction, self.scope, fingerprint(rows), len(rows),
                           used, self.instructions, self.chat_tools, self.tool_names, self.schema)
            with _lock:
                _saved[self.key] = saved
        except Exception as exc:
            logger.warning("Gemini continuation unavailable after reply (%s)", type(exc).__name__)
