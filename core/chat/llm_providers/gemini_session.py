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


_lock = threading.Lock()
_saved = {}


def forget(chat):
    _take(acting.key(chat, 'Gemini chat continuation'))


def _take(key):
    with _lock:
        return _saved.pop(key, None)


class ChatTurn:
    """Check out once. Only a completed, persisted reply can put an ID back."""

    def __init__(self, chat, provider, model, settings, tools, source, eligible=True,
                 max_tokens=None):
        self.chat = chat
        self.key = acting.key(chat, 'Gemini chat continuation')
        previous = _take(self.key)
        self.previous = None
        self.enabled = False
        self.output_limit = None
        self.fresh_limit = self.rollover = 0
        multiplier = context_multiplier(provider.config)
        if (not eligible or not chat or settings.get('private_chat') or
                token_perms.caller_id() is not None or
                (not previous and not idle.is_person(source)) or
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
        self.scope = fingerprint([
            provider.config.get('connection_key'), provider.root, provider.api_key,
            provider.config.get('extra_headers'), model, settings, tools,
            provider.config.get('youtube_enabled'), provider.config.get('youtube_max_urls'),
            configured, multiplier,
        ])
        if previous and previous.scope == self.scope:
            self.previous = previous
        elif previous:
            logger.info("Gemini rebuilding chat context: scope changed")
            if not idle.is_person(source):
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
        projected_input = previous.used + incoming + max(0, self.instructions - previous.instructions)
        projected = projected_input + self.reserve
        if projected >= self.rollover:
            logger.info("Gemini rebuilding chat context: projected=%d threshold=%d",
                        projected, self.rollover)
            return None
        if projected_input + self.requested > self.rollover:
            self.output_limit = self.rollover - projected_input
        logger.info("Gemini stored context: used=%d projected=%d threshold=%d",
                    previous.used, projected, self.rollover)
        budget.record_stored(self.chat, projected_input, self.rollover, estimated=True)
        return previous.interaction, delta

    def save(self, interaction, session, used, *, resumed):
        if not self.enabled or not interaction or type(used) is not int or used <= 0:
            return
        if resumed:
            budget.record_stored(self.chat, used, self.rollover)
        try:
            rows = session.get_messages_for_llm(context_limit=0)
            if (len(rows) <= self.length or fingerprint(rows[:self.length]) != self.digest
                    or rows[self.length].get('role') != 'user'
                    or rows[-1].get('role') != 'assistant'):
                return
            saved = _Saved(interaction, self.scope, fingerprint(rows), len(rows),
                           used, self.instructions)
            with _lock:
                _saved[self.key] = saved
        except Exception as exc:
            logger.warning("Gemini continuation unavailable after reply (%s)", type(exc).__name__)
