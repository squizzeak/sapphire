"""Short-lived Gemini continuations, scoped to a person's chat in this process."""
import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass

from core import acting, idle, token_perms
from core.chat.budget import HistoryHold

logger = logging.getLogger(__name__)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).digest()


@dataclass(repr=False)
class _Saved:
    interaction: str
    last_person: float
    scope: bytes
    history: bytes
    rows: int
    hold: HistoryHold | None
    timer: threading.Timer


_lock = threading.Lock()
_saved = {}


def forget(chat):
    _take(acting.key(chat, 'Gemini chat continuation'))


def _take(key):
    with _lock:
        previous = _saved.pop(key, None)
    if previous:
        previous.timer.cancel()
    return previous


def _expire(key, timer):
    with _lock:
        if key in _saved and _saved[key].timer is timer:
            del _saved[key]


class ChatTurn:
    """Check out once. Only a completed, persisted reply can put an ID back."""

    def __init__(self, chat, provider, model, settings, tools, source, eligible=True):
        self.key = acting.key(chat, 'Gemini chat continuation')
        previous = _take(self.key)
        self.previous = None
        self.hold = None
        self.deadline = 0
        minutes = provider.config.get('interaction_idle_minutes', 30)
        if (not eligible or not chat or settings.get('private_chat') or
                type(minutes) is not int or not 1 <= minutes <= 1440):
            return
        self.scope = fingerprint([
            provider.config.get('connection_key'), provider.root, provider.api_key,
            provider.config.get('extra_headers'), model, settings, tools, token_perms.caller_id(),
            provider.config.get('youtube_enabled'), provider.config.get('youtube_max_urls'), minutes,
        ])
        now = time.monotonic()
        if previous and previous.scope == self.scope and now < previous.last_person + 60 * minutes:
            self.previous = previous
            self.hold = previous.hold
        elif previous:
            logger.info("Gemini rebuilding chat context: scope changed or idle limit reached")
        if idle.is_person(source) and token_perms.caller_id() is None:
            self.last_person = now
        elif self.previous:
            self.last_person = self.previous.last_person
        else:
            return
        self.deadline = self.last_person + 60 * minutes

    def resume(self, messages, live, original):
        # Compare the actual fitted history, so edits, expiry and trimming break
        # the chain. Never keep retrieved documents or ephemeral images alive.
        if not self.deadline:
            return None
        at = next((i for i, row in enumerate(messages) if row is live), None)
        if at is None or (at and messages[at - 1].get('_inject')):
            self.deadline = 0
            return None
        self.fitted = [m for m in messages[:at] if m.get('role') != 'system']
        # The local transcript retains full tool results even when the budgeter
        # sends stubs. Compare like with like on both sides of the new turn.
        local = [m for m in original if m.get('role') != 'system' and m is not live]
        self.length = len(local)
        self.digest = fingerprint(local)
        previous = self.previous
        if previous and time.monotonic() < self.deadline:
            # A background task can append a completed exchange between
            # user turns. Deliver it once as ordinary history, never as
            # native tool calls, and still verify the entire saved prefix.
            extra = self.fitted[previous.rows:]
            if (previous.history == fingerprint(self.fitted[:previous.rows])
                    and (not extra or (extra[0].get('role') == 'user'
                                      and extra[-1].get('role') == 'assistant'))):
                return previous.interaction, extra + messages[at:]
            logger.info("Gemini rebuilding chat context: visible history changed")
        return None

    def save(self, interaction, session):
        if not interaction or time.monotonic() >= self.deadline:
            return
        try:
            self._save(interaction, session.get_messages_for_llm(context_limit=0))
        except Exception as exc:
            # Never turn a successful, already saved reply into an error row.
            logger.warning("Gemini continuation unavailable after reply (%s)", type(exc).__name__)

    def _save(self, interaction, rows):
        # A changed prefix can mean that a row was evicted or edited during
        # generation. The only additions should be this turn and its tools.
        if (len(rows) <= self.length or fingerprint(rows[:self.length]) != self.digest
                or rows[self.length].get('role') != 'user'
                or rows[-1].get('role') != 'assistant'):
            return
        visible = self.fitted + rows[self.length:]
        digest = fingerprint(visible)
        delay = self.deadline - time.monotonic()
        if delay <= 0:
            return
        key = self.key
        timer = threading.Timer(delay, lambda: _expire(key, timer))
        timer.daemon = True
        with _lock:
            old = _saved.get(key)
            if old:
                old.timer.cancel()
            _saved[key] = _Saved(interaction, self.last_person, self.scope, digest,
                                 len(visible), self.hold, timer)
            timer.start()
