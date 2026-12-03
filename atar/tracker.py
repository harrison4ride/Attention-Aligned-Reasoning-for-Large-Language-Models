"""Streaming tracker for the interleaved plan/action JSON that ATAR generates.

ATAR asks the model to write its reasoning as one JSON object whose keys are
plan steps and whose values are the matching actions::

    {
      "Compute the total cost of the cars.": "12 * 20000 = 240000",
      "Final answer.": "The answer is 276000."
    }

Only the keys of the outermost object are plan steps. A nested object or list
is part of the action of the step that contains it, so models that structure an
action (``"Compute the tax": {"reasoning": ..., "result": ...}``) keep the real
plan step as the local objective.

The decoder needs to know, token by token, whether the model is writing a plan
step or an action, because the two phases use different attention anchors.
:class:`PlanActionTracker` consumes generated characters and reports four
kinds of events:

``plan_start``
    A key string opened. The characters that follow are a plan step.
``plan_end``
    A key string closed and its ``:`` arrived. The event carries the character
    range of the key content. The action for this plan step starts now.
``action_end``
    The value of the current key ended. The next plan step starts now.
``finish``
    The outermost container closed. A response may contain several top-level
    objects; the event is reported for each of them.

Model output is not guaranteed to be valid JSON, so the tracker is a tolerant
state machine and never raises on malformed text:

* A quote closes a string only when the next non-space character is one of
  ``: , } ]``. Otherwise the tracker treats it as a literal quote inside the
  string (models often write ``"the word "cat" means ..."``).
* A quote opens a string only at a structural position (after ``{ , : [``).
* Braces inside strings (LaTeX such as ``\\frac{1}{2}``) are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackerEvent:
    kind: str  # "plan_start" | "plan_end" | "action_end" | "finish"
    char_start: int = -1  # plan_end only: first character of the key content
    char_end: int = -1  # plan_end only: one past the last character of the key content
    text: str = ""  # plan_end only: the key content


class PlanActionTracker:
    """Incrementally classify generated JSON text into plan steps and actions."""

    def __init__(self) -> None:
        self.position = 0  # number of characters consumed so far
        self.finished = False
        self.keys_seen = 0
        # Running totals that let a caller classify one token at a time: how
        # many key characters and how many (tentative) closing quotes of a key
        # the text contained so far.
        self.key_chars = 0
        self.key_quotes = 0
        self._in_key = False
        self._key_position = False  # the next string in this object is a key
        self._buffer: list[str] = []  # content of the string being read
        self._pending_space: list[str] = []  # whitespace seen after a tentative closing quote
        self._stack: list[str] = []  # open containers: "{" or "["
        self._in_string = False
        self._escape = False
        self._maybe_closed = False
        self._expect_string = False
        self._string_start = -1
        self._close_position = -1

    @property
    def inside_key(self) -> bool:
        """True while a key string is open and no closing quote is pending."""
        return self._in_string and self._in_key and not self._maybe_closed

    @property
    def inside_string(self) -> bool:
        return self._in_string and not self._maybe_closed

    @property
    def started(self) -> bool:
        """True while at least one JSON container is open."""
        return bool(self._stack)

    def feed(self, text: str) -> list[TrackerEvent]:
        """Consume the next characters of the generation and return new events."""
        events: list[TrackerEvent] = []
        for char in text:
            self._step(char, events)
            self.position += 1
        return events

    # ------------------------------------------------------------------
    def _step(self, char: str, events: list[TrackerEvent]) -> None:
        if self._in_string:
            if self._maybe_closed:
                if char.isspace():
                    self._pending_space.append(char)
                    return
                if char in ":,}]":
                    self._confirm_close(char, events)
                    self._structural(char, events)
                    return
                # The quote was a literal quote inside the string.
                self._maybe_closed = False
                self._buffer.append('"')
                self._buffer.extend(self._pending_space)
                if self._in_key:
                    self.key_chars += 1 + len(self._pending_space)
            if self._escape:
                self._escape = False
            elif char == "\\":
                self._escape = True
            elif char == '"':
                self._maybe_closed = True
                self._close_position = self.position
                self._pending_space = []
                if self._in_key:
                    self.key_quotes += 1
                return
            self._buffer.append(char)
            if self._in_key:
                self.key_chars += 1
            return
        if char == '"':
            if self._expect_string and self._stack:
                self._in_string = True
                self._escape = False
                self._maybe_closed = False
                self._string_start = self.position + 1
                self._buffer = []
                self._expect_string = False
                self._in_key = self._stack[-1] == "{" and self._key_position and self._objects() == 1
                if self._in_key:
                    events.append(TrackerEvent(kind="plan_start", char_start=self._string_start))
            return
        if char.isspace():
            return
        self._structural(char, events)

    def _confirm_close(self, char: str, events: list[TrackerEvent]) -> None:
        self._in_string = False
        self._maybe_closed = False
        was_key, self._in_key = self._in_key, False
        if char == ":" and was_key:
            self.keys_seen += 1
            events.append(
                TrackerEvent(
                    kind="plan_end",
                    char_start=self._string_start,
                    char_end=self._close_position,
                    text="".join(self._buffer),
                )
            )

    def _objects(self) -> int:
        """Number of objects that are currently open."""
        return self._stack.count("{")

    def _maybe_finish(self, events: list[TrackerEvent]) -> None:
        if not self._stack and self.keys_seen > 0:
            self.finished = True
            events.append(TrackerEvent(kind="finish"))

    def _structural(self, char: str, events: list[TrackerEvent]) -> None:
        if char == "{":
            self._stack.append("{")
            self._expect_string = True
            self._key_position = True
            self.finished = False
        elif char == "[":
            self._stack.append("[")
            self._expect_string = True
        elif char == ":":
            self._expect_string = True
            self._key_position = False
        elif char == ",":
            self._expect_string = True
            if self._stack and self._stack[-1] == "{":
                self._key_position = True
                if self._objects() == 1:
                    events.append(TrackerEvent(kind="action_end"))
        elif char == "}":
            self._expect_string = False
            while self._stack and self._stack.pop() != "{":
                pass
            self._key_position = False
            if self._objects() == 0:
                events.append(TrackerEvent(kind="action_end"))
            self._maybe_finish(events)
        elif char == "]":
            self._expect_string = False
            if self._stack and self._stack[-1] == "[":
                self._stack.pop()
            self._maybe_finish(events)
        else:
            self._expect_string = False
