"""The six benchmarks of the paper: loading, question formatting and scoring.

Scoring is deterministic. Each scorer first isolates the model's final answer
(the value of the ``"Final answer"`` key, or the text after ``answer is``) and
then compares it with the gold label using a task-specific rule:

=============  ==========================================================
GSM8K          numeric equality
AQuA           option letter (falls back to matching the option value)
MATH-500       symbolic equivalence through ``math-verify``
StrategyQA     yes / no
T4D            option letter (falls back to matching the option text)
BBH            option letter, or yes / no for causal judgement
=============  ==========================================================

Scoring policy (strict): only the response's final committed answer earns
credit. A final answer that names several options, hedges between answers,
says that no option matches, or only echoes the ``<your answer>`` template
placeholder scores ``None`` (wrong). When a response writes several final
answers, the newest one decides; an earlier one is read only when the newest
merely restates the conclusion without an answer (the engine sometimes forces
a second ``"Final answer"`` line after the model already answered). Two
adjacent final answers that contradict each other score ``None``. Unit
conversions ("18.8 hours" for 1128 minutes) are not credited.

Where the rules live: ``_clean_line``/``final_answer`` isolate the answer for
every task; ``_choice_from`` first rejects answers that commit to no single
option and then reads the one committed option, and ``extract_choice`` walks
over the labelled final answers; ``extract_yes_no``/``extract_causal`` read
yes/no answers; ``extract_number`` and ``math_correct`` handle GSM8K and MATH.

The paper scored AQuA, MATH, T4D and BBH with an LLM judge. ``atar.evaluate``
offers the same judge as an option; the deterministic scorers here need no API
key and are the default.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DATA_DIR = Path(os.environ.get("ATAR_DATA", Path(__file__).resolve().parents[1] / "data"))

BBH_SUBTASKS = (
    "disambiguation_qa",
    "causal_judgement",
    "date_understanding",
    "logical_deduction_seven_objects",
    "salient_translation_error_detection",
    "snarks",
)


@dataclass
class Example:
    id: str
    question: str
    gold: str
    options: dict[str, str] = field(default_factory=dict)  # letter -> option text
    meta: dict = field(default_factory=dict)


@dataclass
class Task:
    name: str
    group: str  # column of Table 1 this task belongs to
    fewshot: str  # name of the demonstration file in atar/assets/fewshot
    question_prefix: str  # how the demonstrations introduce a question
    max_new_tokens: int
    load: Callable[[], list[Example]]
    extract: Callable[[str, Example], str | None]
    is_correct: Callable[[str | None, Example], bool]

    def score(self, completion: str, example: Example) -> tuple[str | None, bool]:
        prediction = self.extract(completion, example)
        return prediction, bool(prediction is not None and self.is_correct(prediction, example))


# ----------------------------------------------------------------------
# final-answer isolation
# ----------------------------------------------------------------------
_FINAL = re.compile(r"final\s+answer", re.IGNORECASE)
_FINAL_LABEL = re.compile(r"""final\s+answer[^\n"':=]{0,40}["']?\s*(?=[:=])""", re.IGNORECASE)
_ANSWER_IS = re.compile(r"answer\s+is|answer\s*:", re.IGNORECASE)
# "... \n\nWait, no. The answer is actually Sophia." written after the labelled answer.
_SELF_CORRECTION = re.compile(
    r"\n\s*(?:wait|no|actually|correction|sorry)\b[^\n]*?answer\s+is\s+(?:actually\s+)?", re.IGNORECASE
)
_DISPLAY_DELIMITER = re.compile(r"\\\[|\\\]|\$\$|\\\(|\\\)")
_PLACEHOLDER = re.compile(r"<\s*your answer\s*>", re.IGNORECASE)


def _unescape(completion: str) -> str:
    """Undo the JSON escaping of backslashes and quotes inside the completion."""
    return completion.replace("\\\\", "\\").replace('\\"', '"')


def _is_placeholder(segment: str) -> bool:
    """The answer only echoes the template ``"Final answer": "<your answer>"``."""
    return bool(_PLACEHOLDER.search(segment) or re.fullmatch(r"\W*your answer\W*", segment, re.IGNORECASE))


def _clean_line(text: str) -> str:
    """First line of ``text`` that carries content, without JSON/markdown decoration.

    ``text`` starts right after a "final answer" label. The answer itself may
    begin with a minus sign or a bracket (``-6``, ``[2,5)``), so only the
    punctuation of the label, list bullets and enclosing quotes are removed.
    """
    text = re.sub(r"""^[\s.:="'*)\]>]+""", "", text)
    for line in text.split("\n"):
        line = line.strip().strip("`").strip()
        # Drop a closing quote together with the JSON punctuation after it, and the
        # period that the CONCLUDE template invites ('"D".'), but keep braces that
        # belong to the answer itself (LaTeX such as x^{2}).
        line = re.sub(r"[\"'][\s,.}\]]*$", "", line)
        line = re.sub(r"[\s*,]+$", "", line)
        line = re.sub(r"^(?:[-–*>]\s+)+", "", line)  # list bullets
        line = re.sub(r"""^[{\[\s]*["']+""", "", line)  # opening quote, possibly inside a wrapper
        line = re.sub(r"^[\s.:*]+", "", line)
        # Angle brackets copied from the "<your answer>" placeholder: "<C>" -> "C".
        line = re.sub(r"^<\s*([^<>]*?)\s*>$", r"\1", line)
        if _DISPLAY_DELIMITER.fullmatch(line):  # a lone "\[" opening a display block
            continue
        if line and not re.fullmatch(r"[\s{}\[\],:]*", line):
            return line
    return ""


_NESTED_OPEN = re.compile(r"""^[\s.:"']*[{\[]""")
_STRING_VALUE = re.compile(r'"((?:[^"\\]|\\.)*)"\s*(?=[,}\]\n]|$)')
_JSON_PAIR = re.compile(r'"((?:[^"\\]|\\.)*)"\s*:\s*(?:"((?:[^"\\]|\\.)*)"|(-?\d[\d.,/]*))')
_ANSWER_KEYS = {"value", "answer", "final answer", "result", "choice", "answer choice", "final value"}
_LABEL_ONLY = re.compile(
    r"^(?:step\s*\d+\s*[:.]?\s*)?(?:the\s+|write\s+the\s+|determine\s+the\s+|state\s+the\s+)?final\s+answer\.?$",
    re.IGNORECASE,
)


def _nested_body(rest: str) -> str | None:
    """Text inside the object or list that directly follows a final-answer key, or None."""
    opening = _NESTED_OPEN.match(rest)
    if not opening:
        return None
    depth, end = 0, len(rest)
    for index in range(opening.end() - 1, len(rest)):
        if rest[index] in "{[":
            depth += 1
        elif rest[index] in "}]":
            depth -= 1
            if depth == 0:
                end = index
                break
    return rest[opening.end() : end]


def _nested_values(rest: str) -> list[str]:
    """Every non-empty string value of the object that follows a final-answer key."""
    body = _nested_body(rest)
    if body is None:
        return []
    return [value.strip() for value in _STRING_VALUE.findall(body) if value.strip()]


def _nested_value(rest: str) -> str | None:
    """The answer inside an object or list that follows the final-answer key.

    Handles ``"Final answer": {"Reasoning": "...", "Action": "The answer is 6"}``.
    The value under an answer-like key ("value", "answer", ...) wins, and strings
    that only name the step ("key": "The final answer") are skipped; otherwise
    the last usable value is taken.
    """
    body = _nested_body(rest)
    if body is None:
        return None
    pairs = [(key, text or number) for key, text, number in _JSON_PAIR.findall(body)]

    def usable(value: str) -> bool:
        return bool(value.strip()) and not _LABEL_ONLY.match(value.strip())

    preferred = [value for key, value in pairs if key.strip().lower() in _ANSWER_KEYS and usable(value)]
    others = [value for _, value in pairs if usable(value)]
    if preferred or others:
        return (preferred or others)[-1].strip()
    values = _STRING_VALUE.findall(body)
    return values[-1].strip() if values and values[-1].strip() else None


def _label_segment(rest: str) -> str:
    """The answer written after one final-answer label (``rest`` starts after it)."""
    corrections = list(_SELF_CORRECTION.finditer(rest))
    if corrections:
        corrected = _clean_line(rest[corrections[-1].end() :])
        if corrected:
            return corrected
    return _nested_value(rest) or _clean_line(rest)


def final_answer(completion: str) -> str | None:
    """Return the text of the model's final answer, or None when there is none."""
    completion = _unescape(completion)
    # Prefer the last occurrence that labels a value ("Final answer": ..., Final
    # answer = ...) over a mention inside a sentence ("the final answer is the
    # diameter").
    matches = list(_FINAL_LABEL.finditer(completion)) or list(_FINAL.finditer(completion))
    if matches:
        segment = _label_segment(completion[matches[-1].end() :])
        if segment:
            return segment
    matches = list(_ANSWER_IS.finditer(completion))
    if matches:
        segment = _clean_line(completion[matches[-1].end() :])
        if segment:
            return segment
    return None


def _final_block(completion: str) -> str | None:
    """Raw text of the object after the last final-answer label, unquoted values included."""
    completion = _unescape(completion)
    matches = list(_FINAL_LABEL.finditer(completion)) or list(_FINAL.finditer(completion))
    return _nested_body(completion[matches[-1].end() :]) if matches else None


# ----------------------------------------------------------------------
# numbers
# ----------------------------------------------------------------------
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# GSM8K also reads fractions and mixed numbers as one value: "189/32", "4 and 2/7".
_NUMBER_OR_FRACTION = re.compile(r"-?\d+(?:\.\d+)?(?:\s+(?:and\s+)?\d+/\d+|\s*/\s*\d+(?:\.\d+)?)?")


def _normalise_numbers(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,000 -> 1000
    # A space as thousands separator after a dollar sign: "$118 000" -> "$118000".
    text = re.sub(r"\$(\d{1,3}(?: \d{3})+)(?![\d,.]\d)", lambda m: "$" + m.group(1).replace(" ", ""), text)
    text = re.sub(r"\b(\d{1,2}):00\b", r"\1", text)  # 2:00 pm -> 2 pm
    return text.replace("$", "")


def _numbers(text: str) -> list[str]:
    return _NUMBER.findall(_normalise_numbers(text))


def _fraction_value(token: str) -> str:
    match = re.fullmatch(r"(-?\d+)\s+(?:and\s+)?(\d+)/(\d+)", token.strip())
    if match and int(match[3]):
        return repr(int(match[1]) + int(match[2]) / int(match[3]))
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", token.strip())
    if match and float(match[2]):
        return repr(float(match[1]) / float(match[2]))
    return token


def _gsm_numbers(text: str) -> list[str]:
    return [_fraction_value(token) for token in _NUMBER_OR_FRACTION.findall(_normalise_numbers(text))]


_TOTAL = re.compile(r"(?:total(?:ing|s)?|altogether|in all)\D{0,12}?(-?\d[\d,]*(?:\.\d+)?)\b", re.IGNORECASE)


def extract_number(completion: str, example: Example | None = None) -> str | None:
    segment = final_answer(completion)
    if segment is None:
        numbers = _gsm_numbers(completion)
        return numbers[-1] if numbers else None
    parts = _ANSWER_IS.split(segment)
    has_trigger = len(parts) > 1
    target = parts[-1]
    if "=" in target:
        target = target.rsplit("=", 1)[1]
    numbers = _gsm_numbers(target)
    if not numbers:
        numbers = _gsm_numbers(segment)
        if not numbers:
            # {"Value": 4, "Unit": "years"}: the number is not a quoted string.
            block = _final_block(completion)
            numbers = _gsm_numbers(block) if block else []
        return numbers[-1] if numbers else None
    if has_trigger:
        return numbers[0]
    if len(numbers) > 1:
        # A sentence such as "The zookeeper needs to order 1400 bananas to last for
        # 2 months": prefer the number after "total", else drop numbers copied from
        # the question.
        total = _TOTAL.search(segment)
        if total and "=" not in segment:
            return _gsm_numbers(total.group(1))[0]
        asked = set()
        for number in _gsm_numbers(example.question) if example is not None else []:
            try:
                asked.add(float(number))
            except ValueError:
                pass
        fresh = [number for number in numbers if float(number) not in asked]
        return fresh[-1] if fresh else numbers[-1]
    return numbers[-1]


def number_correct(prediction: str | None, example: Example) -> bool:
    try:
        return abs(float(prediction) - float(example.gold)) < 1e-4
    except (TypeError, ValueError):
        return False


# ----------------------------------------------------------------------
# expressions in option texts ("7!", "5C3*4C3", "10!/6")
# ----------------------------------------------------------------------
_MAX_EXPONENT = 64
_MAX_FACTORIAL = 170  # larger factorials overflow a float anyway
_FUNCTIONS = {"comb": 2, "factorial": 1, "sqrt": 1}
_DASHES = str.maketrans({"–": "-", "−": "-", "—": "-"})


def _evaluate(node: ast.AST) -> float:
    """Evaluate a small arithmetic AST; raise ValueError for anything else or anything huge."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id == "pi":
        return math.pi
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if abs(right) > _MAX_EXPONENT:  # "9^9^9" must not hang the scorer
            raise ValueError("exponent too large")
        return float(left**right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and _FUNCTIONS.get(node.func.id) == len(node.args)
        and not node.keywords
    ):
        args = [_evaluate(arg) for arg in node.args]
        if node.func.id == "sqrt":
            return math.sqrt(args[0])
        if not all(arg.is_integer() and 0 <= arg <= _MAX_FACTORIAL for arg in args):
            raise ValueError("argument out of range")
        if node.func.id == "factorial":
            return float(math.factorial(int(args[0])))
        return float(math.comb(int(args[0]), int(args[1])))
    raise ValueError("unsupported expression")


def _eval_expr(text: str) -> float | None:
    """Numeric value of an option text such as "7!", "5C3*4C3", "10!/6", "5(√3 + 1)", or None."""
    expr = text.strip().translate(_DASHES).replace("×", "*").replace("^", "**").replace("π", "pi").replace(",", "")
    expr = re.sub(r"(?i)^(?:rs\.?|s\.|\$)\s*", "", expr)
    if re.search(r"[A-Za-z]", re.sub(r"\d+\s*C\s*\d+|pi|sqrt", "", expr)):
        return None
    expr = re.sub(r"(\d+)\s*C\s*(\d+)", r"comb(\1,\2)", expr)
    expr = re.sub(r"(\d+)!", r"factorial(\1)", expr)
    expr = re.sub(r"√\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", expr).replace("√", "sqrt")
    expr = re.sub(r"(\d|\))\s*\(", r"\1*(", expr)
    expr = re.sub(r"(\d)\s*(sqrt|pi|comb|factorial)", r"\1*\2", expr)
    try:
        return _evaluate(ast.parse(expr, mode="eval"))
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError, RecursionError):
        return None


# ----------------------------------------------------------------------
# multiple choice
# ----------------------------------------------------------------------
def _flex(text: str) -> str:
    """Regex for an option text that tolerates singular/plural ("named entity" for "Named Entities")."""
    out = []
    for word in re.split(r"(\s+)", text):
        if word.isspace():
            out.append(r"\s+")
        elif re.fullmatch(r"[A-Za-z]{4,}ies", word):
            out.append(re.escape(word[:-3]) + r"(?:y|ies)")
        elif re.fullmatch(r"[A-Za-z]{3,}s", word):
            out.append(re.escape(word[:-1]) + r"s?")
        else:
            out.append(re.escape(word))
    return "".join(out)


def _text_pattern(text: str) -> str:
    return r"(?<![\w.])" + re.escape(text.strip().rstrip(".")) + r"(?!\w|\.\d)"


def _option_hits(segment: str, options: dict[str, str]) -> list[str]:
    segment = segment.translate(_DASHES)  # options use en dashes, models write hyphens
    options = {letter: text.translate(_DASHES) for letter, text in options.items()}
    hits = []
    for letter, text in options.items():
        if text.strip().rstrip(".") and re.search(_text_pattern(text), segment, re.IGNORECASE):
            hits.append(letter)
    if len(hits) > 1:
        # Keep the option whose text contains every other matched text ("3.85" in
        # "3.85 miles"), but only when the shorter texts never occur on their own
        # ("both Jack and Jackson" names two options).
        longest = max(hits, key=lambda letter: len(options[letter]))
        if all(options[h].strip().lower() in options[longest].strip().lower() for h in hits):
            rest = re.sub(_text_pattern(options[longest]), " ", segment, flags=re.IGNORECASE)
            if not any(re.search(_text_pattern(options[h]), rest, re.IGNORECASE) for h in hits if h != longest):
                return [longest]
    if hits:
        return hits
    # Expressions that differ only in spacing: "(zy - 2x)/(z -2)".
    squeezed = re.sub(r"\s+", "", segment).lower()
    compact = {letter: re.sub(r"\s+", "", text).lower() for letter, text in options.items()}
    hits = [letter for letter, text in compact.items() if len(text) >= 4 and text in squeezed]
    if len(hits) == 1:
        return hits
    # A bare number that equals the number of exactly one option: "3.85" for "3.85 miles".
    answer = _numbers(segment)
    if answer:
        try:
            value = float(answer[-1])
            hits = [
                letter
                for letter, text in options.items()
                if len(_numbers(text)) == 1 and abs(float(_numbers(text)[0]) - value) < 1e-9
            ]
        except ValueError:
            hits = []
        if len(hits) == 1:
            return hits
    # Singular/plural paraphrase of a multi-word option: "a named entity error" for "Named Entities".
    flex = [
        letter
        for letter, text in options.items()
        if len(text.split()) >= 2 and re.search(r"(?<![\w.])" + _flex(text.strip().rstrip(".")) + r"(?!\w)", segment, re.I)
    ]
    return flex if len(flex) == 1 else []


def _subject_hit(segment: str, options: dict[str, str]) -> str | None:
    """Options that share one predicate ("The X is the leftmost") answered by the bare subject ("Cardinal")."""
    texts = {letter: text.strip().rstrip(".") for letter, text in options.items()}
    if len(texts) < 3:
        return None
    suffix = os.path.commonprefix([text[::-1] for text in texts.values()])[::-1]
    if " " not in suffix:
        return None
    suffix = suffix[suffix.index(" ") :]
    subjects = {
        letter: re.sub(r"^the\s+", "", text[: len(text) - len(suffix)].strip(), flags=re.I).lower()
        for letter, text in texts.items()
    }
    seg = re.sub(r"^the\s+", "", segment.strip().strip(".\"'").strip(), flags=re.I).lower()
    hits = [letter for letter, subject in subjects.items() if seg in (subject, subject.rstrip("s"))]
    return hits[0] if len(hits) == 1 else None


def _delatex(text: str) -> str:
    """Plain-text form of a LaTeX answer: "\\frac{20}{7}" -> "20/7", "5(\\sqrt{3} + 1)" -> "5(√3 + 1)"."""
    for token in ("\\(", "\\)", "\\[", "\\]", "$"):
        text = text.replace(token, "")
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)

    def numerator(part: str) -> str:
        part = part.strip()
        return f"({part})" if re.search(r"[\s+\-]", part) else part

    def denominator(part: str) -> str:
        part = part.strip()
        return part if re.fullmatch(r"\d+(?:\.\d+)?|[A-Za-z]", part) else f"({part})"

    for _ in range(3):
        text = re.sub(
            r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", lambda m: numerator(m.group(1)) + "/" + denominator(m.group(2)), text
        )
    text = re.sub(r"\\sqrt\{(\d+|[A-Za-z])\}", r"√\1", text)
    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", text)
    for latex, plain in (("\\times", "×"), ("\\cdot", "·"), ("\\left", ""), ("\\right", ""), ("\\neq", "≠"), ("\\%", "%")):
        text = text.replace(latex, plain)
    return re.sub(r"\s+", " ", text).strip()


def _value_choice(segment: str, options: dict[str, str]) -> str | None:
    """A bare number that equals the value of exactly one option expression ("5040" for "7!")."""
    text = re.sub(r"[\s.*]+$", "", _delatex(segment).translate(_DASHES))
    if "=" in text:
        text = text.rsplit("=", 1)[1]
    match = re.fullmatch(r"\s*(-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?)\s*%?\s*", text)
    value = _eval_expr(match.group(1)) if match else None
    if value is None:
        return None
    hits = []
    for letter, option in options.items():
        option_value = _eval_expr(option.strip().rstrip("%"))
        if option_value is not None and abs(option_value - value) <= 1e-6 * max(1.0, abs(option_value)):
            hits.append(letter)
    return hits[0] if len(hits) == 1 else None


# An answer that names no single option. Refusals and both/neither answers:
_NONE = re.compile(
    r"\b(?:none of (?:the|them)|no (?:valid |correct )?option|neither\b|not (?:listed|among|an option|in the options)|"
    r"no option is correct|cannot determine|unable to determine|insufficient information|no error)"
    r"|\b(?:not possible|impossible|difficult) to (?:\w+\s+){0,2}(?:determine|say|tell)"
    r"|\bcannot (?:\w+\s+){0,2}(?:determine|say|tell)|more information is needed",
    re.IGNORECASE,
)
# "both"/"neither" about the options ("Both (A) and (B)", "Neither statement", "Both are sarcastic"),
# not an incidental "both trains leave the station".
_BOTH_NEITHER = re.compile(
    r"(?i:\b(?:both|neither)\b(?=\s+(?:of|statements?|options?|answers?|choices?|sentences?|are|is|nor)\b))"
    r"|(?i:\b(?:both|neither)\b)(?=\s+\(?[A-G]\b)|(?i:\b(?:are|is)\s+both\b)"
)
_BOTH_NEITHER_WORD = re.compile(r"\b(?:both|neither)\b", re.IGNORECASE)
_SELECTED = re.compile(r"\b(?i:is selected|answer is)\b|\b(?i:choose|select)\s+(?i:option\s+)?\(?[A-G]\b")
# ... "the computed value is not among the options" (AQuA, T4D):
_NOT_LISTED = re.compile(
    r"not (?:among|listed|in the (?:given|provided|answer)|one of the)|none of the (?:given|provided|answer|options|choices)"
    r"|no (?:option|choice|answer choice) (?:is|matches)|\b(?:do|does) not match\b",
    re.IGNORECASE,
)
# After such a statement only an explicit selection counts: "Therefore, the correct choice is E) None of
# these", "(B) 01/03/1987 is selected"; not "the closest answer is D", "However, since (E) 11/23/2002".
_SELECTION = (
    r"(?i:answer|choice|option)\s+is[:\s]*\(?({c})\b|\(?({c})\)?[^.]{{0,40}}?(?i:\bis selected\b)"
    r"|(?i:\b(?:choose|select))\s+(?i:option\s+)?\(?({c})\b"
)
_APPROXIMATE = re.compile(r"\b(?:closest|nearest|approximat\w*)\b", re.IGNORECASE)
# ... a hedge between named options: "(A) or (B)", "Neither (A) nor (B)", "C and B":
_HEDGE_MULTI = re.compile(
    r"\b(?i:neither|nor|both|either)\b|\(?\b[A-G]\)?\s*(?:,|or|and)\s*\(?[A-G]\)|\([A-G]\)[^()]{0,40}?\b(?:and|or)\s+\([A-G]\)"
)
# An explicit commitment to one letter (used when several letters are mentioned, and in the tail).
_COMMIT_CUE = re.compile(
    r"(?i:answer\s+is|choose|select|pick)\s*:?\s*(?i:option\s+|statement\s+)?\(?([A-G])\)?(?![\w])"
    r"|\(([A-G])\)\s+(?i:is\s+(?:the\s+)?(?:sarcastic|correct|selected|true|the\s+(?:correct\s+)?answer))\b"
    r"|\b(?i:option|statement)\s+\(?([A-G])\)?\s+(?i:is\s+(?:more\s+|clearly\s+)?(?:sarcastic|correct|selected|true))\b"
)
# Letters stated explicitly inside a malformed final-answer block.
_BLOCK_LETTER = (
    r"(?:\(({c})\)|(?<![\w(])({c})\)|answer(?:\s+choice)?\s+(?:is|as)[:\s]*\(?({c})\b|\boption\s+({c})\b|\*\*({c})\*\*)"
)
_JSON_KEY_PREFIX = re.compile(r'^\s*[A-Za-z][\w .]{0,30}"\s*:\s*"?')  # `Answer": "A` from malformed nested JSON
_LIST_CUE = re.compile(r"(?:answer\s+is|which\s+is)\b[:\s]*(?:actually\s+|therefore\s+|thus\s+)?", re.IGNORECASE)
_LIST_SEP = re.compile(r"\s*(?:,\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+|\s*&\s*|\s*/\s*)")

_DECLINED = "<declined>"  # internal verdict: the answer explicitly commits to no single option


def _first_group(match) -> str:
    groups = match.groups() if hasattr(match, "groups") else match
    return next(group for group in groups if group)


def _choice_list(text: str, options: dict[str, str]) -> list[str]:
    """Options listed at the start of ``text``: "B and C" -> [B, C]; "C, Owen and B, Chloe" -> [C, B].

    A letter followed by another option's name ("B. Hannah" where Hannah is A)
    lists both. Texts with digits are exempt, so a date typo in "(D) 01/24/2011"
    does not count as a second option.
    """
    if not options:
        return []
    letters = "".join(sorted(options))
    texts = {key: value.strip().rstrip(".") for key, value in options.items() if value.strip()}
    by_text: dict[str, list[str]] = {}
    for key, value in texts.items():
        by_text.setdefault(value.lower(), []).append(key)
    names = "|".join(re.escape(value) for value in sorted(set(texts.values()), key=len, reverse=True))
    end = r"""(?=\s*(?:[,.;:)"'\]}]|and\b|or\b|$))"""
    item = re.compile(
        r"""\s*(?:both\s+|either\s+)?["'“‘]?(?:"""
        # a letter, not the variable of an expression ("D/(M-3)")
        rf"""\(?(?P<letter>[{letters}])\)?(?![\w'/*+^=(])(?:[.:)]?\s*(?:,\s*)?(?P<lname>(?i:{names})){end})?"""
        rf"""|(?P<name>(?i:{names}))(?!\w))"""
    )
    picked = []
    match = item.match(text)
    while match:
        letter, lname, name = match.group("letter"), match.group("lname"), match.group("name")
        if letter:
            picked.append(letter)
            if lname and lname.lower() != texts.get(letter, "").lower() and not re.search(r"\d", lname):
                picked.append(by_text[lname.lower()][0])
        if name:
            picked.append(by_text[name.lower()][0])
        separator = _LIST_SEP.match(text, match.end())
        if not separator:
            break
        match = item.match(text, separator.end())
    return list(dict.fromkeys(picked))


def _listed_choices(segment: str, options: dict[str, str]) -> tuple[list[str], bool]:
    """Options after the answer cues of ``segment`` and whether they follow a cue.

    Any cue that lists several options makes the whole answer a list ("the
    correct answer is A and C ... so the correct answer is A"); otherwise the
    list after the last cue decides ("..., which is Jack").
    """
    cues = list(_LIST_CUE.finditer(segment))
    for cue in cues:
        listed = _choice_list(segment[cue.end() :], options)
        if len(listed) > 1:
            return listed, True
    if cues:
        picked = _choice_list(segment[cues[-1].end() :], options)
        if picked:
            return picked, True
    return _choice_list(segment.strip(), options), False


def _choice_from(segment: str, options: dict[str, str]) -> str | None:
    """The option ``segment`` commits to, ``_DECLINED`` when it commits to none, or None when it names nothing."""
    letters = "".join(sorted(options)) or "ABCDEFG"
    cls = f"[{letters}]"
    segment = _JSON_KEY_PREFIX.sub("", segment)
    segment = re.sub(r"^(?:is|was)\b\s*:?\s*", "", segment, flags=re.IGNORECASE)  # "The final answer is C."

    # 1. Answers that commit to no single option.
    picked, after_cue = _listed_choices(segment, options)
    if len(picked) > 1:
        return _DECLINED  # "The answer is C and B", "B. Hannah" (Hannah is A)
    if _NOT_LISTED.search(segment):
        # "... is not among the choices": only an explicit selection in the last sentence counts.
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", segment.strip()) if s.strip()]
        last = sentences[-1] if sentences else ""
        selected = {_first_group(m) for m in re.findall(_SELECTION.format(c=cls), last)}
        return selected.pop() if len(selected) == 1 and not _APPROXIMATE.search(last) else _DECLINED
    none_is_option = any(_NONE.search(text) or _BOTH_NEITHER.search(text) for text in options.values())
    if not none_is_option and (_NONE.search(segment) or _BOTH_NEITHER.search(segment)) and not _SELECTED.search(segment):
        return _DECLINED  # "None of the options", "Neither (A) nor (B)", "Both are sarcastic"
    if after_cue:
        return picked[0]  # "..., which is Jack"
    mentioned = {a or b for a, b in re.findall(rf"\(({cls})\)|\b(?:[Oo]ption|[Ss]tatement|[Cc]hoice)\s+({cls})\b", segment)}
    if len(mentioned) > 1:
        # Several options named: commit only on one explicit cue, never on a hedge.
        if _HEDGE_MULTI.search(segment):
            return _DECLINED
        cues = {_first_group(m) for m in _COMMIT_CUE.finditer(segment)}
        if len(cues) == 1:
            return cues.pop()
        if cues:
            return _DECLINED
    stated = re.findall(rf"(?i:answer\s+is)[:\s]*\(?({cls})(?=[).:,]|\s*$)", segment)
    if len(set(stated)) > 1:  # "The answer is A) ..., the correct answer is D) ..." -> the last one
        return stated[-1]

    # 2. A single committed option.
    for pattern in (
        rf"\(({cls})\)",  # (B)
        rf"^<\s*\(?({cls})\)?\s*>\.?$",  # <B> (copied from the "<your answer>" template)
        rf"(?<![\w(])({cls})\)",  # B)
        rf"answer\s+is[:\s]*\(?({cls})(?=[).:,]|\s*$)",  # answer is B.
        rf"^\(?({cls})[).:]",  # B. drawer
        rf"^({cls})$",  # B
    ):
        match = re.search(pattern, segment.strip(), re.IGNORECASE if "answer" in pattern else 0)
        if match:
            return match.group(1).upper()
    hits = _option_hits(segment, options)
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1 and not any(re.search(r"\d", options[h]) for h in hits):
        return _DECLINED  # names two options ("Avery and Ethan would benefit"); numbers may match by chance
    match = re.search(rf"answer\s+is[:\s]*\(?({cls})\b", segment)
    if match:
        return match.group(1)
    if not _BOTH_NEITHER_WORD.search(segment):
        found = {a or b for a, b in re.findall(rf"\(({cls})\)|\b(?:[Oo]ption|[Ss]tatement|[Cc]hoice)\s+({cls})\b", segment)}
        if len(found) == 1:  # "Option A is sarcastic because ..."
            return found.pop()
    return _subject_hit(segment, options)


def _segment_choice(segment: str, options: dict[str, str], block: str | None = None) -> str | None:
    """``_choice_from`` plus the fallbacks for answers that state a value instead of a letter."""
    choice = _choice_from(segment, options)
    if choice is None:
        choice = _choice_from(_delatex(segment), options)  # "\\frac{20}{7}" for "20/7"
    if choice is None and block is not None:
        # Malformed block: "Final answer": \n "Reasoning": "...", "Action": "... D)2"
        cls = "[" + ("".join(sorted(options)) or "ABCDEFG") + "]"
        found = {_first_group(m) for m in re.findall(_BLOCK_LETTER.format(c=cls), block)}
        choice = found.pop() if len(found) == 1 else None
    if choice is None:
        choice = _value_choice(segment, options)  # "5040" for "7!"
    if choice is None:
        # A paraphrase that is a unique part of one option: "The customer's car" for "It was the customer's car".
        core = re.sub(r"""^[\s"'*]+|[\s"'.*]+$""", "", segment).lower()
        if len(core) >= 8:
            hits = [letter for letter, text in options.items() if core in text.lower()]
            choice = hits[0] if len(hits) == 1 else None
    return choice


# A bare letter written after "6 is not in the answer choices. The closest answer is 3.": the response
# says its value is not listed and falls back to the closest option (F3x, stated before the label).
_BARE_OPTION = re.compile(r"""^\s*["'<(]*\s*[A-G]\s*[)>"'.]*\s*$""")


def _closest_after_not_listed(before: str, example: Example) -> bool:
    if _APPROXIMATE.search(example.question):  # "Which of the following is closest to ...": closest is the task
        return False
    before = before.rstrip().rstrip('"{,').rstrip()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", before) if s.strip()]
    if not sentences:
        return False
    return bool(_APPROXIMATE.search(sentences[-1]) and _NOT_LISTED.search(" ".join(sentences[-2:])))


def extract_choice(completion: str, example: Example) -> str | None:
    options = example.options
    text = _unescape(completion)
    labels = list(_FINAL_LABEL.finditer(text))
    answered = False
    # 1. Labelled final answers, newest first. One that restates the conclusion in
    #    words ("The oldest vehicle is the truck.") passes to the previous label; one
    #    that refuses, hedges or states an off-list value ("96") ends the search.
    for index in range(len(labels) - 1, -1, -1):
        rest = text[labels[index].end() :]
        newest = index == len(labels) - 1
        main = _label_segment(rest)
        if newest and main and _BARE_OPTION.match(main) and _closest_after_not_listed(text[: labels[index].start()], example):
            return None
        # {"value": "A", "action": "Select the option"}: any value of the object may hold the answer.
        candidates = [main] + list(reversed(_nested_values(rest))) + [_clean_line(rest)]
        for position, segment in enumerate(candidates):
            if not segment or _is_placeholder(segment):
                continue
            answered = True
            block = rest[:600].split("}")[0] if newest and position == 0 else None
            choice = _segment_choice(segment, options, block) if position == 0 else _choice_from(segment, options)
            if choice == _DECLINED:
                return None
            if choice is not None:
                return choice
        if main and not _is_placeholder(main) and (_NONE.search(main) or re.search(r"\d", main)):
            return None
    if answered:
        return None
    # 2. An unlabelled final answer: "The final answer is C.", "So the answer is (B)."
    segment = final_answer(completion)
    if segment is not None and not _is_placeholder(segment):
        choice = _segment_choice(segment, options)
        return None if choice == _DECLINED else choice
    # 3. No final answer at all: accept only an explicit commitment near the end ("Only (A) is true").
    cues = [_first_group(m) for m in _COMMIT_CUE.finditer(completion[-300:])]
    cues = [cue for cue in cues if cue in options]
    return cues[-1] if cues else None


def choice_correct(prediction: str | None, example: Example) -> bool:
    if prediction is None:
        return False
    if prediction == example.gold:
        return True
    # AQuA lists the gold text under two letters in aqua-117, aqua-124 and aqua-126.
    if example.id.startswith("aqua-"):
        options = example.options
        return prediction in options and options[prediction].strip().lower() == options.get(example.gold, "").strip().lower()
    return False


# ----------------------------------------------------------------------
# yes / no
# ----------------------------------------------------------------------
_YES_NO = re.compile(r"\b(yes|no|true|false)\b", re.IGNORECASE)
_YN = r"(yes|no|true|false)"
# A leading Yes/No counts only when it stands alone ("No.", "Yes, but ...", "No it is not"),
# not when "No" is a determiner ("No information available.").
_LEADING_YN = re.compile(
    rf"""^[\s"'*`(\[{{:.\-]*{_YN}\b(?!\s*(?:or|/)\s*(?:yes|no)\b)"""
    r"""(?=\s*$|\s*[,.;:!?)\]}"'*\-–—]|\s+(?:but|because|since|as|it|they|he|she|there|this|that|not|i|we|you|in|for|to)\b)""",
    re.I,
)
_ANSWER_IS_YN = re.compile(  # "the answer is no", "the answer is affirmative"
    rf"""\b(?:answer|conclusion)\b[^.\n]{{0,25}}?\b(?:is|would be|should be)\s*[:\-]?\s*["'(*]*(?:{_YN}|(affirmative|negative))\b""",
    re.I,
)
_HEDGED_YN = re.compile(rf"""\b(?:likely|probably|mostly|most likely|partially|hypothetically)[,:]?\s+["']?{_YN}\b""", re.I)
_META_YN = re.compile(  # "yes or no", "(Yes or No)", "not a simple yes or no": mentions, not answers
    r"""["'(]*\b(?:yes|no)\b["')]*\s*(?:or|/|nor)\s*["'(]*\b(?:yes|no)\b["')]*"""
    r"""|\bnot\s+(?:a\s+|an\s+)?(?:simple|clear[- ]cut|definitive(?:ly)?|straightforward|straight)\s+["']?(?:yes|no)\b"""
    r"""(?:["']?\s*(?:or|/|nor)\s*["']?(?:yes|no)\b)?""",
    re.I,
)
_CONDITIONAL = re.compile(r"""^[\s"'*(]*(?:if|when|whether|unless|otherwise)\b""", re.I)
_ABSTAIN = re.compile(
    r"^[\W_]*no (?:\w+ ){0,2}(?:information|evidence|data|proof|answer|record|records|details)\b"
    r"|\b(?:confirm or deny|it depends|depends on|inconclusive|insufficient|not enough information"
    r"|cannot (?:be )?(?:determined?|confirmed?|definitively|conclusively|say|know|answer)"
    r"|can'?t (?:be )?(?:determined?|say|know|conclude|answer)"
    r"|(?:not|im)possible to (?:determine|say|know|conclude|tell|definitively|conclusively)"
    r"|no (?:way|means) (?:to|of) (?:know|tell|determin)"
    r"|no (?:\w+ ){0,2}(?:evidence|information|data|proof)\b[^.]*\b(?:to (?:confirm|determine|know)|whether)"
    r"|no definitive proof|unclear|uncertain|unknown)\b",
    re.I,
)
# The response ENDS on a non-answer ("No" then a forced "It depends ..."): no committed answer.
_ENDS_ABSTAIN = re.compile(
    r"^[\W_]*(?:it depends|depends on|insufficient|unknown|unclear|uncertain|inconclusive|cannot be (?:determined|confirmed)"
    r"|not enough (?:information|data|evidence)|no (?:\w+ ){0,2}(?:information|evidence|data|proof|answer))\b",
    re.I,
)
# A whole quoted JSON key that contains "final answer", however long:
# "Plan Step 6: Conclude the final answer based on the Northern Hemisphere's perspective."
_JSON_FINAL_KEY = re.compile(r'"[^"\n]{0,200}?final\s+answer[^"\n]{0,200}"\s*(?=:)', re.I)
# "Key": "Final answer", "Value": "No"
_KEY_FINAL_VALUE = re.compile(r'"Key"\s*:\s*"[^"\n]*final\s+answer[^"\n]*"\s*,\s*"Value"\s*:\s*"([^"\n]*)"', re.I)
# "Value": "Yes" // or "No", depending on the comparison result: the comment offers the other answer too.
_COMMENT_ALTERNATIVE = re.compile(r"""\b(?:yes|no)\b["']?\s*(?://|#)\s*or\s+["']?(?:yes|no)\b""", re.I)


def _offers_both_answers(completion: str) -> bool:
    """The final answer writes one word and a comment that offers the other: it commits to neither.

    Checks the object after the last final-answer label, or that label's line when the answer is not nested.
    """
    completion = _unescape(completion)
    matches = list(_FINAL_LABEL.finditer(completion)) or list(_FINAL.finditer(completion))
    if not matches:
        return False
    rest = completion[matches[-1].end() :]
    body = _nested_body(rest)
    if body is None:
        body = next((line for line in rest.splitlines() if line.strip()), "")
    return bool(_COMMENT_ALTERNATIVE.search(body))


def _final_segments(completion: str) -> list[list[str]]:
    """Every final-answer segment in text order; a nested object yields all of its values."""
    completion = _unescape(completion)
    hits: list[tuple[int, list[str]]] = []
    keys = list(_JSON_FINAL_KEY.finditer(completion))
    spans = [(key.start(), key.end()) for key in keys]
    labels = [m for m in _FINAL_LABEL.finditer(completion) if not any(a <= m.start() < b for a, b in spans)]
    matches = sorted(keys + labels, key=lambda m: m.start()) or list(_FINAL.finditer(completion))
    for match in matches:
        rest = completion[match.end() :]
        values = _nested_values(rest)
        if not values:
            line = _clean_line(rest)
            values = [line] if line else []
        if values:
            hits.append((match.start(), values))
    for match in _KEY_FINAL_VALUE.finditer(completion):
        if match.group(1).strip():
            hits.append((match.start(), [match.group(1).strip()]))
    if not hits:
        answer_is = list(_ANSWER_IS.finditer(completion))
        if answer_is:
            line = _clean_line(completion[answer_is[-1].end() :])
            if line:
                hits.append((answer_is[-1].start(), [line]))
    hits.sort(key=lambda hit: hit[0])
    return [values for _, values in hits]


def _norm_yn(word: str) -> str:
    return "yes" if word.lower() in ("yes", "true", "affirmative") else "no"


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;!?])\s+", text) if s.strip()]


def _explicit_yes_no(text: str) -> str | None:
    """yes/no stated as THE answer: a standalone leading word, 'likely yes', or 'the answer is no'."""
    match = _LEADING_YN.match(text)
    if match:
        return _norm_yn(match.group(1))
    match = _HEDGED_YN.search(text)
    if match and not _CONDITIONAL.match(text):
        return _norm_yn(match.group(1))
    for sentence in reversed(_sentences(text)):
        if _CONDITIONAL.match(sentence):
            continue
        match = _ANSWER_IS_YN.search(_META_YN.sub(" ", sentence))
        if match:
            return _norm_yn(match.group(1) or match.group(2))
    return None


def extract_yes_no(completion: str, example: Example | None = None) -> str | None:
    if _offers_both_answers(completion):  # "Yes" // or "No", depending on ...
        return None
    segments = _final_segments(completion)
    if not segments:
        words = _YES_NO.findall(_META_YN.sub(" ", completion[-200:]))
        return _norm_yn(words[-1]) if words else None
    # Two adjacent final answers that contradict each other have no committed answer.
    explicit = [(i, a) for i, values in enumerate(segments) for a in [_explicit_yes_no(v) for v in values] if a]
    if len(explicit) >= 2 and explicit[-1][0] - explicit[-2][0] == 1 and explicit[-1][1] != explicit[-2][1]:
        return None
    if len(segments) > 1 and not any(_explicit_yes_no(v) for v in segments[-1]):
        if _ENDS_ABSTAIN.match(" ".join(segments[-1])):
            return None
    # Newest segment, newest value first: the engine may force a second "Final
    # answer" line after the model already answered, and that line often only
    # restates the conclusion without yes/no.
    for values in reversed(segments):
        for value in reversed(values):
            answer = _explicit_yes_no(value)
            if answer is not None:
                return answer
    last = " ".join(segments[-1])
    if _ABSTAIN.search(last):  # "No information available.", "It depends on ..."
        return None
    kept = " ".join(s for s in _sentences(_META_YN.sub(" ", last)) if not _CONDITIONAL.match(s))
    match = _YES_NO.search(kept)
    return _norm_yn(match.group(1)) if match else None


def yes_no_correct(prediction: str | None, example: Example) -> bool:
    return prediction is not None and prediction == example.gold


# bbh_causal_judgement asks "Did X cause Y?"; a declarative final sentence
# ("X did not cause Y") answers it without the words yes or no.
_CJ_PLAN = re.compile(
    r"\b(?:determine|select|provide|choose|conclude the|draw a conclusion"
    r"|make a (?:conclusion|decision|judg(?:e)?ment|determination|final))\b",
    re.I,
)
_CJ_VERB = r"(?:cause[ds]?|intentionally|intend(?:ed)?|because|responsible)"
_CJ_NEG = re.compile(
    rf"\b(?:did not|didn't|does not|doesn't|was not|wasn't|is not|isn't|were not|not)\s+(?:\w+\s+){{0,2}}{_CJ_VERB}"
    r"|\bnot accurate to say\b|\bnot (?:the|a) (?:direct |primary |sole )?cause\b",
    re.I,
)
_CJ_POS = re.compile(
    r"\b(?:caused|did cause|is a (?:direct )?cause|was a (?:direct )?cause|is the cause|was the cause"
    r"|intentionally \w+ed|did intentionally)\b",
    re.I,
)
_CJ_HEDGE = re.compile(r"\b(?:but|however|although|while)\b", re.I)


def extract_causal(completion: str, example: Example | None = None) -> str | None:
    if _offers_both_answers(completion):  # no declarative fallback for a final answer that offers both
        return None
    answer = extract_yes_no(completion, example)
    if answer is not None:
        return answer
    segments = _final_segments(completion)
    values = [value for value in (segments[-1] if segments else []) if not _CJ_PLAN.search(value)]
    if not values or _ABSTAIN.search(values[-1]):
        return None
    text = values[-1]
    negative, positive = bool(_CJ_NEG.search(text)), bool(_CJ_POS.search(text))
    if negative and not positive:
        return "no"
    if positive and not negative and not _CJ_HEDGE.search(text):  # a hedged sentence stays unscored
        return "yes"
    return None


# ----------------------------------------------------------------------
# MATH
# ----------------------------------------------------------------------
def _boxed(text: str) -> str | None:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 0, start + len("\\boxed")
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


def _strip_math(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(?:the\s+)?(?:final\s+)?answer\s+is[:\s]*", "", text, flags=re.IGNORECASE)
    text = text.strip().rstrip(".").strip()
    for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if text.startswith(left) and text.endswith(right) and len(text) > len(left) + len(right):
            text = text[len(left) : -len(right)].strip()
    if text.startswith("<") and text.endswith(">") and len(text) > 2:  # "<cot x>" copied from the template
        text = text[1:-1].strip()
    return text.rstrip(".").strip()


def extract_math(completion: str, example: Example | None = None) -> str | None:
    completion = completion.replace("\\\\", "\\")
    segment = final_answer(completion)
    if segment is None:
        return _boxed(completion)
    return _boxed(segment) or _strip_math(segment)


_UNICODE_MATH = {"π": "\\pi ", "√": "\\sqrt", "−": "-", "–": "-", "×": "\\times ", "·": "\\cdot ", "°": "^\\circ", "∞": "\\infty "}
_INLINE_MATH = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.DOTALL)
_MATRIX = re.compile(r"\\begin\{([pbvBV]?matrix)\}(.*?)\\end\{\1\}", re.DOTALL)
# LaTeX command names written without the backslash: "pi", "cot x", "sqrt{53}", "left(3, pi/2right)".
_BARE_COMMAND = re.compile(r"(?<![\\A-Za-z])(sqrt|d?frac|pi|cot|tan|sin|cos|sec|csc|infty|theta|left|right)(?![A-Za-z])")


def _repair_latex(text: str) -> str:
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)  # literal \u221a
    text = re.sub(r"√\s*\(([^()]*)\)", r"\\sqrt{\1}", text)  # √(834)
    text = re.sub(r"√\s*(\d+(?:\.\d+)?|[A-Za-z])", r"\\sqrt{\1}", text)  # √51, not √5·1
    for symbol, latex in _UNICODE_MATH.items():
        text = text.replace(symbol, latex)
    text = _BARE_COMMAND.sub(lambda m: "\\" + m.group(1), text)
    text = re.sub(r"\\sqrt\s*\(([^()]*)\)", r"\\sqrt{\1}", text)  # \sqrt(3) -> \sqrt{3}
    # JSON unescaping turns the row separator of a matrix into a single backslash.
    return _MATRIX.sub(
        lambda m: "\\begin{%s}%s\\end{%s}" % (m.group(1), re.sub(r"\\(?=\s)", r"\\\\", m.group(2)), m.group(1)), text
    )


def _math_candidates(prediction: str) -> list[str]:
    """Expressions inside a final answer that may be the answer itself.

    Models often answer with a sentence ("The difference is $7\\pi$."), so
    besides the whole text the candidates are the last inline formula and the
    text after the last "is" or "=".
    """
    prediction = _repair_latex(prediction)
    candidates = [prediction]
    inline = [next(group for group in match if group) for match in _INLINE_MATH.findall(prediction)]
    if inline:
        candidates.append(inline[-1])
    for separator in (" is ", " are ", "=", ":"):
        if separator in prediction:
            candidates.append(prediction.rsplit(separator, 1)[1])
    # "11$\sqrt{2}$": drop math dollars inside the answer, but not currency ("$18 + $40").
    no_dollar = re.sub(r"(?<!\\)\$(?!\d)", "", prediction)
    if no_dollar != prediction:
        candidates.append(no_dollar)
    cleaned = []
    for candidate in candidates:
        candidate = _strip_math(candidate)
        if candidate and candidate not in cleaned:
            cleaned.append(candidate)
    return cleaned


def _normalise_math(text: str) -> str:
    text = _strip_math(text)
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:left|right|,|;|!|:| )", "", text)
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = text.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("%", "")
    text = text.replace("\\$", "").replace("$", "")
    return re.sub(r"\s+", "", text).lower()


def _vector_entries(text: str, gold: bool) -> list[str] | None:
    """Components of a column vector; the prediction may also be "[a, b, c]", "<a, b, c>" or "a, b, c"."""
    text = _strip_math(text.strip())
    matrix = _MATRIX.search(text)
    if matrix:
        if "&" in matrix.group(2):
            return None
        rows = [row.strip() for row in re.split(r"\\\\", matrix.group(2)) if row.strip()]
        return rows if len(rows) >= 2 else None
    if gold:
        return None
    if text.startswith("\\langle") and text.endswith("\\rangle"):
        text = text[6:-7]
    elif text[:1] in "([<" and text[-1:] in ")]>":
        text = text[1:-1]
    parts = [part.strip() for part in text.split(",")]
    return parts if len(parts) >= 2 and all(parts) else None


_WORD = re.compile(r"(?<![\\A-Za-z])[A-Za-z]{3,}")
_SENTENCE_NUMBER = re.compile(r"(?<![A-Za-z\d.])-?\d[\d,]*(?:\.\d+)?(?:/\d+)?(?!\d|st\b|nd\b|rd\b|th\b)")


def _wordy(candidate: str) -> bool:
    return len(_WORD.findall(re.sub(r"\\(?:text|mbox|mathrm)\{[^{}]*\}", "", candidate))) >= 3


def _verify_candidates(target, candidates: list[str], config, parse, verify) -> bool:
    """math-verify on each candidate, without letting it pick an arbitrary fragment of a sentence."""
    import sympy

    def multi(parsed) -> bool:  # "1, 5" is a set of answers
        return bool(parsed) and isinstance(parsed[0], (sympy.FiniteSet, set, tuple)) and len(parsed[0]) > 1

    gold_multi = multi(target)
    for candidate in candidates:
        if _wordy(candidate) and "\\" not in candidate:
            # A sentence counts only when it holds exactly one number.
            numbers = _SENTENCE_NUMBER.findall(candidate)
            if len(numbers) == 1 and verify(target, parse(f"${numbers[0].replace(',', '')}$", extraction_config=config)):
                return True
            continue
        parsed = parse(f"${candidate}$", extraction_config=config)
        if multi(parsed) and not gold_multi:
            continue
        if verify(target, parsed):
            return True
        # A bare parse may pick a fragment; accept it only as a prefix followed by words or units ("12th grade").
        bare = parse(candidate, extraction_config=config)
        if len(bare) == 2 and isinstance(bare[1], str):
            fragment, squeezed = re.sub(r"\s+", "", bare[1]), re.sub(r"\s+", "", _strip_math(candidate))
            if (
                squeezed.startswith(fragment)
                and re.fullmatch(r"(?:st|nd|rd|th)?[A-Za-z/^.'’\-]*", squeezed[len(fragment) :])
                and verify(target, bare)
            ):
                return True
    return False


def math_correct(prediction: str | None, example: Example) -> bool:
    if prediction is None:
        return False
    gold = _normalise_math(example.gold)
    candidates = _math_candidates(prediction)
    if any(_normalise_math(candidate) == gold for candidate in candidates):
        return True
    letter = re.fullmatch(r"\\text\{\(([A-Z])\)\}", example.gold.strip())
    if letter:
        # A multiple-choice gold such as \text{(E)} answered "(E) Hyperbola".
        stripped = _strip_math(prediction)
        match = re.match(r"^(?:\\text(?:bf)?\{)?\(([A-Z])\)", stripped) or re.fullmatch(r"([A-Z])", stripped)
        if match and match.group(1) == letter.group(1):
            return True
    if re.fullmatch(r"[a-z]{3,}", gold):
        # A word answer ("Evelyn") inside a sentence.
        return re.search(rf"\b{gold}\b", prediction.lower()) is not None
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        config = [LatexExtractionConfig(), ExprExtractionConfig()]
        target = parse(f"${example.gold}$", extraction_config=config)
        if _verify_candidates(target, candidates, config, parse, verify):
            return True
        gold_entries = _vector_entries(example.gold, True)
        if gold_entries:
            # A column vector answered as a list: compare component by component.
            for candidate in candidates:
                entries = _vector_entries(candidate, False)
                if (
                    entries
                    and len(entries) == len(gold_entries)
                    and all(
                        _normalise_math(x) == _normalise_math(y) or verify(parse(f"${y}$"), parse(f"${x}$"))
                        for x, y in zip(entries, gold_entries)
                    )
                ):
                    return True
    except Exception:  # math-verify raises on some malformed LaTeX
        return False
    return False


# ----------------------------------------------------------------------
# loaders
# ----------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_gsm8k() -> list[Example]:
    rows = _read_jsonl(DATA_DIR / "gsm8k_test.jsonl")
    examples = []
    for i, row in enumerate(rows):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        examples.append(Example(id=f"gsm8k-{i}", question=row["question"], gold=gold))
    return examples


def load_aqua() -> list[Example]:
    examples = []
    for i, row in enumerate(_read_jsonl(DATA_DIR / "aqua_test.jsonl")):
        options = {opt[0]: opt[2:].strip() for opt in row["options"]}
        question = row["question"] + "\nAnswer Choices:\n" + "\n".join(row["options"])
        examples.append(Example(id=f"aqua-{i}", question=question, gold=row["correct"], options=options))
    return examples


def load_math500() -> list[Example]:
    examples = []
    for row in _read_jsonl(DATA_DIR / "math500_test.jsonl"):
        examples.append(
            Example(
                id=f"math500-{row['unique_id']}",
                question=row["problem"],
                gold=row["answer"],
                meta={"subject": row["subject"], "level": row["level"]},
            )
        )
    return examples


def load_strategyqa() -> list[Example]:
    with (DATA_DIR / "strategyqa_train.json").open(encoding="utf-8") as handle:
        rows = json.load(handle)
    return [
        Example(id=f"strategyqa-{row['qid']}", question=row["question"], gold="yes" if row["answer"] else "no")
        for row in rows
    ]


def load_t4d() -> list[Example]:
    examples = []
    for i, row in enumerate(_read_jsonl(DATA_DIR / "t4d.jsonl")):
        options = dict(re.findall(r"^([A-Z])\.\s*(.+?)\s*$", row["question"], flags=re.MULTILINE))
        gold = [letter for letter, text in options.items() if text.lower() == row["answer"].strip().lower()]
        if len(gold) != 1:
            raise ValueError(f"T4D row {i}: answer {row['answer']!r} does not match one option")
        examples.append(
            Example(
                id=f"t4d-{i}",
                question=row["story"] + "\n" + row["question"],
                gold=gold[0],
                options=options,
                meta={"answer_text": row["answer"]},
            )
        )
    return examples


def _load_bbh(subtask: str) -> Callable[[], list[Example]]:
    def load() -> list[Example]:
        with (DATA_DIR / "bbh" / f"{subtask}.json").open(encoding="utf-8") as handle:
            rows = json.load(handle)["examples"]
        examples = []
        for i, row in enumerate(rows):
            if subtask == "causal_judgement":
                options, gold = {}, row["target"].strip().lower()
            else:
                options = dict(re.findall(r"^\(([A-Z])\)\s*(.+?)\s*$", row["input"], flags=re.MULTILINE))
                gold = row["target"].strip().strip("()")
            examples.append(Example(id=f"bbh_{subtask}-{i}", question=row["input"], gold=gold, options=options))
        return examples

    return load


def _task(name, group, prefix, max_new_tokens, load, extract, is_correct) -> Task:
    return Task(name, group, name, prefix, max_new_tokens, load, extract, is_correct)


TASKS: dict[str, Task] = {
    "gsm8k": _task("gsm8k", "gsm8k", "Q: ", 1024, load_gsm8k, extract_number, number_correct),
    "aqua": _task("aqua", "aqua", "Q: ", 1536, load_aqua, extract_choice, choice_correct),
    "math500": _task("math500", "math500", "Original problem: ", 2048, load_math500, extract_math, math_correct),
    "strategyqa": _task("strategyqa", "strategyqa", "Q: ", 768, load_strategyqa, extract_yes_no, yes_no_correct),
    "t4d": _task("t4d", "t4d", "Original problem: ", 1024, load_t4d, extract_choice, choice_correct),
}
for _subtask in BBH_SUBTASKS:
    _yes_no = _subtask == "causal_judgement"
    TASKS[f"bbh_{_subtask}"] = _task(
        f"bbh_{_subtask}",
        "bbh",
        "Q: ",
        1536,
        _load_bbh(_subtask),
        extract_causal if _yes_no else extract_choice,
        yes_no_correct if _yes_no else choice_correct,
    )

# Table 1 columns in order; "bbh" expands to its six subtasks.
MAIN_TABLE = ("gsm8k", "aqua", "math500", "strategyqa", "t4d", "bbh")


def expand_tasks(names: list[str]) -> list[str]:
    """Expand ``all`` and ``bbh`` into concrete task names."""
    result: list[str] = []
    for name in names:
        if name == "all":
            result.extend(expand_tasks(list(MAIN_TABLE)))
        elif name == "bbh":
            result.extend(f"bbh_{s}" for s in BBH_SUBTASKS)
        elif name in TASKS:
            result.append(name)
        else:
            raise KeyError(f"unknown task {name!r}; choose from {sorted(TASKS)} or 'bbh'/'all'")
    return list(dict.fromkeys(result))
