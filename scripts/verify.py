"""Versioned, strict final-box math grader for the baseline pilot."""
import re
from dataclasses import dataclass
from math_verify import LatexExtractionConfig, parse, verify
from math_verify.errors import TimeoutException

GRADER_VERSION = 'last-complete-box-no-fallback-v1'
BOX_START = re.compile(r'\\boxed\s*\{')


def _escaped(text, i):
    n = 0
    i -= 1
    while i >= 0 and text[i] == '\\':
        n += 1
        i -= 1
    return n % 2 == 1


def last_boxed(text):
    """Return the last explicit box; never fall back to an earlier completed box."""
    starts = [m for m in BOX_START.finditer(text) if not _escaped(text, m.start())]
    if not starts:
        return None, 'no_box', 0
    m = starts[-1]
    begin = m.end(); depth = 1
    for i in range(begin, len(text)):
        c = text[i]
        if c == '{' and not _escaped(text, i):
            depth += 1
        elif c == '}' and not _escaped(text, i):
            depth -= 1
            if depth == 0:
                value = text[begin:i].strip()
                return (value, 'ok', len(starts)) if value else (None, 'empty_box', len(starts))
    return None, 'incomplete_box', len(starts)


@dataclass
class ParsedAnswer:
    latex: str | None
    parsed: list
    status: str
    box_count: int


def parse_final_answer(text):
    latex, status, count = last_boxed(text)
    if status != 'ok':
        return ParsedAnswer(latex, [], status, count)
    try:
        parsed = parse(r'\boxed{' + latex + '}',
                       extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
                       extraction_mode='first_match', fallback_mode='no_fallback',
                       parsing_timeout=5, raise_on_error=True)
    except TimeoutException:
        return ParsedAnswer(latex, [], 'parse_timeout', count)
    except Exception:
        return ParsedAnswer(latex, [], 'parse_error', count)
    return ParsedAnswer(latex, parsed, 'ok' if parsed else 'unparseable', count)


def grade(gold, completion):
    pred = parse_final_answer(completion)
    out = {'answer_latex': pred.latex, 'answer_status': pred.status, 'answer_box_count': pred.box_count,
           'correct': None, 'grade_status': 'unresolved'}
    if gold.status != 'ok':
        out['grade_status'] = 'ungradable_reference'
        return out
    if pred.status in ('no_box', 'empty_box', 'incomplete_box'):
        out.update(correct=False, grade_status='format_failure')
    elif pred.status == 'ok':
        try:
            out.update(correct=bool(verify(gold.parsed, pred.parsed, timeout_seconds=5, raise_on_error=True)), grade_status='graded')
        except (TimeoutException, Exception):
            out['grade_status'] = 'verify_error'
    else:
        # Parsing uncertainty is not silently turned into a wrong mathematical answer.
        out['grade_status'] = pred.status
    return out
