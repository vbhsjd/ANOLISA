import re
from typing import List

from agent_sec_cli.code_scanner.errors import ErrRegexCompile
from agent_sec_cli.code_scanner.models import Finding, Language, RuleDefinition


def _find_closing_quote(
    code: str, start: int, quote: str, *, escape_in_single: bool, triple: bool
) -> int:
    """Return index immediately after matching closing quote, or -1."""
    allow_escape = quote == '"' or escape_in_single
    delim = quote * 3 if triple else quote
    i = start + len(delim)
    n = len(code)
    while i < n:
        ch = code[i]
        if allow_escape and ch == "\\" and i + 1 < n:
            i += 2
            continue
        if code.startswith(delim, i):
            return i + len(delim)
        i += 1
    return -1


def _split_segments(code: str, language: Language) -> list[str]:
    """Split *code* on unquoted command separators (``;``, ``\\n``, ``|``, ``&&``).

    Separators inside matched single- or double-quoted strings do not split a
    segment, so commands like ``sed -i 's|a|b|' /etc/shadow`` or
    ``tar -czf "a|b.tgz" /etc/shadow`` stay intact for target matching.
    Unquoted ``#`` comments run until newline so apostrophes in comments do not
    merge adjacent lines.
    """
    escape_in_single = language == Language.PYTHON
    segments: list[str] = []
    start = 0
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "\\" and i + 1 < n and code[i + 1] != "\n":
            i += 2
            continue
        if ch == "#" and (
            language == Language.PYTHON or i == 0 or code[i - 1] in " \t\n;|&("
        ):
            nl = code.find("\n", i + 1)
            if nl == -1:
                break
            segments.append(code[start:nl])
            i = nl + 1
            start = i
            continue
        if ch in ("'", '"'):
            triple = language == Language.PYTHON and code.startswith(ch * 3, i)
            end_quote = _find_closing_quote(
                code, i, ch, escape_in_single=escape_in_single, triple=triple
            )
            if end_quote != -1:
                i = end_quote
                continue
            i += 1
            continue
        if ch in (";", "\n", "|"):
            segments.append(code[start:i])
            i += 1
            start = i
            continue
        if ch == "&" and i + 1 < n and code[i + 1] == "&":
            segments.append(code[start:i])
            i += 2
            start = i
            continue
        i += 1
    segments.append(code[start:])
    return segments


def _normalize_python_parens(code: str) -> str:
    """Collapse newlines inside parentheses into spaces.

    Python allows implicit line continuation inside ``()``.  Multi-line
    calls such as ``open(\n    '/etc/shadow'\n)`` must be treated as a
    single logical line so that segment-level matching can see both the
    function call and its arguments together.
    """
    result, depth = [], 0
    for ch in code:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        if ch == "\n" and depth > 0:
            result.append(" ")
        else:
            result.append(ch)
    return "".join(result)


# Characters that keep their shell meaning, so a backslash or quote pair
# around them is not just splitting a word (mirrors V2 ``engine.rs``).
_SHELL_SPECIAL = frozenset(";|&<>()$`\\'\"*?[]#~")


def _is_shell_special_or_whitespace(ch: str) -> bool:
    return ch.isspace() or ch in _SHELL_SPECIAL


def _consume_ansi_c_quoted(code: str, start: int, out: list[str]) -> int:
    """Copy a ``$'...'`` string verbatim and return the index after it."""
    out.append("$'")
    i = start + 2
    while i < len(code):
        c = code[i]
        out.append(c)
        i += 1
        if c == "\\" and i < len(code):
            out.append(code[i])
            i += 1
        elif c == "'":
            break
    return i


def _consume_quoted_literal(code: str, start: int, quote: str, out: list[str]) -> int:
    """Unwrap a quote pair that only glues a word together.

    The quotes are dropped when the closed literal contains no shell special
    character or whitespace; otherwise the text is copied unchanged.
    """
    buf: list[str] = []
    j = start + 1
    closed = False
    while j < len(code):
        c = code[j]
        if c == quote:
            closed = True
            j += 1
            break
        if quote == '"' and c == "\\" and j + 1 < len(code):
            nxt = code[j + 1]
            if nxt == "\n":
                j += 2
                continue
            if nxt == "\r" and j + 2 < len(code) and code[j + 2] == "\n":
                j += 3
                continue
            buf.append(c)
            buf.append(nxt)
            j += 2
            continue
        buf.append(c)
        j += 1
    literal = "".join(buf)
    if closed and not any(_is_shell_special_or_whitespace(c) for c in literal):
        out.append(literal)
    else:
        out.append(quote)
        out.append(literal)
        if closed:
            out.append(quote)
    return j


def _normalize_bash_lexical(code: str) -> str:
    """Undo POSIX lexical obfuscation that leaves a Bash command unchanged.

    Removes ``\\<newline>`` continuations, backslashes before ordinary
    characters (``c\\u\\r\\l``) and quote pairs that only split a word
    (``c'ur'l``, ``/etc/'shadow'``).  Comments and ``$'...'`` strings are
    copied as written.  This is a port of V2's ``normalize_bash_lexical``.
    """
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        at_comment_start = i == 0 or code[i - 1].isspace() or code[i - 1] in ";|&("
        if ch == "#" and at_comment_start:
            while i < n and code[i] != "\n":
                out.append(code[i])
                i += 1
            if i < n:
                out.append("\n")
                i += 1
            continue
        if ch == "$" and i + 1 < n and code[i + 1] == "'":
            i = _consume_ansi_c_quoted(code, i, out)
            continue
        if ch == "\\":
            if i + 1 < n:
                nxt = code[i + 1]
                if nxt == "\n":
                    i += 2
                    continue
                if nxt == "\r" and i + 2 < n and code[i + 2] == "\n":
                    i += 3
                    continue
                if _is_shell_special_or_whitespace(nxt):
                    out.append("\\")
                out.append(nxt)
                i += 2
                continue
            out.append("\\")
            i += 1
            continue
        if ch in ("'", '"'):
            i = _consume_quoted_literal(code, i, ch, out)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _match_with_targets(
    code: str, rule: RuleDefinition, language: Language
) -> list[str]:
    """Segment-level matching for rules with *target_regexes*.

    Splits *code* by unquoted command separators (``;``, ``\n``, ``|``, ``&&``),
    then checks each segment for **both** the main regex and at least one
    target regex.  Returns a list of matched segments (empty = no match).

    For Python code, parenthesised newlines are first collapsed so that
    multi-line function calls stay within a single segment.
    """
    if language == Language.PYTHON:
        code = _normalize_python_parens(code)
    segments = _split_segments(code, language)
    try:
        main_pat = re.compile(rule.regex)
        target_pats = [re.compile(t) for t in rule.target_regexes]  # type: ignore[union-attr]
    except re.error:
        raise ErrRegexCompile(rule.rule_id)
    evidence: list[str] = []
    for seg in segments:
        m = main_pat.search(seg)
        if m and any(tp.search(seg, m.start() + 1) for tp in target_pats):
            evidence.append(seg.strip())
    return evidence


def _match_rule(code: str, rule: RuleDefinition, language: Language) -> list[str]:
    """Return the evidence *rule* produces for *code* (empty = no match)."""
    if rule.target_regexes:
        return _match_with_targets(code, rule, language)
    try:
        pattern = re.compile(rule.regex)
    except re.error:
        raise ErrRegexCompile(rule.rule_id)
    return [m.group() for m in pattern.finditer(code)]


def run_regex_rules(
    code: str, rules: List[RuleDefinition], language: Language
) -> List[Finding]:
    """Run all regex rules against *code* and return findings.

    Each rule that matches produces exactly one :class:`Finding` whose
    ``evidence`` list contains every matched substring.

    For Bash, rules also run on a lexically normalized copy of *code* (see
    :func:`_normalize_bash_lexical`); its matches are appended to the
    evidence of the original text without duplicates.
    """
    normalized = None
    if language == Language.BASH and any(c in code for c in "\\'\""):
        normalized = _normalize_bash_lexical(code)
        if normalized == code:
            normalized = None
    findings: List[Finding] = []
    for rule in rules:
        evidence = _match_rule(code, rule, language)
        if normalized is not None:
            seen = set(evidence)
            for item in _match_rule(normalized, rule, language):
                if item not in seen:
                    seen.add(item)
                    evidence.append(item)
        if not evidence:
            continue
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                severity=rule.severity,
                desc_zh=rule.desc_zh,
                desc_en=rule.desc_en,
                evidence=evidence,
            )
        )
    return findings
