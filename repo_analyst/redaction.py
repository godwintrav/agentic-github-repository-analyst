"""Mask common credential formats in source while preserving line numbers."""

import re


_REDACTED = "[REDACTED]"
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
_KNOWN_TOKEN = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|"
    r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b"
)
_AUTHORIZATION = re.compile(r"(?i)(\b(?:bearer|basic)[ \t]+)[A-Za-z0-9._~+/=-]{8,}")
_URL_CREDENTIAL = re.compile(r"(://[^\s/:@]+:)[^\s/@]+(?=@)")
_ASSIGNMENT = re.compile(
    r"""(?im)(\b\w*(?:password|passwd|api[_-]?key|access[_-]?token|auth[_-]?token|"""
    r"""secret|private[_-]?key|credentials)\w*["']?[ \t]*[:=][ \t]*)"""
    r"""(?:"(?:\\[^\n]|[^"\\\n])*"|'(?:\\[^\n]|[^'\\\n])*'|[^\s,;#"'\[\]{}()]+)"""
)


def _mask_private_key(match: re.Match[str]) -> str:
    """Replace each line of a private key with a marker and retain the original line breaks."""
    return re.sub(r"[^\n]+", _REDACTED, match[0])


def redact_source(source: str) -> str:
    """Mask recognized credential literals without changing the number of source lines."""
    source = _PRIVATE_KEY.sub(_mask_private_key, source)
    source = _ASSIGNMENT.sub(r"\g<1>" + _REDACTED, source)
    source = _AUTHORIZATION.sub(r"\g<1>" + _REDACTED, source)
    source = _URL_CREDENTIAL.sub(r"\g<1>" + _REDACTED, source)
    return _KNOWN_TOKEN.sub(_REDACTED, source)
