"""Keep download credentials out of URLs, external commands, and persisted state."""

from __future__ import annotations

import re
from typing import Iterable, Optional
from urllib.parse import unquote_plus, urlsplit, urlunsplit

# Account credentials. Presigned CDN parameters (X-Amz-Signature, X-Amz-Security-Token,
# Signature, sig, etc.) are independent and must remain byte-for-byte unchanged.
CREDENTIAL_QUERY_PARAMS = {
    "token",
    "api_key",
    "apikey",
    "api-key",
    "access_token",
    "auth_token",
    "hf_token",
    "civitai_token",
    "authorization",
}


def is_safe_auth_url(url: str, hosts: Iterable[str]) -> bool:
    """True only for default-port HTTPS URLs on one of the given official hosts."""
    if not url or chr(92) in url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        return False
    try:
        parsed = urlsplit(url)
        port = parsed.port
        return (
            parsed.scheme.lower() == "https"
            and (parsed.hostname or "").lower() in hosts
            and port in (None, 443)
            and parsed.username is None
            and parsed.password is None
        )
    except ValueError:
        return False


def _param_name(part: str) -> str:
    return unquote_plus(part.split("=", 1)[0]).strip().lower()


def extract_url_credentials(url: str) -> list[str]:
    values: list[str] = []
    try:
        parsed = urlsplit(url)
    except ValueError:
        return values
    for section in (parsed.query, parsed.fragment):
        for part in re.split(r"[&;]", section):
            if "=" in part and _param_name(part) in CREDENTIAL_QUERY_PARAMS:
                value = unquote_plus(part.split("=", 1)[1]).strip()
                if value:
                    values.append(value)
    return values


def _strip_section(section: str) -> str:
    pieces = re.split(r"([&;])", section)
    kept: list[str] = []
    changed = False
    separator = ""
    for i in range(0, len(pieces), 2):
        part = pieces[i]
        if _param_name(part) in CREDENTIAL_QUERY_PARAMS:
            changed = True
        else:
            if kept:
                kept.append(separator or "&")
            kept.append(part)
        if i + 1 < len(pieces):
            separator = pieces[i + 1]
    return "".join(kept) if changed else section


def strip_url_credentials(url: str) -> str:
    """Remove account-credential query parameters without re-encoding CDN signatures."""
    if not url or ("?" not in url and "#" not in url and "@" not in url):
        return url
    try:
        parsed = urlsplit(url)
    except ValueError:
        # An unparseable URL must not carry credentials forward.
        return redact_secrets(url)
    query = _strip_section(parsed.query)
    fragment = _strip_section(parsed.fragment)
    netloc = parsed.netloc
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]
    if (query, fragment, netloc) == (parsed.query, parsed.fragment, parsed.netloc):
        return url
    return urlunsplit((parsed.scheme, netloc, parsed.path, query, fragment))


_TEXT_CREDENTIAL_RE = re.compile(
    r"([?&#;])((?:token|api_key|apikey|api-key|access_token|auth_token|hf_token|civitai_token|authorization)=)[^&#\s\"']*",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Authorization\s*[:=]\s*(?:Bearer\s+)?)[^\s,;\"']+", re.IGNORECASE)


def redact_secrets(text: str, secrets: Iterable[Optional[str]] = ()) -> str:
    """Redact credential values from errors and logs."""
    from urllib.parse import quote, quote_plus

    out = text
    for secret in secrets:
        if secret:
            for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
                if variant:
                    out = out.replace(variant, "[REDACTED]")
    out = _TEXT_CREDENTIAL_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", out)
    out = _BEARER_RE.sub(lambda m: f"{m.group(1)}[REDACTED]", out)
    return out
