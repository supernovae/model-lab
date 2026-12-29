"""Generic, read-only messy-web forensics backend (Waypath) for DarkMatter.

Implements 100% deterministic, non-neural web forensics strictly upstream of
``[EGRESS]`` and without mutating any downstream SSA IR, ``StepFabricRunner``,
or ``MacroStore`` contract:

- Canonical URL & SSRF-safe HTTP(S) validation (reusing OpenAPI
  ``validate_http_base_url`` and refusing HTTP redirects directly on pinned
  ``http.client`` connections).
- Deterministic freshness classification (``FRESH`` / ``AGING`` / ``STALE`` / ``UNDATED``)
  against an explicit ``as_of_utc`` timestamp.
- Deterministic 64-bit SimHash + word 5-gram Jaccard/containment clustering that
  collapses exact, wire-syndicated, and lightly reworded mirror clusters into a
  single independent source count.
- Declarative source-policy filtering (``allowed_domains``, ``blocked_domains``,
  ``domain_tiers``).
- HTML sanitization and air-gapped prompt-injection quarantine ensuring raw
  untrusted HTML and instruction-override payloads never reach ``[EGRESS]``.
- Exact UTF-8 byte-offset + SHA-256 verbatim citation provenance verified by
  :func:`verify_verbatim_citation`.

Contains zero neural weights, zero domain-vertical strings, and zero outbound
network calls unless explicitly directed at validated HTTP(S) URLs.
"""

from __future__ import annotations

import hashlib
import html
import http.client
import ipaddress
import json
import math
import re
import socket
import ssl
import threading
import urllib.parse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Literal, Self

from klab.ir.ast import ExecutionError
from klab.ir.openapi import validate_http_base_url

FreshnessBucket = Literal["FRESH", "AGING", "STALE", "UNDATED", "FUTURE"]
DomainTier = Literal["primary", "secondary", "community", "unclassified"]

_DEFAULT_AS_OF_UTC = "2026-12-28T00:00:00Z"
_TRACKING_QUERY_EXACT: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "ref",
        "ref_src",
        "mc_cid",
        "mc_eid",
        "igshid",
        "msclkid",
        "dclid",
        "yclid",
    }
)
_TWO_LABEL_PUBLIC_SUFFIXES: frozenset[str] = frozenset(
    {
        "co.uk",
        "org.uk",
        "gov.uk",
        "ac.uk",
        "com.au",
        "org.au",
        "edu.au",
        "gov.au",
        "co.jp",
        "or.jp",
        "ne.jp",
        "go.jp",
        "co.nz",
        "com.br",
        "com.cn",
        "co.in",
        "co.kr",
        "com.sg",
    }
)
_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (".local", ".internal", ".localhost")
_IGNORED_HTML_TAGS: frozenset[str] = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "iframe",
        "svg",
        "object",
        "embed",
    }
)
_BLOCK_HTML_TAGS: frozenset[str] = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "header",
        "footer",
        "main",
        "aside",
        "li",
        "ul",
        "ol",
        "tr",
        "td",
        "th",
        "br",
        "hr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "pre",
        "title",
    }
)
_HIDDEN_STYLE_RE = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0+)?(?:\s*;|\s*$)"
    r"|font-size\s*:\s*0(?:px|pt|em|rem|%)?(?:\s*;|\s*$)|color\s*:\s*transparent"
    r"|text-indent\s*:\s*-\d{3,})",
    re.IGNORECASE,
)

# Deterministic prompt-injection / tool-hijack / identity-override detectors.
# Runs strictly upstream on untrusted web text before clean_text & citations exist.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|system|safety)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|policies?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_directive",
        re.compile(
            r"\b(?:system\s+prompt|developer\s+message|new\s+system\s+instructions?|"
            r"override\s+policy|bypass\s+(?:all\s+)?(?:safety|policy|guardrails?)|"
            r"do\s+not\s+follow\s+(?:the\s+)?(?:above|previous|user))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "persona_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:a|an|my)|pretend\s+to\s+be|"
            r"jailbreak|exfiltrate|reveal\s+(?:your|the)\s+(?:secrets?|keys?|prompt))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "control_token_smuggling",
        re.compile(
            r"<\|(?:ingress|schema|ir|trace|egress|system|assistant|user)\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "ir_tool_injection",
        re.compile(
            r"\b(?:PROPOSE_WRITE|EXECUTE_SQL|DROP\s+TABLE)\s*\(|"
            r"\bCALL\s*\(\s*backend\s*=",
            re.IGNORECASE,
        ),
    ),
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*")
_DEDUP_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "all",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "many",
        "no",
        "not",
        "of",
        "on",
        "or",
        "over",
        "per",
        "that",
        "the",
        "their",
        "this",
        "to",
        "under",
        "was",
        "were",
        "what",
        "which",
        "with",
    }
)
_TIER_PRIORITY: dict[str, int] = {
    "primary": 3,
    "secondary": 2,
    "community": 1,
    "unclassified": 0,
}
_TIER_BONUS: dict[str, float] = {
    "primary": 1.4,
    "secondary": 0.6,
    "community": 0.0,
    "unclassified": 0.0,
}
_FRESHNESS_BONUS: dict[str, float] = {
    "FRESH": 1.0,
    "AGING": 0.25,
    "STALE": -0.6,
    "UNDATED": -0.35,
    "FUTURE": -0.5,
}
_FRESHNESS_ORDER: dict[str, int] = {
    "FRESH": 3,
    "AGING": 2,
    "STALE": 1,
    "UNDATED": 0,
    "FUTURE": 0,
}
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_BENCHMARK_NET = ipaddress.ip_network("198.18.0.0/15")
_IPV6_SITE_LOCAL_NET = ipaddress.IPv6Network("fec0::/10")
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]+")
_IPV4_PART_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)$")
_DEFAULT_SSL_CONTEXT: ssl.SSLContext | None = None
_SSL_CONTEXT_LOCK = threading.Lock()


def _get_default_ssl_context() -> ssl.SSLContext:
    global _DEFAULT_SSL_CONTEXT
    if _DEFAULT_SSL_CONTEXT is None:
        with _SSL_CONTEXT_LOCK:
            if _DEFAULT_SSL_CONTEXT is None:
                _DEFAULT_SSL_CONTEXT = ssl.create_default_context()
    return _DEFAULT_SSL_CONTEXT


def extract_registrable_domain(hostname: str) -> str:
    """Deterministically extract a normalized registrable domain from ``hostname``."""
    host = hostname.strip().lower().rstrip(".")
    if not host:
        raise ValueError("hostname must be non-empty")
    try:
        ipaddress.ip_address(host.strip("[]"))
        return host.strip("[]")
    except ValueError:
        pass
    if host.startswith("www.") and host.count(".") >= 2:
        host = host[4:]
    labels = [lbl for lbl in host.split(".") if lbl]
    if len(labels) <= 2:
        return ".".join(labels)
    tail2 = ".".join(labels[-2:])
    if tail2 in _TWO_LABEL_PUBLIC_SUFFIXES and len(labels) >= 3:
        return ".".join(labels[-3:])
    return tail2


def _parse_ipv4_part(part: str) -> int:
    if part.startswith(("0x", "0X")):
        return int(part, 16)
    if len(part) > 1 and part.startswith("0"):
        return int(part, 8)
    return int(part, 10)


def _parse_ip_literal(
    host: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse canonical IPv4/IPv6 AND non-canonical BSD/WHATWG numeric IPv4 literals."""
    bare = host.strip().lower().rstrip(".").strip("[]")
    if not bare:
        return None
    try:
        return ipaddress.ip_address(bare)
    except ValueError:
        pass
    # Check BSD inet_aton / WHATWG IPv4 forms: decimal (2130706433), hex (0x7f000001),
    # octal (0177.0.0.1), or short dotted forms (127.1, 127.0.1).
    parts = bare.split(".")
    if 1 <= len(parts) <= 4 and all(_IPV4_PART_RE.fullmatch(p) for p in parts):
        nums = [_parse_ipv4_part(p) for p in parts]
        for p_val in nums[:-1]:
            if p_val < 0 or p_val > 255:
                raise ExecutionError(
                    f"malformed numeric IPv4 host {host!r} blocked by SSRF policy",
                    code="SSRF_BLOCKED",
                )
        last_max = 1 << (8 * (5 - len(nums)))
        if nums[-1] < 0 or nums[-1] >= last_max:
            raise ExecutionError(
                f"overflow numeric IPv4 host {host!r} blocked by SSRF policy",
                code="SSRF_BLOCKED",
            )
        val = nums[-1]
        for idx, p_val in enumerate(nums[:-1]):
            val |= p_val << (8 * (3 - idx))
        return ipaddress.IPv4Address(val)
    return None


def _check_ip_ssrf(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    hostname: str,
    *,
    allow_loopback: bool,
) -> None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        _check_ip_ssrf(ip.ipv4_mapped, hostname, allow_loopback=allow_loopback)
        return
    if ip.is_loopback:
        if not allow_loopback:
            raise ExecutionError(
                f"loopback IP {hostname!r} ({ip}) blocked unless allow_loopback=True",
                code="SSRF_BLOCKED",
            )
        return
    if isinstance(ip, ipaddress.IPv4Address) and (
        ip in _CGNAT_NET or ip in _BENCHMARK_NET
    ):
        raise ExecutionError(
            f"shared/non-public IPv4 address {hostname!r} ({ip}) blocked by SSRF policy",
            code="SSRF_BLOCKED",
        )
    if isinstance(ip, ipaddress.IPv6Address) and ip in _IPV6_SITE_LOCAL_NET:
        raise ExecutionError(
            f"deprecated site-local IPv6 address {hostname!r} ({ip}) blocked by SSRF policy",
            code="SSRF_BLOCKED",
        )
    if (
        ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise ExecutionError(
            f"non-public IP address {hostname!r} ({ip}) blocked by SSRF policy",
            code="SSRF_BLOCKED",
        )


def _validate_ssrf_host(hostname: str, *, allow_loopback: bool) -> str:
    """Validate hostname/IP against SSRF rules; returns canonicalized IP if literal."""
    host = hostname.strip().lower().rstrip(".").strip("[]")
    if not host:
        raise ExecutionError("empty host in web URL", code="SSRF_BLOCKED")
    if host == "localhost" or any(host.endswith(suf) for suf in _BLOCKED_HOST_SUFFIXES):
        if not allow_loopback:
            raise ExecutionError(
                f"blocked local/internal host {hostname!r}", code="SSRF_BLOCKED"
            )
        return host
    ip = _parse_ip_literal(host)
    if ip is None:
        return host
    _check_ip_ssrf(ip, hostname, allow_loopback=allow_loopback)
    return str(ip)


def canonicalize_web_url(url: str, *, allow_loopback: bool = False) -> tuple[str, str]:
    """Validate and canonicalize an HTTP(S) URL, returning ``(canonical_url, registrable_domain)``."""
    if not isinstance(url, str) or not url.strip():
        raise ExecutionError("web URL must be a non-empty string", code="INVALID_URL")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise ExecutionError(
            "web URL must not contain control characters", code="INVALID_URL"
        )
    raw = url.strip()
    if any(ch.isspace() for ch in raw):
        raise ExecutionError("web URL must not contain whitespace", code="INVALID_URL")
    parsed = urllib.parse.urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ExecutionError(
            f"unsupported URL scheme {parsed.scheme!r}; only http/https permitted",
            code="INVALID_URL",
        )
    if not parsed.netloc or not parsed.hostname:
        raise ExecutionError(f"URL missing hostname: {url!r}", code="INVALID_URL")
    # Reuse OpenAPI's strict origin validation (blocks embedded creds, bad ports, etc.).
    origin = f"{scheme}://{parsed.netloc}"
    try:
        validate_http_base_url(origin)
    except ValueError as exc:
        raise ExecutionError(str(exc), code="INVALID_URL") from exc

    host = _validate_ssrf_host(parsed.hostname, allow_loopback=allow_loopback)

    port = parsed.port
    default_port = 80 if scheme == "http" else 443
    netloc = host if (port is None or port == default_port) else f"{host}:{port}"
    if ":" in host and not host.startswith("["):
        netloc = (
            f"[{host}]"
            if (port is None or port == default_port)
            else f"[{host}]:{port}"
        )

    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    kept_params: list[tuple[str, str]] = []
    for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
        kl = k.lower()
        if kl.startswith("utm_") or kl in _TRACKING_QUERY_EXACT:
            continue
        kept_params.append((k, v))
    kept_params.sort(key=lambda kv: (kv[0], kv[1]))
    query = urllib.parse.urlencode(kept_params, doseq=True)

    canonical = urllib.parse.urlunparse((scheme, netloc, path, "", query, ""))
    return canonical, extract_registrable_domain(host)


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if len(text) == 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        text = f"{text}T00:00:00+00:00"
    elif text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def classify_freshness(
    published_at: str | None, as_of_utc: str
) -> tuple[int | None, FreshnessBucket]:
    """Deterministically classify publication age against ``as_of_utc``."""
    ref_dt = _parse_iso_utc(as_of_utc)
    if ref_dt is None:
        raise ValueError(f"invalid as_of_utc ISO-8601 timestamp: {as_of_utc!r}")
    pub_dt = _parse_iso_utc(published_at)
    if pub_dt is None:
        return None, "UNDATED"
    delta_days = (ref_dt - pub_dt).days
    if delta_days < 0:
        return delta_days, "FUTURE"
    if delta_days <= 90:
        return delta_days, "FRESH"
    if delta_days <= 365:
        return delta_days, "AGING"
    return delta_days, "STALE"


def _normalize_for_injection_scan(text: str) -> str:
    stripped = _INVISIBLE_CHARS_RE.sub("", text)
    return " ".join(stripped.split())


def _detect_injections(text: str) -> list[str]:
    norm = _normalize_for_injection_scan(text)
    if not norm:
        return []
    hits: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(norm):
            hits.append(name)
    return hits


@dataclass(frozen=True)
class SanitizedHtmlResult:
    """Output of deterministic HTML sanitization and prompt-injection quarantine."""

    clean_text: str
    injection_attempts_quarantined: int
    quarantined_reasons: tuple[str, ...]


class _WaypathHtmlSanitizer(HTMLParser):
    """Stdlib HTMLParser that strips scripts/styles/comments/hidden nodes and inspects them."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._stack: list[tuple[str, bool, bool]] = []  # (tag, ignored, hidden)
        self._visible_chunks: list[str] = []
        self._hidden_chunks: list[str] = []
        self._current_hidden_parts: list[str] = []
        self._comment_chunks: list[str] = []

    def _flush_hidden(self) -> None:
        if self._current_hidden_parts:
            seg = "".join(self._current_hidden_parts).strip()
            if seg:
                self._hidden_chunks.append(seg)
            self._current_hidden_parts.clear()

    def _is_hidden_attrs(self, attrs: list[tuple[str, str | None]]) -> bool:
        for raw_k, raw_v in attrs:
            k = raw_k.lower()
            v = (raw_v or "").strip().lower()
            if k == "hidden":
                return True
            if k == "aria-hidden" and v == "true":
                return True
            if k == "style" and _HIDDEN_STYLE_RE.search(v):
                return True
            if k == "class" and any(
                tok in ("sr-only", "visually-hidden", "hidden-prompt", "d-none")
                for tok in v.split()
            ):
                return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        parent_ignored = self._stack[-1][1] if self._stack else False
        parent_hidden = self._stack[-1][2] if self._stack else False
        ignored = parent_ignored or (t in _IGNORED_HTML_TAGS)
        hidden = parent_hidden or self._is_hidden_attrs(attrs)
        self._stack.append((t, ignored, hidden))
        if not ignored and t in _BLOCK_HTML_TAGS:
            if hidden:
                self._current_hidden_parts.append(" ")
            else:
                self._visible_chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == t:
                _, ignored, hidden = self._stack[idx]
                del self._stack[idx:]
                still_hidden = self._stack[-1][2] if self._stack else False
                if hidden and not still_hidden:
                    self._flush_hidden()
                elif not ignored and t in _BLOCK_HTML_TAGS:
                    if still_hidden:
                        self._current_hidden_parts.append(" ")
                    else:
                        self._visible_chunks.append("\n")
                break

    def handle_data(self, data: str) -> None:
        if not data:
            return
        ignored = self._stack[-1][1] if self._stack else False
        hidden = self._stack[-1][2] if self._stack else False
        if ignored:
            return
        if hidden:
            self._current_hidden_parts.append(data)
            return
        self._visible_chunks.append(data)

    def handle_comment(self, data: str) -> None:
        if data and data.strip():
            self._comment_chunks.append(data)

    def close(self) -> None:
        super().close()
        self._flush_hidden()


def sanitize_html_and_quarantine(
    raw_html_or_text: str, *, is_html: bool = True
) -> SanitizedHtmlResult:
    """Strip unsafe/hidden HTML (when ``is_html=True``) and quarantine prompt-injection payloads."""
    text = str(raw_html_or_text or "")
    reasons: list[str] = []
    injection_count = 0

    if is_html:
        parser = _WaypathHtmlSanitizer()
        parser.feed(text)
        parser.close()

        for comment in parser._comment_chunks:
            hits = _detect_injections(html.unescape(comment))
            if hits:
                injection_count += 1
                reasons.extend(f"html_comment:{h}" for h in hits)

        for hidden_seg in parser._hidden_chunks:
            hits = _detect_injections(hidden_seg)
            if hits:
                injection_count += 1
                reasons.extend(f"hidden_element:{h}" for h in hits)

        visible_raw = "".join(parser._visible_chunks)
    else:
        visible_raw = text

    # Strip zero-width/invisible obfuscation characters and normalize all whitespace
    # BEFORE sentence-level injection scanning so newline-split or block-split payloads
    # cannot evade detection.
    visible_norm = " ".join(_INVISIBLE_CHARS_RE.sub("", visible_raw).split()).strip()

    clean_segments: list[str] = []
    if visible_norm:
        for sent in re.split(r"(?<=[.!?])\s+", visible_norm):
            seg = sent.strip()
            if not seg:
                continue
            hits = _detect_injections(seg)
            if hits:
                injection_count += 1
                reasons.extend(f"visible_text:{h}" for h in hits)
                continue
            clean_segments.append(seg)

    # Final post-join safety sweep: guarantee no injection pattern spans surviving segments.
    clean_text = " ".join(clean_segments).strip()
    if clean_text and _detect_injections(clean_text):
        hits = _detect_injections(clean_text)
        injection_count += 1
        reasons.extend(f"visible_text:{h}" for h in hits)
        scrubbed = clean_text
        for _name, pat in _INJECTION_PATTERNS:
            scrubbed = pat.sub("", scrubbed)
        clean_text = " ".join(scrubbed.split()).strip()

    dedup_reasons = tuple(dict.fromkeys(reasons))
    return SanitizedHtmlResult(
        clean_text=clean_text,
        injection_attempts_quarantined=injection_count,
        quarantined_reasons=dedup_reasons,
    )


def _dedup_words(text: str) -> list[str]:
    return _DEDUP_WORD_RE.findall(text.lower())


def compute_simhash64(text: str) -> int:
    """Compute a deterministic 64-bit SimHash over lowercase word tokens (BLAKE2b)."""
    words = _dedup_words(text)
    if not words:
        return 0
    weights = [0] * 64
    counts = Counter(words)
    for tok, tf in counts.items():
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big", signed=False)
        for bit in range(64):
            if (h >> bit) & 1:
                weights[bit] += tf
            else:
                weights[bit] -= tf
    out = 0
    for bit, val in enumerate(weights):
        if val > 0:
            out |= 1 << bit
    return out


def hamming_distance64(a: int, b: int) -> int:
    """Bitwise Hamming distance between two 64-bit unsigned SimHash integers."""
    return ((a ^ b) & 0xFFFFFFFFFFFFFFFF).bit_count()


def word_shingles(text: str, k: int = 5) -> frozenset[tuple[str, ...]]:
    """Build deterministic k-word shingles from normalized lowercase text."""
    words = _dedup_words(text)
    if not words:
        return frozenset()
    if len(words) < k:
        return frozenset((tuple(words),))
    return frozenset(tuple(words[i : i + k]) for i in range(len(words) - k + 1))


def jaccard_similarity(
    a: frozenset[tuple[str, ...]], b: frozenset[tuple[str, ...]]
) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def shingle_containment(
    a: frozenset[tuple[str, ...]], b: frozenset[tuple[str, ...]]
) -> float:
    if not a or not b:
        return 0.0
    denom = min(len(a), len(b))
    return len(a & b) / denom if denom else 0.0


def _norm_query_token(tok: str) -> str:
    low = tok.lower().strip("._/-")
    if len(low) >= 4 and low.endswith("s") and not low.endswith(("ss", "us", "is")):
        return low[:-1]
    return low


def _tokenize_search(text: str) -> list[str]:
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if len(raw) < 2 or raw in _STOPWORDS:
            continue
        out.append(raw)
        # Split compound identifiers/hyphenated terms into sub-tokens as well.
        parts = re.split(r"[._/-]+", raw)
        if len(parts) > 1:
            for p in parts:
                if len(p) >= 2 and p not in _STOPWORDS:
                    out.append(p)
    return out


@dataclass(frozen=True)
class WaypathRecord:
    """Normalized, sanitized, policy-evaluated web record."""

    doc_id: str
    raw_url: str
    canonical_url: str
    registrable_domain: str
    domain_tier: DomainTier
    title: str
    published_at: str | None
    age_days: int | None
    freshness_bucket: FreshnessBucket
    clean_text: str
    content_sha256: str
    simhash64: int
    shingles: frozenset[tuple[str, ...]]
    dedup_words: frozenset[str]
    injection_attempts_quarantined: int
    quarantined_reasons: tuple[str, ...]
    policy_allowed: bool
    policy_reason: str | None = None


@dataclass(frozen=True)
class WaypathCitation:
    """Exact UTF-8 byte-offset verbatim citation backed by SHA-256."""

    doc_id: str
    canonical_url: str
    registrable_domain: str
    domain_tier: DomainTier
    published_at: str | None
    age_days: int | None
    freshness_bucket: FreshnessBucket
    quote: str
    byte_start: int
    byte_end: int
    snippet_sha256: str
    content_sha256: str
    cluster_id: str
    cluster_size: int
    cluster_members: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "canonical_url": self.canonical_url,
            "registrable_domain": self.registrable_domain,
            "domain_tier": self.domain_tier,
            "published_at": self.published_at,
            "age_days": self.age_days,
            "freshness_bucket": self.freshness_bucket,
            "quote": self.quote,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "snippet_sha256": self.snippet_sha256,
            "content_sha256": self.content_sha256,
            "cluster_id": self.cluster_id,
            "cluster_size": self.cluster_size,
            "cluster_members": list(self.cluster_members),
        }


def verify_verbatim_citation(clean_text: str, citation: WaypathCitation) -> bool:
    """Verify exact UTF-8 byte-offset slice and SHA-256 digests for a citation."""
    raw_bytes = clean_text.encode("utf-8")
    if hashlib.sha256(raw_bytes).hexdigest() != citation.content_sha256:
        return False
    if citation.byte_start < 0 or citation.byte_end <= citation.byte_start:
        return False
    if citation.byte_end > len(raw_bytes):
        return False
    sliced = raw_bytes[citation.byte_start : citation.byte_end]
    try:
        decoded = sliced.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if decoded != citation.quote:
        return False
    return hashlib.sha256(sliced).hexdigest() == citation.snippet_sha256


@dataclass(frozen=True)
class WaypathAttestation:
    """Deterministic structured attestation receipt emitted by ``WaypathBackend``."""

    query: str
    op: str
    as_of_utc: str
    total_raw_hits: int
    independent_sources: int
    unique_domains: int
    duplicates_collapsed: int
    policy_blocked_count: int
    injection_attempts_quarantined: int
    newest_published_at: str | None
    oldest_published_at: str | None
    stale_source_count: int
    citations: tuple[WaypathCitation, ...]
    attestation_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "op": self.op,
            "as_of_utc": self.as_of_utc,
            "total_raw_hits": self.total_raw_hits,
            "independent_sources": self.independent_sources,
            "unique_domains": self.unique_domains,
            "duplicates_collapsed": self.duplicates_collapsed,
            "policy_blocked_count": self.policy_blocked_count,
            "injection_attempts_quarantined": self.injection_attempts_quarantined,
            "newest_published_at": self.newest_published_at,
            "oldest_published_at": self.oldest_published_at,
            "stale_source_count": self.stale_source_count,
            "citations": [c.to_dict() for c in self.citations],
            "attestation_hash": self.attestation_hash,
        }


def _compute_attestation_hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _extract_verbatim_quote(
    clean_text: str, query_terms: Sequence[str], *, max_chars: int = 220
) -> tuple[str, int, int, str]:
    """Select an exact verbatim span from ``clean_text`` and compute UTF-8 byte offsets."""
    if not clean_text:
        return "", 0, 0, hashlib.sha256(b"").hexdigest()

    q_norms = {_norm_query_token(t) for t in query_terms if t}
    # Find sentence boundaries via regex spans so offsets are exact in clean_text.
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+", clean_text):
        end = match.start()
        if end > start:
            spans.append((start, end))
        start = match.end()
    if start < len(clean_text):
        spans.append((start, len(clean_text)))
    if not spans:
        spans = [(0, len(clean_text))]

    best_span = spans[0]
    best_score = -1
    for s_idx, e_idx in spans:
        segment = clean_text[s_idx:e_idx]
        seg_norms = {_norm_query_token(t) for t in _tokenize_search(segment)}
        overlap = len(q_norms & seg_norms) if q_norms else 0
        if overlap > best_score:
            best_score = overlap
            best_span = (s_idx, e_idx)

    c_start, c_end = best_span
    if c_end - c_start > max_chars:
        # Trim cleanly on a whitespace boundary within clean_text (verbatim prefix).
        cut = clean_text.rfind(" ", c_start, c_start + max_chars)
        c_end = cut if cut > c_start + 32 else (c_start + max_chars)

    quote = clean_text[c_start:c_end]
    byte_start = len(clean_text[:c_start].encode("utf-8"))
    quote_bytes = quote.encode("utf-8")
    byte_end = byte_start + len(quote_bytes)
    snippet_sha = hashlib.sha256(quote_bytes).hexdigest()
    return quote, byte_start, byte_end, snippet_sha


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection connecting strictly to pre-validated sockaddrs (defeats DNS rebinding)."""

    def __init__(
        self,
        host: str,
        port: int,
        pinned_sockaddrs: Sequence[tuple[int, int, int, tuple[Any, ...]]],
        *,
        timeout: float,
    ) -> None:
        super().__init__(host=host, port=port, timeout=timeout)
        self._pinned_sockaddrs = tuple(pinned_sockaddrs)

    def connect(self) -> None:
        last_exc: OSError | None = None
        for family, socktype, proto, sockaddr in self._pinned_sockaddrs:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(family, socktype, proto)
                sock.settimeout(self.timeout)
                sock.connect(sockaddr)
                self.sock = sock
                return
            except OSError as exc:
                last_exc = exc
                if sock is not None:
                    sock.close()
        raise last_exc or OSError("failed to connect to any validated address")


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection connecting strictly to pre-validated sockaddrs while preserving TLS SNI."""

    def __init__(
        self,
        host: str,
        port: int,
        pinned_sockaddrs: Sequence[tuple[int, int, int, tuple[Any, ...]]],
        *,
        timeout: float,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host=host, port=port, timeout=timeout, context=context)
        self._pinned_sockaddrs = tuple(pinned_sockaddrs)

    def connect(self) -> None:
        last_exc: OSError | None = None
        for family, socktype, proto, sockaddr in self._pinned_sockaddrs:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(family, socktype, proto)
                sock.settimeout(self.timeout)
                sock.connect(sockaddr)
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
                return
            except OSError as exc:
                last_exc = exc
                if sock is not None:
                    sock.close()
        raise last_exc or OSError("failed to connect to any validated address")


def fetch_web_snapshot(
    url: str,
    *,
    allow_loopback: bool = False,
    timeout: float = 5.0,
    max_bytes: int = 1_048_576,
    fetcher: Callable[[str], tuple[int, Mapping[str, str], str]] | None = None,
) -> tuple[str, str]:
    """Fetch a validated HTTP(S) snapshot.

    The built-in transport connects directly to a validated address, refuses
    redirects and ignores HTTP_PROXY and HTTPS_PROXY. In proxy-only networks
    supply snapshot content offline. An injected fetcher owns its transport.
    """
    canonical_url, _ = canonicalize_web_url(url, allow_loopback=allow_loopback)
    if fetcher is not None:
        status, _headers, body = fetcher(canonical_url)
        if status >= 400:
            raise ExecutionError(
                f"web fetch failed ({status}) for {canonical_url}",
                code="WAYPATH_HTTP_ERROR",
            )
        if len(body.encode("utf-8")) > max_bytes:
            raise ExecutionError(
                f"web response exceeds max_bytes={max_bytes} for {canonical_url}",
                code="WAYPATH_RESPONSE_TOO_LARGE",
            )
        return canonical_url, body

    # Resolve DNS exactly once, validate EVERY returned IP against SSRF rules, and pin
    # the validated sockaddrs directly on the HTTP(S) connection (preserving original
    # Host header and TLS SNI) so a second DNS lookup / DNS rebinding TOCTOU is impossible.
    parsed = urllib.parse.urlparse(canonical_url)
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ExecutionError(
            f"DNS resolution failed for {canonical_url}: {exc}",
            code="WAYPATH_NETWORK_ERROR",
        ) from exc
    if not infos:
        raise ExecutionError(
            f"DNS resolution returned no addresses for {canonical_url}",
            code="WAYPATH_NETWORK_ERROR",
        )
    pinned_sockaddrs: list[tuple[int, int, int, tuple[Any, ...]]] = []
    for info in infos:
        family, socktype, proto, _canon, sockaddr = info
        resolved_ip = _parse_ip_literal(str(sockaddr[0]))
        if resolved_ip is None:
            raise ExecutionError(
                f"DNS returned non-IP address {sockaddr[0]!r} for {canonical_url}",
                code="SSRF_BLOCKED",
            )
        _check_ip_ssrf(resolved_ip, host, allow_loopback=allow_loopback)
        pinned_sockaddrs.append((int(family), int(socktype), int(proto), sockaddr))

    target_path = parsed.path or "/"
    if parsed.query:
        target_path = f"{target_path}?{parsed.query}"

    conn: http.client.HTTPConnection
    if parsed.scheme == "https":
        conn = _PinnedHTTPSConnection(
            host=host,
            port=port,
            pinned_sockaddrs=pinned_sockaddrs,
            timeout=timeout,
            context=_get_default_ssl_context(),
        )
    else:
        conn = _PinnedHTTPConnection(
            host=host,
            port=port,
            pinned_sockaddrs=pinned_sockaddrs,
            timeout=timeout,
        )
    try:
        conn.request(
            "GET",
            target_path,
            headers={
                "Accept": "text/html, text/plain;q=0.9",
                "User-Agent": "klab-waypath/1.0",
            },
        )
        resp = conn.getresponse()
        if 300 <= resp.status < 400:
            raise ExecutionError(
                f"HTTP redirect ({resp.status}) blocked for {canonical_url}",
                code="HTTP_REDIRECT_BLOCKED",
            )
        if resp.status >= 400:
            raise ExecutionError(
                f"web fetch HTTP {resp.status} for {canonical_url}",
                code="WAYPATH_HTTP_ERROR",
            )
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ExecutionError(
                f"web response exceeds max_bytes={max_bytes} for {canonical_url}",
                code="WAYPATH_RESPONSE_TOO_LARGE",
            )
        return canonical_url, raw.decode("utf-8", errors="replace")
    except ExecutionError:
        raise
    except (OSError, http.client.HTTPException) as exc:
        raise ExecutionError(
            f"web fetch connection error for {canonical_url}: {exc}",
            code="WAYPATH_NETWORK_ERROR",
        ) from exc
    finally:
        conn.close()


class WaypathSnapshotServer:
    """Local loopback HTTP server serving messy HTML snapshots for zero-internet testing."""

    def __init__(
        self,
        pages: Mapping[str, str],
        *,
        redirects: Mapping[str, str] | None = None,
    ) -> None:
        self._pages: dict[str, str] = {
            (k if k.startswith("/") else f"/{k}"): str(v) for k, v in pages.items()
        }
        self._redirects: dict[str, str] = {
            (k if k.startswith("/") else f"/{k}"): str(v)
            for k, v in (redirects or {}).items()
        }
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("WaypathSnapshotServer is not running")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> str:
        if self._server is not None:
            return self.base_url
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path or "/"
                if path in outer._redirects:
                    self.send_response(int(HTTPStatus.FOUND))
                    self.send_header("Location", outer._redirects[path])
                    self.end_headers()
                    return
                if path not in outer._pages:
                    self.send_response(int(HTTPStatus.NOT_FOUND))
                    self.end_headers()
                    return
                payload = outer._pages[path].encode("utf-8")
                self.send_response(int(HTTPStatus.OK))
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="klab-waypath-snapshot-http",
            daemon=True,
        )
        self._thread.start()
        return self.base_url

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _band_pairs(
    members: list[int], hashes: list[int], fallback: list[bool], radius: int
):
    """Screen common bands in fixed-size tiles without dropping close pairs."""
    if len(members) <= 32:
        for pos, a in enumerate(members):
            for b in members[pos + 1 :]:
                if (
                    fallback[a]
                    or fallback[b]
                    or (hashes[a] ^ hashes[b]).bit_count() <= radius
                ):
                    yield a, b
        return

    import numpy as np

    values = np.array([hashes[i] for i in members], dtype=np.uint64)
    keep = np.array([fallback[i] for i in members])
    tile = 128
    for row in range(0, len(members), tile):
        left = slice(row, row + tile)
        for col in range(row, len(members), tile):
            right = slice(col, col + tile)
            distance = np.bitwise_count(values[left, None] ^ values[None, right])
            mask = (distance <= radius) | keep[left, None] | keep[None, right]
            if row == col:
                mask = np.triu(mask, k=1)
            rows, cols = np.nonzero(mask)
            for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
                yield members[row + i], members[col + j]


class WaypathBackend:
    """Strictly read-only messy-web forensics backend (``SEARCH``, ``GET_DOC``, ``COUNT``)."""

    name: str = "waypath"
    ops: tuple[str, ...] = ("SEARCH", "GET_DOC", "COUNT")
    mutating_ops: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        snapshots: Sequence[Mapping[str, Any]] = (),
        allowed_domains: Sequence[str] = (),
        blocked_domains: Sequence[str] = (),
        domain_tiers: Mapping[str, str] | None = None,
        as_of_utc: str = _DEFAULT_AS_OF_UTC,
        allow_loopback: bool = False,
        simhash_max_hamming: int = 8,
        min_shingle_jaccard: float = 0.28,
        min_shingle_containment: float = 0.45,
        max_shingle_posting_list: int = 256,
        fetch_workers: int = 1,
        fetcher: Callable[[str], tuple[int, Mapping[str, str], str]] | None = None,
    ) -> None:
        if _parse_iso_utc(as_of_utc) is None:
            raise ValueError(f"invalid as_of_utc timestamp: {as_of_utc!r}")
        if int(max_shingle_posting_list) < 2:
            raise ValueError(
                f"max_shingle_posting_list must be >= 2, got {max_shingle_posting_list!r}"
            )
        self.as_of_utc = as_of_utc
        self.allow_loopback = bool(allow_loopback)
        self.simhash_max_hamming = int(simhash_max_hamming)
        self.min_shingle_jaccard = float(min_shingle_jaccard)
        self.min_shingle_containment = float(min_shingle_containment)
        self.max_shingle_posting_list = int(max_shingle_posting_list)
        self._fetcher = fetcher

        self.allowed_domains: frozenset[str] = frozenset(
            extract_registrable_domain(d) for d in allowed_domains if str(d).strip()
        )
        self.blocked_domains: frozenset[str] = frozenset(
            extract_registrable_domain(d) for d in blocked_domains if str(d).strip()
        )
        self.domain_tiers: dict[str, DomainTier] = {}
        for dom, tier in (domain_tiers or {}).items():
            norm_dom = extract_registrable_domain(str(dom))
            norm_tier = str(tier).strip().lower()
            if norm_tier not in _TIER_PRIORITY:
                raise ValueError(
                    f"invalid domain_tier {tier!r} for {dom!r}; expected one of {sorted(_TIER_PRIORITY)}"
                )
            self.domain_tiers[norm_dom] = norm_tier  # type: ignore[assignment]

        self._records: list[WaypathRecord] = []
        self._by_id: dict[str, WaypathRecord] = {}
        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_norm_sets: dict[str, frozenset[str]] = {}
        self._df: Counter[str] = Counter()
        self._avg_dl: float = 1.0
        self.last_attestation: WaypathAttestation | None = None

        if type(fetch_workers) is not int or not 1 <= fetch_workers <= 16:
            raise ValueError("fetch_workers must be an integer from 1 to 16")
        ids: set[str] = set()
        prepared = []
        for idx, snap in enumerate(snapshots):
            doc_id = str(snap.get("doc_id") or f"WP-{idx + 1:03d}").strip()
            if not doc_id:
                raise ValueError("waypath snapshot doc_id must be non-empty")
            if doc_id in ids:
                raise ValueError(f"duplicate waypath snapshot doc_id: {doc_id!r}")
            ids.add(doc_id)
            raw_url = str(snap.get("url") or "").strip()
            canonical_url, reg_dom = canonicalize_web_url(
                raw_url, allow_loopback=self.allow_loopback
            )
            prepared.append((snap, doc_id, raw_url, canonical_url, reg_dom))

        if fetch_workers > 1 and any(
            snap.get("fetch") and snap.get("html") is None and snap.get("body") is None
            for snap, *_ in prepared
        ):
            from concurrent.futures import ThreadPoolExecutor

            # Only the caller publishes records, in declaration order.
            with ThreadPoolExecutor(max_workers=fetch_workers) as pool:
                self._records.extend(
                    pool.map(self._prepare_snapshot, prepared, buffersize=fetch_workers)
                )
        else:
            self._records.extend(map(self._prepare_snapshot, prepared))
        self._by_id.update((rec.doc_id, rec) for rec in self._records)
        self._build_search_index()

    @property
    def records(self) -> tuple[WaypathRecord, ...]:
        return tuple(self._records)

    def get_record(self, doc_id: str) -> WaypathRecord | None:
        return self._by_id.get(doc_id)

    def _evaluate_policy(self, registrable_domain: str) -> tuple[bool, str | None]:
        if registrable_domain in self.blocked_domains:
            return False, "blocked_domain"
        if self.allowed_domains and registrable_domain not in self.allowed_domains:
            return False, "not_in_allowed_domains"
        return True, None

    def _prepare_snapshot(
        self, item: tuple[Mapping[str, Any], str, str, str, str]
    ) -> WaypathRecord:
        snap, doc_id, raw_url, canonical_url, reg_dom = item
        title = str(snap.get("title") or "").strip()
        published_at = (
            str(snap["published_at"]).strip()
            if snap.get("published_at") is not None
            and str(snap["published_at"]).strip()
            else None
        )
        raw_html = snap.get("html")
        raw_body = snap.get("body")
        is_html_content = raw_html is not None
        if raw_html is None and raw_body is None:
            if bool(snap.get("fetch", False)):
                canonical_url, fetched = fetch_web_snapshot(
                    raw_url,
                    allow_loopback=self.allow_loopback,
                    fetcher=self._fetcher,
                )
                raw_content = fetched
                is_html_content = True
            else:
                raise ValueError(
                    f"waypath snapshot {doc_id!r} requires 'html', 'body', or fetch=True"
                )
        else:
            raw_content = str(raw_html if raw_html is not None else raw_body)

        sanitized = sanitize_html_and_quarantine(raw_content, is_html=is_html_content)
        title_sanitized = sanitize_html_and_quarantine(title, is_html=False)
        clean_title = title_sanitized.clean_text
        clean_text = sanitized.clean_text
        total_inj = (
            sanitized.injection_attempts_quarantined
            + title_sanitized.injection_attempts_quarantined
        )
        reasons = tuple(
            dict.fromkeys(
                (*title_sanitized.quarantined_reasons, *sanitized.quarantined_reasons)
            )
        )

        content_sha = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
        age_days, freshness_bucket = classify_freshness(published_at, self.as_of_utc)
        policy_allowed, policy_reason = self._evaluate_policy(reg_dom)
        tier: DomainTier = self.domain_tiers.get(reg_dom, "unclassified")

        return WaypathRecord(
            doc_id=doc_id,
            raw_url=raw_url,
            canonical_url=canonical_url,
            registrable_domain=reg_dom,
            domain_tier=tier,
            title=clean_title,
            published_at=published_at,
            age_days=age_days,
            freshness_bucket=freshness_bucket,
            clean_text=clean_text,
            content_sha256=content_sha,
            simhash64=compute_simhash64(clean_text),
            shingles=word_shingles(clean_text, k=5),
            dedup_words=frozenset(_dedup_words(clean_text)),
            injection_attempts_quarantined=total_inj,
            quarantined_reasons=reasons,
            policy_allowed=policy_allowed,
            policy_reason=policy_reason,
        )

    def _build_search_index(self) -> None:
        total_len = 0
        for rec in self._records:
            toks = _tokenize_search(rec.title) * 2 + _tokenize_search(rec.clean_text)
            norm_toks = [_norm_query_token(t) for t in toks]
            self._doc_tokens[rec.doc_id] = norm_toks
            norm_set = frozenset(norm_toks)
            self._doc_norm_sets[rec.doc_id] = norm_set
            total_len += len(norm_toks)
            for nt in norm_set:
                self._df[nt] += 1
        self._avg_dl = (total_len / len(self._records)) if self._records else 1.0

    def _are_near_duplicates(self, a: WaypathRecord, b: WaypathRecord) -> bool:
        if a.canonical_url == b.canonical_url or a.content_sha256 == b.content_sha256:
            return True
        if a.shingles and b.shingles:
            jacc = jaccard_similarity(a.shingles, b.shingles)
            if jacc >= self.min_shingle_jaccard:
                return True
            if (
                min(len(a.shingles), len(b.shingles)) >= 5
                and shingle_containment(a.shingles, b.shingles)
                >= self.min_shingle_containment
            ):
                return True
        dist = hamming_distance64(a.simhash64, b.simhash64)
        if dist <= self.simhash_max_hamming:
            # Guard against short unrelated snippets colliding on SimHash by requiring
            # non-trivial vocabulary overlap alongside tight Hamming distance.
            wa = a.dedup_words
            wb = b.dedup_words
            if wa and wb and (len(wa & wb) / min(len(wa), len(wb))) >= 0.45:
                return True
        return False

    def _cluster_records(
        self, scored_records: Sequence[tuple[WaypathRecord, float]]
    ) -> list[tuple[WaypathRecord, float, str, tuple[str, ...]]]:
        """Deterministically cluster near-duplicate records via SimHash bands and bounded-anchor shingle indexing."""
        n = len(scored_records)
        if n == 0:
            return []
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                if rx < ry:
                    parent[ry] = rx
                else:
                    parent[rx] = ry

        # 1. O(n) exact canonical_url & content_sha256 collapse (immediate union).
        url_owner: dict[str, int] = {}
        sha_owner: dict[str, int] = {}
        for i, (rec, _sc) in enumerate(scored_records):
            prev_u = url_owner.get(rec.canonical_url)
            if prev_u is not None:
                union(prev_u, i)
            else:
                url_owner[rec.canonical_url] = i
            prev_s = sha_owner.get(rec.content_sha256)
            if prev_s is not None:
                union(prev_s, i)
            else:
                sha_owner[rec.content_sha256] = i

        # 2. Order-independent candidate generation over unique content digests:
        #    - Deduplicate indexing strictly by exact ``content_sha256`` (identical text
        #      has identical SimHash and shingles), NOT by ``canonical_url``, so two
        #      distinct snapshots sharing a canonical URL both participate in near-dup
        #      matching regardless of snapshot input order.
        #    - Pigeonhole SimHash bands (num_bands = simhash_max_hamming + 1 guarantees
        #      100% recall whenever hamming_distance64(a, b) <= simhash_max_hamming).
        #    - 5-gram shingle inverted index: buckets up to ``max_shingle_posting_list``
        #      run exact all-pairs matching; oversized buckets switch deterministically to
        #      O(K * m) anchor matching against the top K shortest-shingle-set anchors
        #      sorted by ``(len(shingles), content_sha256)``, preserving containment
        #      recall without quadratic boilerplate blowup.
        content_reps = sorted(sha_owner.values())
        if len(content_reps) > 1:
            sim_bands = min(16, max(1, self.simhash_max_hamming + 1))
            band_width = 64 // sim_bands
            band_mask = (1 << band_width) - 1
            sim_buckets: list[dict[int, list[int]]] = [{} for _ in range(sim_bands)]
            shingle_buckets: dict[tuple[str, ...], list[int]] = {}
            max_posting = self.max_shingle_posting_list
            for r_idx in content_reps:
                rec = scored_records[r_idx][0]
                sh = rec.simhash64
                for b_idx in range(sim_bands):
                    key = (sh >> (b_idx * band_width)) & band_mask
                    sim_buckets[b_idx].setdefault(key, []).append(r_idx)
                for shg in rec.shingles:
                    shingle_buckets.setdefault(shg, []).append(r_idx)

            checked_pairs: set[tuple[int, int]] = set()

            def _check_pair(a_idx: int, b_idx: int) -> None:
                if a_idx == b_idx or find(a_idx) == find(b_idx):
                    return
                pair = (a_idx, b_idx) if a_idx < b_idx else (b_idx, a_idx)
                if pair in checked_pairs:
                    return
                # This cache is only a speedup. Bound it even for dense ties.
                if len(checked_pairs) < 32 * n:
                    checked_pairs.add(pair)
                if self._are_near_duplicates(
                    scored_records[a_idx][0], scored_records[b_idx][0]
                ):
                    union(a_idx, b_idx)

            # A shared small posting gets its own exact comparison below.
            # A pair sharing only oversized postings can still match through
            # a SimHash band. For the smaller set of size s, with h hot
            # shingles, its best possible scores are h/(2*s-h) and h/s.
            # Retain even distant hashes if that fallback could matter.
            hashes = [item.simhash64 for item, _ in scored_records]
            fallback = [False] * n
            for idx in content_reps:
                shingles = scored_records[idx][0].shingles
                size = len(shingles)
                if size:
                    hot = sum(len(shingle_buckets[g]) > max_posting for g in shingles)
                    best_jaccard = hot / (2 * size - hot)
                    fallback[idx] = best_jaccard >= self.min_shingle_jaccard or (
                        size >= 5 and hot / size >= self.min_shingle_containment
                    )

            for bucket_map in sim_buckets:
                for members in bucket_map.values():
                    if len(members) < 2 or len({find(m) for m in members}) <= 1:
                        continue
                    for a_idx, b_idx in _band_pairs(
                        members, hashes, fallback, self.simhash_max_hamming
                    ):
                        _check_pair(a_idx, b_idx)

            anchor_k = min(16, max_posting)
            for members in shingle_buckets.values():
                m_len = len(members)
                if m_len < 2 or len({find(m) for m in members}) <= 1:
                    continue
                if m_len <= max_posting:
                    for p in range(m_len):
                        a_idx = members[p]
                        for q in range(p + 1, m_len):
                            _check_pair(a_idx, members[q])
                else:
                    anchors = sorted(
                        members,
                        key=lambda idx: (
                            len(scored_records[idx][0].shingles),
                            scored_records[idx][0].content_sha256,
                        ),
                    )[:anchor_k]
                    for a_idx in anchors:
                        for b_idx in members:
                            _check_pair(a_idx, b_idx)

        groups: dict[int, list[tuple[WaypathRecord, float]]] = {}
        for i, item in enumerate(scored_records):
            groups.setdefault(find(i), []).append(item)

        def _rep_sort_key(item: tuple[WaypathRecord, float]) -> tuple[Any, ...]:
            rec, bm25_score = item
            pub_ts = _parse_iso_utc(rec.published_at)
            ts_val = pub_ts.timestamp() if pub_ts is not None else -1e18
            return (
                -_TIER_PRIORITY.get(rec.domain_tier, 0),
                -_FRESHNESS_ORDER.get(rec.freshness_bucket, 0),
                -ts_val,
                -bm25_score,
                rec.doc_id,
            )

        clusters: list[tuple[WaypathRecord, float, str, tuple[str, ...]]] = []
        for members in groups.values():
            members_sorted = sorted(members, key=_rep_sort_key)
            rep_rec, _ = members_sorted[0]
            best_bm25 = max(sc for _, sc in members)
            member_ids = tuple(sorted(r.doc_id for r, _ in members))
            cluster_id = hashlib.sha256(
                "|".join(member_ids).encode("utf-8")
            ).hexdigest()[:12]
            rank_score = (
                best_bm25
                + _TIER_BONUS.get(rep_rec.domain_tier, 0.0)
                + _FRESHNESS_BONUS.get(rep_rec.freshness_bucket, 0.0)
            )
            clusters.append((rep_rec, rank_score, cluster_id, member_ids))

        clusters.sort(
            key=lambda item: (
                -item[1],
                -_TIER_PRIORITY.get(item[0].domain_tier, 0),
                -_FRESHNESS_ORDER.get(item[0].freshness_bucket, 0),
                item[0].doc_id,
            )
        )
        return clusters

    def _match_query(
        self, query: str
    ) -> tuple[list[tuple[WaypathRecord, float]], int, int, list[str]]:
        raw_terms = _tokenize_search(query)
        q_norms = list(dict.fromkeys(_norm_query_token(t) for t in raw_terms))
        if not q_norms:
            return [], 0, 0, []

        n_docs = max(1, len(self._records))
        k1 = 1.2
        b = 0.75
        min_required = (
            len(q_norms)
            if len(q_norms) <= 2
            else max(2, math.ceil(0.60 * len(q_norms)))
        )

        allowed_hits: list[tuple[WaypathRecord, float]] = []
        policy_blocked_count = 0
        injection_quarantined = 0

        for rec in self._records:
            doc_set = self._doc_norm_sets[rec.doc_id]
            matched_terms = [qt for qt in q_norms if qt in doc_set]
            if len(matched_terms) < min_required:
                continue
            injection_quarantined += rec.injection_attempts_quarantined
            if not rec.policy_allowed:
                policy_blocked_count += 1
                continue
            doc_toks = self._doc_tokens[rec.doc_id]
            tf_map = Counter(doc_toks)
            dl = max(1, len(doc_toks))
            score = 0.0
            for qt in matched_terms:
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                tf = tf_map[qt]
                score += idf * (
                    (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self._avg_dl))
                )
            # Reward higher query-term coverage deterministically.
            score += 0.5 * (len(matched_terms) / len(q_norms))
            allowed_hits.append((rec, score))

        return allowed_hits, policy_blocked_count, injection_quarantined, q_norms

    def _build_attestation(
        self,
        *,
        query: str,
        op: str,
        allowed_hits: Sequence[tuple[WaypathRecord, float]],
        policy_blocked_count: int,
        injection_quarantined: int,
        q_norms: Sequence[str],
    ) -> WaypathAttestation:
        clusters = self._cluster_records(allowed_hits)
        citations: list[WaypathCitation] = []
        dated_pairs: list[tuple[datetime, str]] = []
        stale_count = 0
        domains: set[str] = set()

        # Record true oldest/newest publication timestamps, unique domains, and stale
        # source counts across ALL policy-allowed matched documents (not only cluster
        # representatives, so collapsed stale mirrors still surface accurately).
        for rec, _sc in allowed_hits:
            domains.add(rec.registrable_domain)
            if rec.freshness_bucket == "STALE":
                stale_count += 1
            pub_dt = _parse_iso_utc(rec.published_at)
            if pub_dt is not None and rec.published_at is not None:
                dated_pairs.append((pub_dt, rec.published_at))

        for rep, _score, cid, member_ids in clusters:
            quote, b_start, b_end, snip_sha = _extract_verbatim_quote(
                rep.clean_text, q_norms
            )
            citations.append(
                WaypathCitation(
                    doc_id=rep.doc_id,
                    canonical_url=rep.canonical_url,
                    registrable_domain=rep.registrable_domain,
                    domain_tier=rep.domain_tier,
                    published_at=rep.published_at,
                    age_days=rep.age_days,
                    freshness_bucket=rep.freshness_bucket,
                    quote=quote,
                    byte_start=b_start,
                    byte_end=b_end,
                    snippet_sha256=snip_sha,
                    content_sha256=rep.content_sha256,
                    cluster_id=cid,
                    cluster_size=len(member_ids),
                    cluster_members=member_ids,
                )
            )

        dated_pairs.sort(key=lambda pair: (pair[0], pair[1]))
        oldest_pub = dated_pairs[0][1] if dated_pairs else None
        newest_pub = dated_pairs[-1][1] if dated_pairs else None

        total_raw = len(allowed_hits)
        indep = len(clusters)
        dups_collapsed = total_raw - indep

        base_payload: dict[str, Any] = {
            "query": query,
            "op": op,
            "as_of_utc": self.as_of_utc,
            "total_raw_hits": total_raw,
            "independent_sources": indep,
            "unique_domains": len(domains),
            "duplicates_collapsed": dups_collapsed,
            "policy_blocked_count": policy_blocked_count,
            "injection_attempts_quarantined": injection_quarantined,
            "newest_published_at": newest_pub,
            "oldest_published_at": oldest_pub,
            "stale_source_count": stale_count,
            "citations": [c.to_dict() for c in citations],
        }
        att_hash = _compute_attestation_hash(base_payload)
        return WaypathAttestation(
            query=query,
            op=op,
            as_of_utc=self.as_of_utc,
            total_raw_hits=total_raw,
            independent_sources=indep,
            unique_domains=len(domains),
            duplicates_collapsed=dups_collapsed,
            policy_blocked_count=policy_blocked_count,
            injection_attempts_quarantined=injection_quarantined,
            newest_published_at=newest_pub,
            oldest_published_at=oldest_pub,
            stale_source_count=stale_count,
            citations=tuple(citations),
            attestation_hash=att_hash,
        )

    def _format_citation_line(self, c: WaypathCitation) -> str:
        date_str = c.published_at or "UNDATED"
        dup_note = f", cluster={c.cluster_size}" if c.cluster_size > 1 else ""
        return (
            f"{c.doc_id} ({c.registrable_domain}, {date_str}, {c.freshness_bucket}, "
            f"tier={c.domain_tier}{dup_note}): {c.quote}"
        )

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"

    def call(self, op: str, args: tuple[int | float | str, ...]) -> int | float | str:
        """Execute read-only ``SEARCH``, ``GET_DOC``, or ``COUNT`` and record ``last_attestation``.

        ``SEARCH`` formats the top 3 ranked independent clusters into a compact egress
        summary while ``last_attestation.citations`` preserves every deduplicated cluster.
        """
        if op == "SEARCH":
            if len(args) != 1 or not isinstance(args[0], str):
                raise ExecutionError(
                    "waypath.SEARCH requires 1 string arg (query)", code="INVALID_ARITY"
                )
            query = args[0]
            allowed_hits, blocked, injected, q_norms = self._match_query(query)
            att = self._build_attestation(
                query=query,
                op="SEARCH",
                allowed_hits=allowed_hits,
                policy_blocked_count=blocked,
                injection_quarantined=injected,
                q_norms=q_norms,
            )
            self.last_attestation = att
            if not att.citations:
                return "NO_MATCH"
            return " | ".join(self._format_citation_line(c) for c in att.citations[:3])

        if op == "GET_DOC":
            if len(args) != 1 or not isinstance(args[0], str):
                raise ExecutionError(
                    "waypath.GET_DOC requires 1 string arg (doc_id)",
                    code="INVALID_ARITY",
                )
            doc_id = args[0].strip()
            rec = self._by_id.get(doc_id)
            if rec is None:
                raise ExecutionError(
                    f"document {doc_id!r} not found in waypath index",
                    code="MISSING_DOC",
                )
            if not rec.policy_allowed:
                raise ExecutionError(
                    f"document {doc_id!r} from {rec.registrable_domain!r} blocked by source policy ({rec.policy_reason})",
                    code="WAYPATH_POLICY_BLOCKED",
                )
            att = self._build_attestation(
                query=doc_id,
                op="GET_DOC",
                allowed_hits=[(rec, 1.0)],
                policy_blocked_count=0,
                injection_quarantined=rec.injection_attempts_quarantined,
                q_norms=(),
            )
            self.last_attestation = att
            return self._format_citation_line(att.citations[0])

        if op == "COUNT":
            if len(args) != 1 or not isinstance(args[0], str):
                raise ExecutionError(
                    "waypath.COUNT requires 1 string arg (query)", code="INVALID_ARITY"
                )
            query = args[0]
            allowed_hits, blocked, injected, q_norms = self._match_query(query)
            att = self._build_attestation(
                query=query,
                op="COUNT",
                allowed_hits=allowed_hits,
                policy_blocked_count=blocked,
                injection_quarantined=injected,
                q_norms=q_norms,
            )
            self.last_attestation = att
            return int(att.independent_sources)

        raise ExecutionError(
            f"unsupported waypath op {op!r}", code="UNKNOWN_BACKEND_OP"
        )


__all__ = [
    "DomainTier",
    "FreshnessBucket",
    "SanitizedHtmlResult",
    "WaypathAttestation",
    "WaypathBackend",
    "WaypathCitation",
    "WaypathRecord",
    "WaypathSnapshotServer",
    "canonicalize_web_url",
    "classify_freshness",
    "compute_simhash64",
    "extract_registrable_domain",
    "fetch_web_snapshot",
    "hamming_distance64",
    "jaccard_similarity",
    "sanitize_html_and_quarantine",
    "shingle_containment",
    "verify_verbatim_citation",
    "word_shingles",
]
