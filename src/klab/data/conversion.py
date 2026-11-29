"""Convert pinned external rows into local_chat or local_text JSONL with a receipt.

Public API: load_declaration -> ConversionDeclaration, convert_dataset -> output
Path, verify_conversion -> receipt dict.

A declaration names a pinned Hugging Face revision (or local JSONL/Parquet
files), a license, a train/validation selection and one mapping from columns to
chat roles or to a text template. Conversion reads every selected row in source
order, records each excluded row with its reason, drops exact repeats within a
split and refuses a conversation that would appear in both splits. Verification
re-reads the pinned source and requires the same bytes, counts and exclusions.
Templates have a fixed grammar: ``{column}``, ``{unified_diff(old, new)}`` or
``{unified_diff(old, new, old_path, new_path)}``, and ``{{``/``}}`` for braces.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from klab.canonical import (
    canonical_digest,
    canonical_json,
    domain_digest,
    reject_duplicate_keys,
)
from klab.documents import read_document
from klab.result_publication import read_canonical, sync_directory
from klab.safe_io import rename_noreplace, write_canonical_json
from klab.training.manifest import sha256_file, source_identity

FORMAT = "klab-dataset-conversion-v1"
RECEIPT = "receipt.json"
OUTPUTS = ("train", "validation")
_SPLIT_DOMAIN = "klab-conversion-split-v1"
_COLUMN = r"[A-Za-z_][A-Za-z0-9_]*"
_POLICY = {
    "within_split_duplicate": "exclude",
    "cross_split_overlap": "refuse",
    "key": "whole output record, text whitespace-collapsed, roles kept",
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HubSource(_Model):
    kind: Literal["huggingface"]
    repo_id: str
    revision: str
    config: str = "default"

    @model_validator(mode="after")
    def pinned(self) -> HubSource:
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", self.revision):
            raise ValueError("revision must be an immutable lowercase commit hash")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", self.repo_id):
            raise ValueError("repo_id must be owner/repository")
        if not self.config.strip():
            raise ValueError("config must be nonblank")
        return self


class LocalSource(_Model):
    kind: Literal["local"]
    # Upstream split name -> a .jsonl or .parquet file, relative to the declaration.
    files: dict[str, Path] = Field(min_length=1)

    @field_validator("files")
    @classmethod
    def formats(cls, files: dict[str, Path]) -> dict[str, Path]:
        if any(path.suffix not in {".jsonl", ".parquet"} for path in files.values()):
            raise ValueError("local source files must be .jsonl or .parquet")
        return files


class SourceSplits(_Model):
    """Use the source's own splits as train and validation."""

    mode: Literal["source"]
    train: str
    validation: str


class HashSplits(_Model):
    """Split one source split by a digest of the declared key columns."""

    mode: Literal["hash"]
    split: str
    key: tuple[Annotated[str, Field(pattern=f"^{_COLUMN}$")], ...] = Field(min_length=1)
    validation_fraction: float = Field(gt=0, lt=1)


Template = Annotated[str, Field(min_length=1)]


class ChatMapping(_Model):
    """A column holding a list of messages, each with a role and content."""

    kind: Literal["chat"]
    messages_field: str
    role_field: str = "role"
    content_field: str = "content"
    role_map: dict[str, Literal["system", "user", "assistant", "tool"]] = Field(
        default_factory=lambda: {
            "system": "system",
            "user": "user",
            "assistant": "assistant",
        }
    )
    loss_mode: Literal["assistant_only", "all_tokens"]
    tools_field: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reasoning_field: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    tool_calls_field: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    tool_call_id_field: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    tool_name_field: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    strip_pre_tool_filler: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    auto_effort_labels: bool = Field(default=False, exclude_if=lambda value: not value)
    effort_tokenizer_path: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class InstructionMapping(_Model):
    """One prompt and one response, each rendered from a template."""

    kind: Literal["instruction"]
    prompt: Template
    response: Template
    system: Template | None = None
    loss_mode: Literal["assistant_only", "all_tokens"]

    @model_validator(mode="after")
    def templates(self) -> InstructionMapping:
        for value in (self.prompt, self.response, self.system):
            if value is not None:
                _parse(value)
        return self


class TextMapping(_Model):
    """One text document rendered from a template."""

    kind: Literal["text"]
    template: Template

    @model_validator(mode="after")
    def parsed(self) -> TextMapping:
        _parse(self.template)
        return self


class Limits(_Model):
    # Rows read per source split; reading stops there and the receipt says so.
    max_rows: int = Field(gt=0, strict=True)
    # An output JSONL line above this many bytes is excluded as oversized.
    max_record_bytes: int = Field(gt=0, strict=True)


FilterScalar = str | int | float | bool


class RowFilter(_Model):
    """Exact declarative row predicate applied before mapping."""

    field: Annotated[str, Field(pattern=f"^{_COLUMN}$")]
    op: Literal["eq", "ne", "ge", "gt", "le", "lt", "in"] = "eq"
    value: FilterScalar | tuple[FilterScalar, ...]

    @model_validator(mode="after")
    def validate_value(self) -> RowFilter:
        if self.op == "in":
            if not isinstance(self.value, tuple) or not self.value:
                raise ValueError("row filter with op='in' requires a non-empty list")
        elif isinstance(self.value, tuple):
            raise ValueError(f"row filter with op={self.op!r} requires a scalar value")
        return self

    def matches(self, row: dict[str, Any]) -> bool:
        if self.field not in row:
            return False
        actual = row[self.field]
        if actual is None:
            return False
        if self.op == "in":
            assert isinstance(self.value, tuple)
            return actual in self.value
        if self.op == "eq":
            return bool(actual == self.value)
        if self.op == "ne":
            return bool(actual != self.value)
        if isinstance(actual, bool) or isinstance(self.value, bool):
            return False
        try:
            if self.op == "ge":
                return bool(actual >= self.value)
            if self.op == "gt":
                return bool(actual > self.value)
            if self.op == "le":
                return bool(actual <= self.value)
            if self.op == "lt":
                return bool(actual < self.value)
        except TypeError:
            return False
        return False


class ConversionDeclaration(_Model):
    schema_version: Literal[1] = 1
    source: Annotated[HubSource | LocalSource, Field(discriminator="kind")]
    license: str
    attribution: str
    splits: Annotated[SourceSplits | HashSplits, Field(discriminator="mode")]
    mapping: Annotated[
        ChatMapping | InstructionMapping | TextMapping, Field(discriminator="kind")
    ]
    limits: Limits
    filters: tuple[RowFilter, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def contract(self) -> ConversionDeclaration:
        if not self.license.strip() or not self.attribution.strip():
            raise ValueError("license and attribution must be nonblank")
        upstream = self.upstream_splits()
        if len(set(upstream)) != len(upstream) or any(
            not name.strip() for name in upstream
        ):
            raise ValueError("train and validation must name distinct source splits")
        if isinstance(self.source, LocalSource) and set(self.source.files) != set(
            upstream
        ):
            raise ValueError("local files must name exactly the selected splits")
        return self

    def upstream_splits(self) -> tuple[str, ...]:
        if isinstance(self.splits, SourceSplits):
            return (self.splits.train, self.splits.validation)
        return (self.splits.split,)

    @property
    def output_kind(self) -> str:
        return "local_text" if isinstance(self.mapping, TextMapping) else "local_chat"


def load_declaration(path: str | Path) -> tuple[ConversionDeclaration, dict | None]:
    """Read a strict declaration; local file locations resolve beside it."""
    path = Path(path)
    declaration = ConversionDeclaration.model_validate(read_document(path))
    locations = None
    if isinstance(declaration.source, LocalSource):
        locations = {
            split: str((path.parent / file).resolve())
            for split, file in declaration.source.files.items()
        }
    if (
        isinstance(declaration.mapping, ChatMapping)
        and declaration.mapping.effort_tokenizer_path is not None
        and not declaration.mapping.effort_tokenizer_path.is_absolute()
    ):
        declaration = declaration.model_copy(
            update={
                "mapping": declaration.mapping.model_copy(
                    update={
                        "effort_tokenizer_path": (
                            path.parent / declaration.mapping.effort_tokenizer_path
                        ).resolve()
                    }
                )
            }
        )
    return declaration, locations


# --- Templates -------------------------------------------------------------


class _Excluded(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


_TOKEN = re.compile(r"\{\{|\}\}|\{([^{}]*)\}|[{}]")
_DIFF = re.compile(rf"unified_diff\(\s*({_COLUMN}(?:\s*,\s*{_COLUMN})*)\s*\)")


@cache
def _parse(template: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Literal and placeholder parts: ("text", (s,)), ("field", (c,)), ("diff", args)."""
    parts: list[tuple[str, tuple[str, ...]]] = []
    position = 0
    for match in _TOKEN.finditer(template):
        if match.start() > position:
            parts.append(("text", (template[position : match.start()],)))
        position = match.end()
        token = match.group(0)
        if token in {"{{", "}}"}:
            parts.append(("text", (token[0],)))
            continue
        inner = match.group(1)
        if inner is None:
            raise ValueError("unbalanced brace in template; write {{ or }}")
        inner = inner.strip()
        if re.fullmatch(_COLUMN, inner):
            parts.append(("field", (inner,)))
            continue
        diff = _DIFF.fullmatch(inner)
        if diff is None:
            raise ValueError(f"unsupported template placeholder: {{{inner}}}")
        args = tuple(arg.strip() for arg in diff.group(1).split(","))
        if len(args) not in {2, 4}:
            raise ValueError(
                "unified_diff takes (old, new) or (old, new, old_path, new_path)"
            )
        parts.append(("diff", args))
    if position < len(template):
        parts.append(("text", (template[position:],)))
    return tuple(parts)


def _string(row: dict, column: str) -> str:
    if column not in row:
        raise _Excluded("missing_field")
    value = row[column]
    if value is None:
        raise _Excluded("null_field")
    if not isinstance(value, str):
        raise _Excluded("malformed")
    return value


def _lines(text: str) -> list[str]:
    parts = text.split("\n")
    return [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def unified_diff(old: str, new: str, old_label: str = "a", new_label: str = "b") -> str:
    """A unified diff with three lines of context, split on newlines only."""
    rendered = []
    for line in difflib.unified_diff(_lines(old), _lines(new), old_label, new_label):
        rendered.append(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        )
    return "".join(rendered)


def _render(template: str, row: dict) -> str:
    out = []
    for kind, args in _parse(template):
        if kind == "text":
            out.append(args[0])
        elif kind == "field":
            out.append(_string(row, args[0]))
        else:
            values = [_string(row, arg) for arg in args]
            labels = ("a/" + values[2], "b/" + values[3]) if len(values) == 4 else ()
            diff = unified_diff(values[0], values[1], *labels)
            if not diff:
                raise _Excluded("empty_diff")
            out.append(diff)
    return "".join(out)


# --- Rows to records -------------------------------------------------------


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _normalize_tool_call(raw: object, index: int) -> dict[str, object]:
    """Normalize OpenAI/Hermes/SmolTalk2/MCP tool call dicts into {id, name, arguments}."""
    if not isinstance(raw, dict):
        raise _Excluded("malformed")
    fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        raise _Excluded("malformed")
    raw_id = raw.get("id")
    call_id = (
        raw_id.strip()
        if isinstance(raw_id, str) and raw_id.strip()
        else f"call_{index}"
    )
    raw_args = fn.get("arguments", {})
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args, object_pairs_hook=reject_duplicate_keys)
        except ValueError:
            raise _Excluded("malformed") from None
    else:
        args = raw_args
    if not isinstance(args, dict):
        raise _Excluded("malformed")
    return {"id": call_id, "name": name.strip(), "arguments": args}


def _normalize_tools_list(raw: object) -> list[dict[str, object]] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            raw = json.loads(stripped, object_pairs_hook=reject_duplicate_keys)
        except ValueError:
            raise _Excluded("malformed") from None
    if not isinstance(raw, list):
        raise _Excluded("malformed")
    if not raw:
        return None
    out: list[dict[str, object]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise _Excluded("malformed")
        # Canonicalize key order recursively via JSON round-trip.
        try:
            canonical = json.loads(
                json.dumps(
                    item,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
                object_pairs_hook=reject_duplicate_keys,
            )
        except TypeError, ValueError:
            raise _Excluded("malformed") from None
        out.append(canonical)
    return out


def _chat_record(
    loss_mode: str,
    messages: list[dict[str, object]],
    origin: str,
    *,
    tools: list[dict[str, object]] | None = None,
) -> tuple[dict, str]:
    from klab.chat_template import resolve as resolve_chat_template
    from klab.data.conversations import render_conversation

    record: dict[str, object] = {
        "format_version": 2,
        "loss_mode": loss_mode,
        "messages": messages,
    }
    if tools is not None:
        record["tools"] = tools
    use_agentic = tools is not None or any(
        "reasoning_content" in m or "tool_calls" in m or m.get("role") == "tool"
        for m in messages
    )
    if not use_agentic and any(
        not isinstance(m.get("content"), str) or not str(m["content"]).strip()
        for m in messages
    ):
        raise _Excluded("empty")
    template = resolve_chat_template("agentic_v1" if use_agentic else "plain")
    try:
        render_conversation(record, origin, template=template)
    except ValueError:
        raise _Excluded("malformed") from None
    key_items: list[object] = []
    if tools is not None:
        key_items.append(["tools", tools])
    for message in messages:
        entry: list[object] = [message["role"]]
        content = message.get("content")
        entry.append(_normalized(content) if isinstance(content, str) else "")
        if "reasoning_content" in message:
            entry.append(_normalized(str(message["reasoning_content"])))
        if "tool_calls" in message:
            entry.append(message["tool_calls"])
        if "tool_call_id" in message:
            entry.append(message["tool_call_id"])
        key_items.append(entry)
    key = canonical_json(key_items).decode()
    return record, key


def _record(
    mapping, row: object, origin: str, *, effort_tokenizer: Any = None
) -> tuple[dict, str]:
    """The output record for one source row and its cross-split identity text."""
    from klab.tools.protocol import (
        EFFORT_LEVELS,
        THINK_END,
        THINK_START,
        classify_thinking_effort,
        estimate_thinking_tokens,
        strip_invisible_unicode_tags,
    )

    if not isinstance(row, dict):
        raise _Excluded("malformed")
    if isinstance(mapping, TextMapping):
        text = _render(mapping.template, row)
        if not text.strip():
            raise _Excluded("empty")
        return {"text": text}, _normalized(text)
    if isinstance(mapping, InstructionMapping):
        messages: list[dict[str, object]] = []
        if mapping.system is not None:
            system = _render(mapping.system, row).strip()
            if system:
                messages.append({"role": "system", "content": system})
        messages.append(
            {
                "role": "user",
                "content": strip_invisible_unicode_tags(
                    _render(mapping.prompt, row)
                ).strip(),
            }
        )
        messages.append(
            {"role": "assistant", "content": _render(mapping.response, row).strip()}
        )
        return _chat_record(mapping.loss_mode, messages, origin)
    if mapping.messages_field not in row:
        raise _Excluded("missing_field")
    source = row[mapping.messages_field]
    if source is None:
        raise _Excluded("null_field")
    if not isinstance(source, list) or not source:
        raise _Excluded("malformed")
    tools = (
        _normalize_tools_list(row.get(mapping.tools_field))
        if mapping.tools_field is not None
        else None
    )
    tool_calls_col = mapping.tool_calls_field or "tool_calls"
    reasoning_col = mapping.reasoning_field or "reasoning_content"
    tool_call_id_col = mapping.tool_call_id_field or "tool_call_id"
    tool_name_col = mapping.tool_name_field or "name"
    messages = []
    pending_call_ids: list[tuple[str, str]] = []
    for message in source:
        if not isinstance(message, dict):
            raise _Excluded("malformed")
        role = message.get(mapping.role_field)
        if not isinstance(role, str):
            raise _Excluded("malformed")
        if role not in mapping.role_map:
            raise _Excluded("unmapped_role")
        mapped_role = mapping.role_map[role]
        raw_content = message.get(mapping.content_field)
        if mapped_role == "user":
            if not isinstance(raw_content, str):
                raise _Excluded("malformed")
            clean_user = strip_invisible_unicode_tags(raw_content)
            if not clean_user.strip():
                raise _Excluded("empty")
            messages.append({"role": "user", "content": clean_user})
        elif mapped_role == "system":
            if not isinstance(raw_content, str):
                raise _Excluded("malformed")
            if not raw_content.strip():
                raise _Excluded("empty")
            messages.append({"role": "system", "content": raw_content})
        elif mapped_role == "tool":
            if raw_content is None:
                raise _Excluded("malformed")
            content_str = (
                raw_content
                if isinstance(raw_content, str)
                else json.dumps(
                    raw_content,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
            clean_tool = strip_invisible_unicode_tags(content_str)
            if not clean_tool.strip():
                raise _Excluded("empty")
            cid = message.get(tool_call_id_col) or message.get("id")
            if not isinstance(cid, str) or not cid.strip():
                if pending_call_ids:
                    cid = pending_call_ids[0][0]
                else:
                    raise _Excluded("malformed")
            tname = message.get(tool_name_col)
            if pending_call_ids and pending_call_ids[0][0] == cid.strip():
                _, default_name = pending_call_ids.pop(0)
                if not isinstance(tname, str) or not tname.strip():
                    tname = default_name
            tool_msg: dict[str, object] = {
                "role": "tool",
                "tool_call_id": cid.strip(),
                "content": clean_tool,
            }
            if isinstance(tname, str) and tname.strip():
                tool_msg["name"] = tname.strip()
            messages.append(tool_msg)
        else:
            # assistant turn
            raw_calls = message.get(tool_calls_col)
            raw_reasoning = message.get(reasoning_col)
            if raw_content is not None and not isinstance(raw_content, str):
                raise _Excluded("malformed")
            if raw_reasoning is not None and not isinstance(raw_reasoning, str):
                raise _Excluded("malformed")
            has_reasoning = isinstance(raw_reasoning, str) and bool(
                raw_reasoning.strip()
            )
            norm_calls: list[dict[str, object]] | None = None
            if raw_calls is not None:
                if not isinstance(raw_calls, list):
                    raise _Excluded("malformed")
                if raw_calls:
                    norm_calls = [
                        _normalize_tool_call(item, idx)
                        for idx, item in enumerate(raw_calls)
                    ]
                    pending_call_ids.extend(
                        (str(c["id"]), str(c["name"])) for c in norm_calls
                    )
            assistant_msg: dict[str, object] = {"role": "assistant"}
            if has_reasoning:
                assistant_msg["reasoning_content"] = str(raw_reasoning).strip()
            if norm_calls is not None:
                assistant_msg["tool_calls"] = norm_calls
                if mapping.strip_pre_tool_filler:
                    assistant_msg["content"] = None
                else:
                    assistant_msg["content"] = (
                        raw_content
                        if isinstance(raw_content, str) and raw_content.strip()
                        else None
                    )
            else:
                if not isinstance(raw_content, str) or not raw_content.strip():
                    raise _Excluded("empty")
                assistant_msg["content"] = raw_content
            raw_effort = message.get("effort")
            if raw_effort is not None:
                if not isinstance(raw_effort, str) or raw_effort not in EFFORT_LEVELS:
                    raise _Excluded("malformed")
                assistant_msg["effort"] = raw_effort
            elif mapping.auto_effort_labels:
                think_text = ""
                if has_reasoning:
                    think_text = str(raw_reasoning).strip()
                elif (
                    isinstance(raw_content, str)
                    and THINK_START in raw_content
                    and THINK_END in raw_content
                ):
                    start = raw_content.index(THINK_START) + len(THINK_START)
                    end = raw_content.index(THINK_END, start)
                    think_text = raw_content[start:end].strip()
                think_tokens = estimate_thinking_tokens(
                    think_text, tokenizer=effort_tokenizer
                )
                assistant_msg["effort"] = classify_thinking_effort(think_tokens)
            messages.append(assistant_msg)
    return _chat_record(mapping.loss_mode, messages, origin, tools=tools)


def _hash_split(splits: HashSplits, row: object) -> str:
    if not isinstance(row, dict):
        raise _Excluded("malformed")
    if any(column not in row for column in splits.key):
        raise _Excluded("missing_field")
    try:
        digest = domain_digest(_SPLIT_DOMAIN, [row[column] for column in splits.key])
    except TypeError, ValueError:
        raise _Excluded("malformed") from None
    position = int(digest[:16], 16) / 2**64
    return "validation" if position < splits.validation_fraction else "train"


# --- Sources ---------------------------------------------------------------


def _local_rows(path: Path) -> Iterator[object]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=1024, use_threads=False):
                yield from batch.to_pylist()
        return
    with path.open("rb") as handle:
        for number, line in enumerate(handle, start=1):
            try:
                yield json.loads(
                    line,
                    object_pairs_hook=reject_duplicate_keys,
                    parse_constant=lambda value: (_ for _ in ()).throw(
                        ValueError(f"nonfinite JSON value: {value}")
                    ),
                )
            except (UnicodeDecodeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: invalid JSONL row") from error


def _local_identity(locations: dict) -> dict:
    files = {}
    for split, location in sorted(locations.items()):
        path = Path(location)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"local source file is missing or a link: {path}")
        files[split] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {"kind": "local", "files": files}


def _open_source(
    declaration: ConversionDeclaration, locations: dict | None, cache_dir: Path
) -> tuple[dict, dict[str, Iterator[object]]]:
    if isinstance(declaration.source, LocalSource):
        if locations is None or set(locations) != set(declaration.upstream_splits()):
            raise ValueError("local conversion needs a location for every split")
        identity = _local_identity(locations)
        return identity, {
            split: _local_rows(Path(locations[split])) for split in locations
        }
    from klab.data.sources import hub_identity, stream_hub

    source = declaration.source
    upstream = declaration.upstream_splits()
    provenance = hub_identity(
        source.repo_id,
        source.revision,
        source.config,
        {split: split for split in upstream},
        cache_dir=cache_dir,
    )
    streams = {
        split: stream_hub(source.repo_id, source.revision, provenance, split, cache_dir)
        for split in upstream
    }
    return {"kind": "huggingface", "provenance": provenance}, streams


# --- Conversion ------------------------------------------------------------


def _write(handle, payload: dict) -> int:
    line = canonical_json(payload) + b"\n"
    handle.write(line)
    return len(line)


def _convert(
    declaration: ConversionDeclaration,
    locations: dict | None,
    cache_dir: Path,
    work: Path,
) -> dict:
    """Write the split and exclusion files into ``work``; return the receipt body."""
    identity, streams = _open_source(declaration, locations, cache_dir)
    seen: dict[bytes, str] = {}
    reads: dict[str, dict] = {}
    counts = {name: {"rows": 0, "bytes": 0} for name in OUTPUTS}
    excluded_rows = 0
    handles = {name: (work / f"{name}.jsonl").open("xb") for name in OUTPUTS}
    excluded = (work / "excluded.jsonl").open("xb")
    effort_tokenizer = None
    if (
        isinstance(declaration.mapping, ChatMapping)
        and declaration.mapping.effort_tokenizer_path is not None
    ):
        from klab.data.tokenizer import load_tokenizer

        tok_path = declaration.mapping.effort_tokenizer_path
        effort_tokenizer = load_tokenizer(tok_path)
    try:
        for index, upstream in enumerate(declaration.upstream_splits()):
            fixed = (
                OUTPUTS[index] if isinstance(declaration.splits, SourceSplits) else None
            )
            read = {"rows_read": 0, "source_exhausted": True, "excluded": {}}
            for ordinal, row in enumerate(streams[upstream]):
                if ordinal >= declaration.limits.max_rows:
                    read["source_exhausted"] = False
                    break
                read["rows_read"] += 1
                try:
                    if declaration.filters and not all(
                        predicate.matches(row) for predicate in declaration.filters
                    ):
                        raise _Excluded("filtered")
                    split = fixed or _hash_split(declaration.splits, row)
                    record, key = _record(
                        declaration.mapping,
                        row,
                        f"{upstream}:{ordinal}",
                        effort_tokenizer=effort_tokenizer,
                    )
                    line = canonical_json(record) + b"\n"
                    if len(line) > declaration.limits.max_record_bytes:
                        raise _Excluded("oversized")
                    digest = hashlib.sha256(key.encode()).digest()
                    prior = seen.get(digest)
                    if prior is not None and prior != split:
                        raise ValueError(
                            f"{upstream} row {ordinal} repeats a conversation already "
                            f"in {prior}; a record cannot be in both train and "
                            "validation"
                        )
                    if prior is not None:
                        raise _Excluded("duplicate")
                except _Excluded as exclusion:
                    reasons = read["excluded"]
                    reasons[exclusion.reason] = reasons.get(exclusion.reason, 0) + 1
                    _write(
                        excluded,
                        {
                            "source_split": upstream,
                            "ordinal": ordinal,
                            "reason": exclusion.reason,
                        },
                    )
                    excluded_rows += 1
                    continue
                seen[digest] = split
                handles[split].write(line)
                counts[split]["rows"] += 1
                counts[split]["bytes"] += len(line)
            close = getattr(streams[upstream], "close", None)
            if close is not None:
                close()
            read["excluded"] = dict(sorted(read["excluded"].items()))
            reads[upstream] = read
    finally:
        for handle in (*handles.values(), excluded):
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
    for name in OUTPUTS:
        if not counts[name]["rows"]:
            raise ValueError(f"conversion selected no {name} rows")
    if identity["kind"] == "local" and _local_identity(locations) != identity:
        raise ValueError("local source files changed while they were read")
    outputs = {
        name: {
            "path": f"{name}.jsonl",
            "rows": counts[name]["rows"],
            "bytes": counts[name]["bytes"],
            "sha256": sha256_file(work / f"{name}.jsonl"),
        }
        for name in OUTPUTS
    }
    outputs["excluded"] = {
        "path": "excluded.jsonl",
        "rows": excluded_rows,
        "sha256": sha256_file(work / "excluded.jsonl"),
    }
    payload = declaration.model_dump(mode="json")
    return {
        "format": FORMAT,
        "declaration": payload,
        "declaration_sha256": canonical_digest(payload),
        "mapping_sha256": canonical_digest(payload["mapping"]),
        "license": declaration.license,
        "output_kind": declaration.output_kind,
        "source": identity,
        "reads": reads,
        "outputs": outputs,
        "policy": _POLICY,
    }


def _seal(body: dict) -> dict:
    return {**body, "receipt_sha256": canonical_digest(body)}


def convert_dataset(
    declaration_path: str | Path, output: str | Path, cache_dir: str | Path
) -> Path:
    """Publish train.jsonl, validation.jsonl, excluded.jsonl and receipt.json."""
    declaration, locations = load_declaration(declaration_path)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.with_name(f".{output.name}.work")
    try:
        work.mkdir()
    except FileExistsError as error:
        raise FileExistsError(
            error.errno,
            "conversion work directory exists; another conversion may be running, "
            "or an earlier one stopped (inspect, then remove it)",
            error.filename,
        ) from error
    try:
        body = _convert(declaration, locations, Path(cache_dir), work)
        if locations is not None:
            body["locations"] = locations
        body["lab_source_sha256"] = source_identity()["sha256"]
        write_canonical_json(work / RECEIPT, _seal(body), exclusive=True)
        sync_directory(work)
        rename_noreplace(work, output)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    sync_directory(output.parent)
    return output


def verify_conversion(directory: str | Path, cache_dir: str | Path) -> dict:
    """Check output digests, then re-read the pinned source and convert again."""
    directory = Path(directory)
    receipt = read_canonical(directory / RECEIPT)
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if receipt.get("format") != FORMAT or receipt.get(
        "receipt_sha256"
    ) != canonical_digest(body):
        raise ValueError("unsupported or changed conversion receipt")
    outputs = receipt["outputs"]
    names = {RECEIPT, *(entry["path"] for entry in outputs.values())}
    if {path.name for path in directory.iterdir()} != names:
        raise ValueError("conversion output inventory differs from its receipt")
    for name, entry in outputs.items():
        path = directory / entry["path"]
        if path.is_symlink() or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"conversion output changed: {name}")
    if receipt.get("output_kind") == "local_chat":
        from klab.tools.protocol import has_invisible_unicode_tags

        for split_name in OUTPUTS:
            split_path = directory / outputs[split_name]["path"]
            with split_path.open("rb") as handle:
                for line_no, raw_line in enumerate(handle, start=1):
                    row = json.loads(raw_line, object_pairs_hook=reject_duplicate_keys)
                    for msg in row.get("messages", ()):
                        if (
                            msg.get("role") in {"user", "tool"}
                            and isinstance(msg.get("content"), str)
                            and has_invisible_unicode_tags(msg["content"])
                        ):
                            raise ValueError(
                                f"STI sanitization failure at {split_path}:{line_no}: "
                                "untrusted message contains invisible Unicode tag characters"
                            )
    declaration = ConversionDeclaration.model_validate(receipt["declaration"])
    with tempfile.TemporaryDirectory(prefix="klab-conversion-verify-") as temporary:
        replayed = _convert(
            declaration, receipt.get("locations"), Path(cache_dir), Path(temporary)
        )
    differences = sorted(key for key in replayed if replayed[key] != receipt.get(key))
    if differences:
        raise ValueError(
            "re-reading the pinned source gives a different conversion: "
            + ", ".join(differences)
        )
    return receipt
