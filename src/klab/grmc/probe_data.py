"""Deterministic synthetic micro-probe generators and static batch builders.

Generates and loads two disjoint micro-probe suites:
- ``algorithmic_binding.jsonl``: multi-hop nonce-symbol variable binding,
  shadowing, swap chains, and modular register updates (pure working-memory /
  dense trunk circuit reasoning; zero memorized world facts help).
- ``factual_cloze.jsonl``: rare constants, archival identifiers, protocol codes,
  and esoteric entity completions (pure associative lookup; working-memory
  reasoning alone cannot guess arbitrary associations).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from klab.canonical import canonical_digest

DATA_DIR = Path(__file__).resolve().parent / "data"
ALGORITHMIC_BINDING_PATH = DATA_DIR / "algorithmic_binding.jsonl"
FACTUAL_CLOZE_PATH = DATA_DIR / "factual_cloze.jsonl"

_NONCE_SYMBOLS = (
    "zqx",
    "vbn",
    "krm",
    "tpf",
    "wjd",
    "hgl",
    "qsv",
    "nxr",
    "plk",
    "mzc",
    "fyt",
    "bwd",
    "cxn",
    "rvk",
    "jhp",
    "sdg",
)

_FACT_TEMPLATES: tuple[tuple[str, str, str], ...] = (
    (
        "constants",
        "Archive constant codename {code} in registry {reg} has calibrated value",
        " {val}",
    ),
    (
        "rare_entities",
        "Monograph {code} was cataloged at observatory station {reg} under callsign",
        " {val}",
    ),
    (
        "protocol_codes",
        "Wire frame opcode {code} on channel {reg} acknowledges with hex tag",
        " {val}",
    ),
    (
        "archival_citations",
        "Folio {code} of ledger {reg} records primary checksum",
        " {val}",
    ),
)


@dataclass(frozen=True)
class ProbeItem:
    item_id: str
    suite: str
    category: str
    prompt: str
    target: str

    def as_dict(self) -> dict[str, str]:
        return {
            "item_id": self.item_id,
            "suite": self.suite,
            "category": self.category,
            "prompt": self.prompt,
            "target": self.target,
        }


def generate_algorithmic_binding_items(
    count: int = 32, *, seed: int = 1337
) -> list[ProbeItem]:
    """Deterministically generate multi-hop nonce-symbol variable tracking items."""
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    categories = ("indirect_copy", "rebind_shadow", "swap_chain", "modular_step")
    items: list[ProbeItem] = []
    for idx in range(count):
        cat = categories[idx % len(categories)]
        a, b, c, d = rng.sample(_NONCE_SYMBOLS, 4)
        v1 = rng.randint(101, 997)
        v2 = rng.randint(101, 997)
        v3 = rng.randint(101, 997)
        if cat == "indirect_copy":
            prompt = (
                f"state {{\n  let {a} = {v1};\n  let {b} = {v2};\n"
                f"  let {c} = {a};\n  {a} = {v3};\n  let {d} = {c};\n}}\n"
                f"eval {d} =="
            )
            target = f" {v1}"
        elif cat == "rebind_shadow":
            prompt = (
                f"trace {{\n  {a} <- {v1};\n  {b} <- {v2};\n"
                f"  {c} <- {b};\n  {b} <- {v3};\n  {a} <- {c};\n}}\n"
                f"read {a} ->"
            )
            target = f" {v2}"
        elif cat == "swap_chain":
            prompt = (
                f"regs {{\n  {a} = {v1}; {b} = {v2}; {c} = {v3};\n"
                f"  tmp = {a}; {a} = {b}; {b} = {c}; {c} = tmp;\n}}\n"
                f"select {b} =>"
            )
            target = f" {v3}"
        else:
            delta = rng.randint(3, 9)
            expected = v1 + delta
            prompt = (
                f"program {{\n  reg {a} = {v1};\n  reg {b} = {v2};\n"
                f"  {c} = {a};\n  {b} = {v3};\n  {d} = {c} + {delta};\n}}\n"
                f"output {d} ="
            )
            target = f" {expected}"
        items.append(
            ProbeItem(
                item_id=f"algo_{idx:04d}",
                suite="algorithmic_binding",
                category=cat,
                prompt=prompt,
                target=target,
            )
        )
    return items


def generate_factual_cloze_items(
    count: int = 32, *, seed: int = 2026
) -> list[ProbeItem]:
    """Deterministically generate rare entity/constant factual cloze items."""
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    items: list[ProbeItem] = []
    for idx in range(count):
        cat, prompt_tmpl, target_tmpl = _FACT_TEMPLATES[idx % len(_FACT_TEMPLATES)]
        code = f"KM-{rng.randint(1000, 9999)}-{chr(65 + (idx % 26))}"
        reg = f"SEC-{rng.randint(100, 999)}"
        if cat == "constants":
            val = f"{rng.randint(10, 99)}.{rng.randint(1000, 9999)}"
        elif cat == "rare_entities":
            syllables = ("Vael", "Korr", "Thal", "Zeph", "Myrr", "Drax", "Soln", "Vorn")
            val = f"{rng.choice(syllables)}-{rng.randint(11, 99)}"
        elif cat == "protocol_codes":
            val = f"0x{rng.randint(0x1000, 0xFFFF):04X}"
        else:
            val = f"ARC-{rng.randint(10000, 99999)}"
        items.append(
            ProbeItem(
                item_id=f"fact_{idx:04d}",
                suite="factual_cloze",
                category=cat,
                prompt=prompt_tmpl.format(code=code, reg=reg, val=val),
                target=target_tmpl.format(code=code, reg=reg, val=val),
            )
        )
    return items


def write_probe_jsonl(path: Path, items: list[ProbeItem]) -> str:
    """Write deterministic JSONL probe items and return their canonical SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(item.as_dict(), sort_keys=True, separators=(",", ":"))
        for item in items
    ]
    payload = "\n".join(lines) + "\n"
    path.write_text(payload, encoding="utf-8")
    return canonical_digest([item.as_dict() for item in items])


def write_factual_canary_corpus_jsonl(
    path: Path, items: list[ProbeItem] | None = None, *, count: int = 32
) -> str:
    """Write deterministic training-mixture JSONL documents for factual canaries.

    Planting this small stratum in a pretraining mixture (and setting
    ``evaluation.grmc.factual_probe_in_corpus: true``) ensures the model has
    seen the rare entity/constant associations evaluated by ``factual_cloze.jsonl``,
    making ``delta_fact`` and ``ssi`` measure genuine sparse-memory retention
    rather than unseen random strings.
    """
    resolved_items = (
        items
        if items is not None
        else generate_factual_cloze_items(count=count, seed=2026)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    docs = [
        {
            "id": item.item_id,
            "category": item.category,
            "text": f"{item.prompt}{item.target}\n",
        }
        for item in resolved_items
    ]
    lines = [json.dumps(doc, sort_keys=True, separators=(",", ":")) for doc in docs]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return canonical_digest(docs)


def write_default_probe_files(
    output_dir: Path | None = None,
    *,
    count: int = 32,
    canary_corpus_out: Path | None = None,
) -> dict[str, str]:
    """Generate or refresh both canonical JSONL micro-probe datasets."""
    target_dir = DATA_DIR if output_dir is None else Path(output_dir)
    fact_items = generate_factual_cloze_items(count=count, seed=2026)
    algo_sha = write_probe_jsonl(
        target_dir / "algorithmic_binding.jsonl",
        generate_algorithmic_binding_items(count=count, seed=1337),
    )
    fact_sha = write_probe_jsonl(
        target_dir / "factual_cloze.jsonl",
        fact_items,
    )
    result = {
        "algorithmic_binding_sha256": algo_sha,
        "factual_cloze_sha256": fact_sha,
    }
    if canary_corpus_out is not None:
        result["factual_canary_corpus_sha256"] = write_factual_canary_corpus_jsonl(
            Path(canary_corpus_out), fact_items
        )
    return result


def load_probe_jsonl(path: Path) -> list[ProbeItem]:
    """Load and validate a JSONL probe file."""
    items: list[ProbeItem] = []
    for line_no, raw in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        stripped = raw.strip()
        if not stripped:
            continue
        data = json.loads(stripped)
        if not isinstance(data, dict):
            raise TypeError(f"{path}:{line_no}: probe item must be a JSON object")
        items.append(
            ProbeItem(
                item_id=str(data["item_id"]),
                suite=str(data["suite"]),
                category=str(data["category"]),
                prompt=str(data["prompt"]),
                target=str(data["target"]),
            )
        )
    if not items:
        raise ValueError(f"probe file {path} contains no items")
    return items


def _encode_tokens(text: str, tokenizer: Any | None, vocab_size: int) -> list[int]:
    if tokenizer is not None:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        ids = list(encoded.ids) if hasattr(encoded, "ids") else list(encoded)
        return [min(max(0, int(tok)), vocab_size - 1) for tok in ids]
    # Deterministic tokenizer-free fallback for unit tests / synthetic vocabularies:
    # map whitespace/punctuation lexemes and byte trigrams into [2, vocab_size - 1].
    usable = max(1, vocab_size - 2)
    out: list[int] = []
    raw_bytes = text.encode("utf-8")
    for idx in range(0, len(raw_bytes), 2):
        chunk = raw_bytes[idx : idx + 2]
        digest = hashlib.blake2s(chunk, digest_size=4).digest()
        tok = 2 + (int.from_bytes(digest, "little") % usable)
        out.append(min(tok, vocab_size - 1))
    return out or [min(2, vocab_size - 1)]


def build_static_probe_batch(
    items: list[ProbeItem],
    *,
    vocab_size: int,
    seq_len: int = 512,
    batch_size: int = 2,
    tokenizer: Any | None = None,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Pack probe items into one fixed static ``[batch_size, seq_len]`` pair.

    Prompt tokens carry ``targets == -100`` and target completion tokens carry
    supervised token IDs, padded to exact ``[batch_size, seq_len]`` so static
    kernels never recompile or allocate variable-shape buffers.
    """
    if vocab_size < 4:
        raise ValueError("vocab_size must be >= 4")
    if seq_len < 8 or batch_size < 1:
        raise ValueError("invalid static probe batch shape")

    inputs = torch.zeros((batch_size, seq_len), dtype=torch.long)
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long)

    cursor_item = 0
    n_items = len(items)
    for row in range(batch_size):
        pos = 0
        # Pack multiple short probe items cleanly into the fixed seq_len window
        # so every 512-token row scores rich multi-item signal in one forward.
        while pos + 4 < seq_len:
            item = items[cursor_item % n_items]
            cursor_item += 1
            p_ids = _encode_tokens(item.prompt, tokenizer, vocab_size)
            t_ids = _encode_tokens(item.target, tokenizer, vocab_size)
            if not p_ids or not t_ids:
                continue
            full = p_ids + t_ids
            # Autoregressive shift: input[i] predicts full[i + 1]
            span_len = len(full) - 1
            if span_len <= 0:
                continue
            if pos + span_len > seq_len:
                if pos == 0:
                    # Truncate from the left of prompt so target suffix stays intact
                    keep_full = full[-(seq_len + 1) :]
                    t_keep = min(len(t_ids), seq_len)
                    inp_seq = keep_full[:-1]
                    tgt_seq = [-100] * (len(inp_seq) - t_keep) + keep_full[-t_keep:]
                    inputs[row, : len(inp_seq)] = torch.tensor(
                        inp_seq, dtype=torch.long
                    )
                    targets[row, : len(tgt_seq)] = torch.tensor(
                        tgt_seq, dtype=torch.long
                    )
                break
            inp_seq = full[:-1]
            tgt_seq = [-100] * (len(p_ids) - 1) + t_ids
            inputs[row, pos : pos + span_len] = torch.tensor(inp_seq, dtype=torch.long)
            targets[row, pos : pos + span_len] = torch.tensor(tgt_seq, dtype=torch.long)
            pos += span_len + 1  # 1 separator pad position (target = -100)

        # Guarantee at least one supervised target per row
        if not bool((targets[row] != -100).any()):
            targets[row, -1] = int(inputs[row, -1].item())

    return inputs.to(device=device), targets.to(device=device)
