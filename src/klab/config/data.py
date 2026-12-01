"""Dataset and tokenizer declarations used by Corpus and training."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from klab.chat_template import ChatTemplate
from klab.chat_template import resolve as resolve_chat_template
from klab.config.schema import StrictModel


class TokenizerOrigin(StrictModel):
    """Explicit verified fit origin of a shared tokenizer."""

    dataset: DatasetConfig | None = Field(default=None, exclude_if=lambda v: v is None)
    mixture_declaration_path: Path | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    mixture_declaration_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda v: v is None
    )
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    train_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def validate_origin(self) -> TokenizerOrigin:
        if (self.dataset is None) == (self.mixture_declaration_path is None):
            raise ValueError(
                "tokenizer origin requires exactly one dataset or mixture declaration"
            )
        if (self.mixture_declaration_path is None) != (
            self.mixture_declaration_sha256 is None
        ):
            raise ValueError("tokenizer origin mixture declaration requires its digest")
        if self.dataset is not None and self.dataset.source not in {
            "snapshot",
            "local_text",
        }:
            raise ValueError(
                "tokenizer origin dataset requires a snapshot or pinned local text"
            )
        local = self.dataset is not None and self.dataset.source == "local_text"
        if local != (self.train_sha256 is not None):
            raise ValueError(
                "train_sha256 is required exactly for a local text tokenizer origin"
            )
        if local and self.dataset.train_path is None:
            raise ValueError("local text tokenizer origin requires train_path")
        return self


class TokenizerConfig(StrictModel):
    path: Path
    origin: TokenizerOrigin | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class DatasetConfig(StrictModel):
    source: Literal[
        "local_text",
        "local_chat",
        # Chosen/rejected reply pairs; see docs/post-training.md.
        "local_preference",
        "local_token_mixture",
        "snapshot",
        "huggingface",
        "synthetic",
    ]
    # How conversations are rendered: a built-in name or a declared template.
    chat_template: str | ChatTemplate = Field(
        default="plain", exclude_if=lambda value: value == "plain"
    )
    chat_packing: Literal["contiguous", "isolated"] = Field(
        default="contiguous", exclude_if=lambda value: value == "contiguous"
    )
    # Optional default system identity injected when a caller omits a system turn.
    default_system_prompt: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Hugging Face dataset repository, for source=huggingface.
    dataset_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    text_field: str = Field(
        default="text", min_length=1, exclude_if=lambda value: value == "text"
    )
    train_split: str = Field(
        default="train", min_length=1, exclude_if=lambda value: value == "train"
    )
    # Without a validation split, validation follows the training documents.
    validation_split: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Built-in offline generator, for source=synthetic.
    synthetic_task: Literal[
        "stories",
        "instruction_reference",
        "chat_recall",
        "engram_recall",
        "withheld_facts",
        "repeat_token",
        "tool_use_and_injection",
    ] = Field(default="stories", exclude_if=lambda value: value == "stories")
    # Tokens per document for synthetic_task=repeat_token.
    synthetic_repeat_length: int | None = Field(
        default=None, strict=True, gt=1, exclude_if=lambda value: value is None
    )
    revision: str | None = None
    dataset_config: str | None = None
    cache_dir: Path
    train_max_documents: int = Field(gt=0)
    validation_max_documents: int = Field(gt=0)
    train_max_tokens: int = Field(gt=0)
    validation_max_tokens: int = Field(gt=0)
    synthetic_seed: int = 42
    train_path: Path | None = None
    validation_path: Path | None = None
    source_manifest_path: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    license: str | None = None
    corpus_release_path: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    corpus_export_path: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    mixture_declaration_path: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    mixture_output_path: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def template(self) -> ChatTemplate:
        resolved = resolve_chat_template(self.chat_template)
        if self.default_system_prompt is not None:
            return resolved.model_copy(
                update={"default_system_prompt": self.default_system_prompt}
            )
        return resolved

    @model_validator(mode="after")
    def validate_source(self) -> DatasetConfig:
        if self.chat_packing == "isolated" and self.source != "local_chat":
            raise ValueError("dataset.chat_packing=isolated requires source=local_chat")
        if (
            self.default_system_prompt is not None
            and not self.default_system_prompt.strip()
        ):
            raise ValueError("dataset.default_system_prompt must not be blank")
        if self.template.name != "plain" and self.source not in {
            "local_chat",
            "local_preference",
        }:
            raise ValueError(
                "dataset.chat_template requires source=local_chat or local_preference"
            )
        if self.template.name != "plain" and self.corpus_release_path is not None:
            raise ValueError("corpus exports are rendered with the plain chat template")
        if self.source == "local_token_mixture":
            if (
                self.mixture_declaration_path is None
                or self.mixture_output_path is None
            ):
                raise ValueError(
                    "local_token_mixture requires mixture declaration and output"
                )
            if (
                self.corpus_release_path is not None
                or self.corpus_export_path is not None
            ):
                raise ValueError(
                    "local_token_mixture authenticates its own release closure"
                )
        elif (
            self.mixture_declaration_path is not None
            or self.mixture_output_path is not None
        ):
            raise ValueError("mixture paths require source=local_token_mixture")
        if self.source_manifest_path is not None and self.source != "snapshot":
            raise ValueError("dataset.source_manifest_path requires source=snapshot")
        if self.source != "synthetic" and self.synthetic_task != "stories":
            raise ValueError("dataset.synthetic_task requires source=synthetic")
        if (self.synthetic_task == "repeat_token") != (
            self.synthetic_repeat_length is not None
        ):
            raise ValueError(
                "dataset.synthetic_repeat_length is set exactly for "
                "synthetic_task=repeat_token"
            )
        if self.dataset_config is not None and self.source not in {
            "huggingface",
            "snapshot",
        }:
            raise ValueError(
                "dataset.dataset_config requires source=huggingface or snapshot"
            )
        if self.source != "huggingface" and (
            self.dataset_id is not None
            or self.validation_split is not None
            or self.text_field != "text"
            or self.train_split != "train"
        ):
            raise ValueError(
                "dataset_id, text_field and split names require source=huggingface"
            )
        if (self.corpus_release_path is None) != (self.corpus_export_path is None):
            raise ValueError(
                "corpus_release_path and corpus_export_path must be supplied together"
            )
        if self.corpus_release_path is not None:
            if self.source not in {"local_text", "local_chat"}:
                raise ValueError("corpus export requires local_text or local_chat")
            if (
                not self.revision
                or len(self.revision) != 64
                or any(char not in "0123456789abcdef" for char in self.revision)
            ):
                raise ValueError("corpus export requires full SHA-256 dataset.revision")
        if self.source == "snapshot":
            if (
                not self.revision
                or len(self.revision) not in {40, 64}
                or any(char not in "0123456789abcdef" for char in self.revision)
                or not self.license
                or not self.license.strip()
            ):
                raise ValueError(
                    "snapshot requires pinned revision and explicit license"
                )
            if any(
                path is None
                for path in (
                    self.train_path,
                    self.validation_path,
                    self.source_manifest_path,
                )
            ):
                raise ValueError(
                    f"{self.source} requires train_path, validation_path and source_manifest_path"
                )
            if self.train_path.resolve() == self.validation_path.resolve():
                raise ValueError(
                    f"{self.source} train and validation must be separate files"
                )
            if self.source_manifest_path.resolve() in {
                self.train_path.resolve(),
                self.validation_path.resolve(),
            }:
                raise ValueError(
                    f"{self.source} manifest must be separate from split files"
                )
            return self
        if self.source == "huggingface":
            if not self.dataset_id or not self.dataset_id.strip():
                raise ValueError("huggingface requires dataset.dataset_id")
            if not self.revision:
                raise ValueError("dataset.revision is required for remote datasets")
            if not self.license or not self.license.strip():
                raise ValueError(
                    "huggingface requires explicit dataset.license provenance"
                )
            if self.train_path is not None or self.validation_path is not None:
                raise ValueError("huggingface reads splits, not local paths")
            return self
        if self.source in {
            "local_chat",
            "local_preference",
            "local_text",
            "local_token_mixture",
        }:
            if self.train_path is None or self.validation_path is None:
                raise ValueError(
                    f"{self.source} requires train_path and validation_path"
                )
            if self.train_path.resolve() == self.validation_path.resolve():
                raise ValueError(
                    f"{self.source} training and validation must be separate files"
                )
            if not self.license or not self.license.strip():
                raise ValueError(
                    f"{self.source} requires explicit dataset.license provenance"
                )
        elif any(
            value is not None
            for value in (self.train_path, self.validation_path, self.license)
        ):
            raise ValueError(
                "train_path, validation_path and license are only for local, snapshot or huggingface sources"
            )
        return self


class TokenizerSampling(StrictModel):
    """Seeded-hash whole-document byte quotas over an authenticated TRAIN view."""

    source_strata: dict[str, str]
    byte_weights: dict[str, Annotated[int, Field(strict=True, gt=0)]]
    max_fit_bytes: int = Field(strict=True, gt=0, le=512 * 1024 * 1024)
    # Within a stratum, documents are taken in increasing order of a hash of
    # (seed, content digest) until its byte quota is full. Changing the seed
    # changes which documents are chosen, so it is part of the tokenizer's identity.
    seed: int = Field(strict=True, ge=0)
    audit_documents_per_stratum: int = Field(default=1000, strict=True, gt=0, le=10000)
    max_audit_bytes: int = Field(
        default=64 * 1024 * 1024, strict=True, gt=0, le=512 * 1024 * 1024
    )

    @model_validator(mode="after")
    def strata(self):
        if (
            not self.byte_weights
            or set(self.source_strata.values()) != set(self.byte_weights)
            or any(
                not value.strip() for value in (*self.source_strata, *self.byte_weights)
            )
            or sum(self.byte_weights.values()) > 10000
        ):
            raise ValueError(
                "sampling requires matching source strata and bounded positive byte weights"
            )
        return self


class TokenizerTrainConfig(StrictModel):
    schema_version: Literal[1]
    vocab_size: int = Field(ge=260)
    min_frequency: int = Field(default=2, gt=0)
    max_documents: int = Field(gt=0)
    output_dir: Path
    dataset: DatasetConfig
    # Adds this template's special tokens to the vocabulary, so a model
    # pretrained on plain text can later be tuned on conversations that use it.
    # Defaults to the dataset's own template.
    chat_template: str | ChatTemplate | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Opt-in atomic control vocabulary reserving IDs 4..19 for agentic/tool use.
    control_protocol: Literal["none", "agentic_v1"] = Field(
        default="none", exclude_if=lambda value: value == "none"
    )

    @property
    def template(self) -> ChatTemplate:
        return (
            self.dataset.template
            if self.chat_template is None
            else resolve_chat_template(self.chat_template)
        )

    sampling: TokenizerSampling | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def authenticated_sampling(self):
        _ = self.template
        if self.control_protocol == "agentic_v1" and self.vocab_size % 256 != 0:
            raise ValueError(
                "control_protocol=agentic_v1 requires vocab_size to be an exact multiple of 256"
            )
        if self.sampling is not None and (
            self.dataset.source != "local_text"
            or self.dataset.corpus_release_path is None
            or self.dataset.corpus_export_path is None
            or self.sampling.max_fit_bytes > self.dataset.train_max_tokens
        ):
            raise ValueError(
                "stratified sampling requires a verified corpus LM export and a compatible byte budget"
            )
        return self
