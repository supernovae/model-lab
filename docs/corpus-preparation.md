# Corpus preparation

For a training corpus of billions of tokens drawn from several sources, Lab
prepares data in stages, each producing an immutable, verifiable artifact:

1. **Acquire** pinned sources into snapshots.
2. **Admit** rows or files: draft decisions, inspect a sample, review.
3. **Split** documents into train, validation and test by family, so related
   documents never cross splits.
4. **Build and freeze** a release: normalized documents, rights evidence and
   lineage.
5. **Export** a view of the release for a tokenizer and base config, fit the
   tokenizer and **materialize** a token mixture.
6. **Prepare** the mixture for training like any other dataset.

Every stage verifies its inputs, resumes after interruption from its last
committed point and refuses to publish a partial result. For a dataset that one
snapshot covers, [`klab data snapshot`](datasets.md#pin-a-dataset) is enough;
use this pipeline when you need admission review, family splits, rights
tracking or a mixture of sources.

`tests/fixtures/corpus-sample` is a small offline project that runs through
every stage.

## Run it as phases

A project's stages are listed once in a `preparation.json` phase map. Lab
expands each phase into its exact command and runs one supervised phase at a
time, with resource accounting:

```sh
klab attempt init --ledger "$LEDGER" --contract contract.json --contract-sha256 "$CONTRACT_SHA256"
klab attempt phase-command --plan preparation.json --attempt-root "$ATTEMPT" \
  --label acquire --bindings-json "$BINDINGS"
klab attempt run-phase --plan preparation.json --attempt-root "$ATTEMPT" \
  --label acquire --bindings-json "$BINDINGS" --ledger "$LEDGER" \
  --workspace "$WORK" --policy monitor.json --preparation-policy preparation-policy.json \
  --baseline baseline.json
klab attempt status --ledger "$LEDGER"
```

`attempt init` creates the budget ledger an attempt runs under.
`phase-command` prints a phase's exact command without running it; `run-phase`
runs it under the monitor policy and charges the ledger. `attempt
bind-artifact` records an artifact produced outside the attempt. The commands
below are what the phases run. Before a long pretraining run, finish with
[`klab preflight`](pretraining-preflight.md), which checks that the phases'
outputs agree with each other.

## Acquire

```sh
klab --work-dir WORK corpus acquire PROJECT
```

A project (`corpus.yaml`) lists source declarations under `sources/`. A source
is a pinned Git repository, Hugging Face dataset shard, Wikimedia dump, tar or
zip archive, list of PDF files, MediaWiki XML dump, local file, HTTP document or
generator (see [source kinds](#source-kinds)). Acquisition writes one snapshot
per source and verifies the candidate acquisition lock before atomically
publishing it. A failed check leaves the previous lock intact. Lab checks
declared retained origins before starting acquisition work and checks the
candidate lock against both the origins and the copies before publication.

- **Transport budgets.** `corpus budget-init PROJECT` starts a durable ledger
  of bytes, retries, disk and wall time for bounded Hugging Face and Git
  transfers and for archive, PDF and MediaWiki downloads;
  `corpus budget-status PROJECT` reads it. Failed and interrupted transfers keep
  their full charge. A Git source selected by `include` patterns is admitted
  under a budget but not metered by it: Git fetches the repository itself, and
  only the snapshot's own `max_bytes` bounds what is kept. List exact blobs
  (`bounded_blobs`) to have the ledger charge each file.
- **Transport cache.** `--transport-cache DIR` or `KLAB_TRANSPORT_CACHE` keeps
  raw downloads so that a change to an acquisition field that does not alter the
  request does not re-download; see [transport cache](#transport-cache).
- **Initial feasibility gate.** A budget may set `initial_body_bytes` below
  `max_total_body_bytes`. Acquisition stops at the initial cap until
  `corpus budget-release-gate PROJECT --report REPORT --review REVIEW` records
  a reviewed decision to continue.
- **One source at a time.** For a large project, run each source as its own step:

  ```sh
  klab --work-dir WORK corpus acquire PROJECT --source-id SOURCE_ID \
    --max-new-bytes REMAINING_BYTES --min-free-bytes FREE_FLOOR_BYTES --plan
  klab --work-dir WORK corpus acquire PROJECT --source-id SOURCE_ID \
    --max-new-bytes REMAINING_BYTES --min-free-bytes FREE_FLOOR_BYTES
  ```

  `--plan` verifies everything without network access or writes. A step returns
  `source_verified` and `complete: false`; once every source is present, plain
  `corpus acquire PROJECT` publishes the lock, reusing the snapshots.
- **Restart interrupted acquisition.** Lab keeps disposable staging per
  source for work that has no verified checkpoints, including retained
  snapshot copies. Each attempt writes to a unique directory. Before it
  starts, Lab reclaims the previous attempt under the source's staging lock
  after checking the staging area's ownership marker. The lock must coordinate
  all writers. On filesystems that provide only host-local locks, use a
  separate work root per host. If Lab refuses an unsafe or unmarked staging
  area, stop acquisitions for that source, then inspect and move the indicated
  staging directory aside before retrying. An executing
  source step reclaims before measuring disk headroom. Planning, offline
  verification and existing-snapshot finalization leave disposable staging
  alone. Legacy `.acquire-*` and `.reuse-*` directories and checkpoints for
  other requests are retained for inspection. Published snapshots and the
  acquisition lock keep their existing formats.
- **Retry a bounded Hugging Face source.** Rerun the same acquisition after an
  interruption. With `bounded_shards`, completed selections are receipted
  individually. Lab skips those shards after verifying their selected bytes.
  A complete staged input body is reused only after checking its pinned
  SHA-256. Selection then restarts within that shard. Source-step plans list
  these cases under `hf_checkpoint_reuse` and reserve network transfers only
  for the remaining bodies. The plan also budgets the checkpoint metadata.
  Previous transport charges and deadlines still apply. If a checkpoint
  used for admission changes before acquisition, rerun the step for a fresh
  admission. A damaged part can use the transport cache or retry the pinned
  transfer within the existing ledger allowances. A partial source never
  appears as a snapshot or lock entry.

  Checkpoints live under the source's hidden `.hf-parts-<key>` directory
  beside the snapshots. They are bound to the acquisition declaration,
  adapter and ledger scope. Successful acquisition removes its checkpoint.
  Acquisition for Git, PDF, Hugging Face, archives and wiki dumps reports
  checkpoints for other requests so you can find retained staging data. Remove
  abandoned checkpoints only when no attempt uses them. The published
  snapshot format is unchanged.
  Use [staging-prune](#reclaim-a-superseded-staging-generation) to preview or
  remove a superseded generation under the source's lock.
- **Retry a bounded Git source.** Rerun acquisition with the same
  `bounded_blobs` declaration and transport ledger. Lab retains downloaded
  blobs in a private `.git-parts-<key>` directory beside the snapshots. It
  recomputes each staged blob's Git object ID and verifies the declared byte
  count before reuse. A complete blob incurs no new transfer, and an
  incomplete or damaged blob needs a verified cache body or an allowed
  pinned retry. The staged tree becomes the snapshot on success without
  copying the completed blobs. Previous charges and retry limits still apply.
  If a stop interrupted the ledger update after the body was written, Lab
  reconciles the matching transfer from its verified bytes and existing charge.
- **Retry a multi-file PDF source.** Rerun the same acquisition to reuse
  complete pinned files and verified extraction receipts under
  `.pdf-parts-<key>` beside the snapshots. A valid original PDF with missing
  or damaged text needs extraction again. A damaged or partial original needs
  a verified cache body or a permitted retry. Source-step plans report
  `pdf_checkpoint_reuse` as `text` when both artifacts verify and `body` when
  only the original verifies. The existing ledger governs new requests. Cold
  snapshot verification still re-extracts the text to check fidelity.
  Successful publication moves the staged files into the snapshot and removes
  the checkpoint receipts. See [recovery by source adapter](#recovery-by-source-adapter)
  for the replay boundary of each source kind.
- **Retry an archive or wiki dump.** Use the same source declaration and
  any existing transport ledger to resume from the private checkpoint beside
  the snapshots. A finished derivation is verified and published from staging.
  If only the body verifies, extraction resumes from that local body.
  With receipt-backed verification, a same-host retry can reuse the compressed
  body's signed pin check when its private file generation is unchanged. A
  missing, untrusted or stale proof falls back to hashing the body. When
  extraction still needs the body, explicit cold verification, bounded
  source steps and enforced storage ledgers check it directly.
  Archives retain signed groups of completed members, closing a group after
  128 members or 64 MiB of completed output. A retry reuses unchanged files
  from those groups and rewrites damaged or uncommitted members. Tar streams
  still need to advance through earlier members. ZIP can skip reading the
  compressed data of reused members. Groups without a valid local signature
  are rebuilt from the pinned body. Acquisition carries the checked member
  digests through lock publication. An independent cold audit reads the
  published output files.
  Sequential MediaWiki and Wikimedia dumps retain signed output prefixes.
  A checkpoint binds the JSONL bytes, selected-page receipts, and XML
  position to the pinned dump. Retry verifies the retained prefix once and
  scans earlier XML to reach that position. It resumes page selection and
  writing at the first unfinished page. If a group is damaged, retry keeps
  the last verified prefix and rebuilds the rest. The attempt's resource
  receipt reports reused pages and output bytes.
  Archive and MediaWiki downloads can continue a partial body with an HTTP
  byte range. Lab reads the retained prefix once into the running hash,
  validates the response's byte range, and verifies the full SHA-256 pin
  before extraction. A server that returns a full body can supply a fresh
  copy. A malformed range leaves the prefix available, and a digest mismatch
  discards the assembled candidate. Metered retries charge actual body bytes
  and retain the full-body reservation to cover servers that return a full
  response.
  Archive and MediaWiki source-step plans report `pinned_checkpoint_reuse` as
  `derivation`, `body`, or null. `pinned_partial_bytes` reports the available
  prefix of an unfinished download. A complete candidate that verifies can be
  promoted without a new request. If the current generation lacks a verified
  body, Lab can reuse a committed body from an earlier generation for the
  same source and adapter. It checks the newest eligible candidate against
  the current byte cap and pins, then moves the verified file under the
  source's adapter lock. Extraction uses the current generation's rules.
  When opening a staging generation or adopting its body, acquisition uses
  the lock to remove older staging directories that contain only the empty
  directory layout. Older generations with bodies, derived output, or other
  entries stay available for inspection.
  A standalone plan verifies bytes without moving them. Within the same
  command, the locked retry and publication reuse admission verification
  when the filesystem fingerprint still matches. Publishing
  removes the downloaded body after the snapshot rename is durable. A retry
  that verifies an already-published snapshot reclaims the matching staging
  directory if the snapshot was moved out of it. Wikimedia commits its
  body after the official checksum and declared pins verify, then rechecks
  SHA-1 and any declared SHA-256 pin together on resume. A complete
  download left before that commit can also be promoted after rechecking
  the pins. An incomplete or damaged Wikimedia body needs a verified cache
  hit or a fresh download.
- **Observed rather than enforced limits.** On a local workflow where the owner
  wants time, network or storage observed rather than capped,
  `corpus budget-observe-time`, `budget-observe-network` and
  `budget-observe-storage` switch that one policy on the existing ledger, with
  `--owner` and `--approval-reference`. History and charges are kept. Storage
  observation still enforces a `--min-free-bytes` floor.
- **Finalize without fetching.** `corpus acquire PROJECT --require-existing`
  publishes a lock from snapshots already on disk and refuses if any source is
  missing; it never downloads. `--offline` verifies an already published lock.
- **Reuse a retained snapshot.** A `reuse_only` source verifies the declared
  origin before acquisition work and verifies a new copy before publication.
  Lock finalization uses those checks while each snapshot's filesystem
  fingerprint and exact manifest still match. A later command can use the
  host-local receipts when eligible. A separate cold audit verifies both the
  origin and the copy from bytes.
- **Retained subsets.** A Hugging Face source can declare
  `acquisition.retained_subset` to take a seeded 1% row sample of an existing
  snapshot (pinned by path and digests) without any network access. Keep both
  snapshots for full build and release verification. Warm receipts track the
  retained parent alongside the subset. Parent changes force verification
  from bytes, and a missing parent blocks verification. Existing receipts
  for retained subsets refresh the first time they are used with this check.
- **Preview.** `corpus preview DECLARATION --input-root INPUTS --output NEW_DIR`
  shows seeded sample excerpts from acquired JSONL in place, without copying or
  admitting anything.

### Recovery by source adapter

A published immutable snapshot can be verified and reused even if a stop
prevented publication of the project lock. Inside an unfinished snapshot,
the source adapter determines what is reusable. Archive and MediaWiki
downloads can reuse a partial body when the server supports byte ranges.
Metered retries preserve existing charges and need available allowance in
the ledger.

| Source | Reusable work inside an unfinished source | Work replayed on retry |
| --- | --- | --- |
| Local files | The local inputs are still available. Acquire reads their current bytes. | Copy and hash the selected files again. |
| Pinned HTTP document | The optional transport cache can serve the verified body and recorded retrieval headers. | Copy and verify the body from cache, or download it. |
| Git with `bounded_blobs` | Complete staged blobs that match the declared sizes and object IDs. A verified cache body can supply a missing blob. | Transfer incomplete or damaged blobs as needed and verify the snapshot. |
| Git with `include` | The optional transport cache can reuse a verified bare repository at the pinned commit. | Recheck the repository and extract the selected files again. Without the transport cache, acquire calls Git fetch again. |
| Hugging Face with `bounded_shards` | Receipted selections and complete staged bodies that match their pins. | Transfer incomplete bodies as needed, then select rows for unfinished or damaged shards. |
| Hugging Face with `include` | The Hub client's download cache can supply files at the pinned revision. | Resolve the file set through the Hub client, validate selected rows and copy the selected files again. |
| Hugging Face retained subset | The verified local parent snapshot. | Replay the bounded selection from the parent. Cold verification also checks the derivative against its parent. |
| PDF documents | Verified originals and receipted extracted text. | Transfer or extract unfinished and damaged documents as needed. Cold verification also re-extracts the published text. |
| Tar, compressed tar or ZIP archive | A staged download prefix, complete body, signed member groups, or verified staged derivation. The optional transport cache can supply a missing body. | Request the remaining bytes from a range-capable server. Scan headers and extract damaged or uncommitted members. Plain TAR seeks over unneeded payloads, gzip TAR decodes the preceding stream, and ZIP uses its directory. A finished derivation is verified and published. |
| MediaWiki dump | A staged download prefix, complete body, signed output prefix, or verified staged derivation. The optional transport cache can supply a missing body. | Request the remaining bytes from a range-capable server. Read the retained JSONL prefix once, scan earlier XML, and render the remaining pages. A finished derivation is verified and published. |
| Wikimedia dump | A verified staged body, signed sequential output prefix, or completed derivation. With `multistream_index`, verified range groups, the complete range plan, and member outputs also survive a stop. | An indexed retry decodes unfinished range groups or extraction members as needed. A sequential retry verifies the output prefix, scans earlier XML, and renders the remaining pages. Without a verified staged body or cache entry, acquisition fetches the checksum manifest and dump. |
| Deterministic or recorded-response generator | Acquisition records the declared generator identity without producing documents. | Recreate the metadata-only snapshot if it was unfinished. Generation follows the build workflow. |

The [retained acquisition replay trials](design/corpus-workarea.md#interrupted-transfer-and-file-selection)
measure selected-file and transfer restart boundaries for Git and archives.

A hard kill can leave a transient `.acquire-*` directory containing an
entire staged payload. On the next staging attempt for that source, Lab
reports existing directories and retains their contents because another
acquisition may still be writing there. To reclaim the space, confirm all
acquisitions using that source's work directory have stopped before
removing the reported transient directories.

A cache hit avoids body transfer. It still re-hashes the cached input and
performs the local work listed above. A host-local verification receipt can
also avoid repeating a cold check on a published snapshot. See the
[measured replay cases](design/corpus-workarea.md#acquisition-replay-measurements)
for the distinction between transfer, extraction and publication costs.

### Reclaim a superseded staging generation

Use the generation digest from an `older acquisition staging found` message
or from the suffix of the source's `.ADAPTER-parts-<generation>` directory.
Pass the current project recipe to preview that exact generation.

```sh
klab --work-dir WORK corpus staging-prune PROJECT --source-id SOURCE \
  --generation GENERATION
```

The JSON report includes the path, file count and logical bytes. The preview
reads filesystem metadata. The selected directory can contain reusable work
for an earlier recipe. After deciding it can be discarded, repeat the same
command with `--apply`.

```sh
klab --work-dir WORK corpus staging-prune PROJECT --source-id SOURCE \
  --generation GENERATION --apply
```

Removal holds the source's adapter lock and checks the directory again. Lab
refuses the current recipe's generation, an active adapter writer, and unsafe
directory trees, including symlinks, hard-linked files, and mounts. The
command applies to checkpointed archive, MediaWiki, Wikimedia, Hugging Face,
Git and PDF acquisition. Use the current ledger for a budgeted project. The
generation's logical bytes can differ from the space released by the
filesystem.

### Verify Wikimedia multistream ranges

Use local copies of a declared Wikimedia dump and its bzip2 index, with
the index's known SHA-256 from the same release. For example, for a source
whose index fits these limits, run the following command.

```sh
klab corpus plan-wikimedia-ranges PROJECT --source-id SOURCE --dump DUMP.bz2 \
  --index INDEX.txt.bz2 --index-sha256 INDEX_SHA256 --max-index-bytes 8388608 \
  --max-index-expanded-bytes 67108864 --max-members 10000
```

The planner verifies the dump pins and index SHA-256, then reads the
bzip2 members in order. It checks the XML namespace, site and language,
refuses truncated members or pages that cross a member boundary, and
compares each member's ordered page IDs with the index. It prints JSON
with the input digests, the verified XML context, and each member's
compressed start and exclusive end, expanded size, page count and
ordered page-ID digest. Each digest hashes the decimal IDs in source
order, with a newline after each ID. Header and footer members appear
even when they contain no pages. Index titles are descriptive. Page IDs
bind the index to the content. [Wikimedia multistream format](https://meta.wikimedia.org/wiki/Data_dumps/Dump_format#Multistream_dumps)

Set the declaration's compressed and decompressed byte bounds for the
whole dump. The planner verifies every member, including pages past
the acquisition selection limits. It also caps index lines at 64 KiB
and XML nesting at 64 levels. The command reads local files and prints
a plan.

To use member checkpoints during `corpus acquire`, add `multistream_index`
inside the Wikimedia source's `acquisition` options.

```yaml
multistream_index:
  uri: https://dumps.wikimedia.org/enwiki/20261101/enwiki-20261101-pages-articles-multistream-index1.txt-p1p256.bz2
  expected_sha256: INDEX_SHA256
  max_bytes: 8388608
  max_expanded_bytes: 67108864
  max_members: 10000
  max_member_expanded_bytes: 67108864
```

Use the matching dated index and its known SHA-256. Acquisition verifies
the entire dump at the declared decompressed-byte bound before publishing
a snapshot. The XML header must fit `max_header_bytes` (default 1 MiB).
Each visited member must fit the declared expanded-member bound.

While building the range plan, acquisition commits verification metadata
after each group of up to 64 physical bzip2 members. A retry checks the
dump pins once and passes the verified file fingerprint to the planner.
The planner reads the pinned index, verifies saved receipts, and resumes
the XML scan from verified member boundaries. It may reread the bounded
XML header to restore the parser context. A stop during planning loses at most
one uncommitted group of verification work. A damaged receipt makes its
group eligible for rebuilding. The final plan still covers every member,
including those beyond the selected prefix. The standalone
`corpus plan-wikimedia-ranges` command verifies both input digests itself
and writes no checkpoint files.

Selection runs in source order so the scan, selection, and output limits
apply even inside a member. Acquisition can start extracting the selected
prefix from verified groups while the rest of the range plan is pending.
The selected JSONL is kept in member checkpoints and in the staged
snapshot during assembly. A retry verifies and reuses completed member
outputs, including those committed before the whole plan finished. A
failure anywhere in the range plan prevents snapshot publication.
Acquisition removes its checkpoints after publication.

Use `--wikimedia-checkpoint-members` to commit up to 64 consecutive
extraction members in one receipt. The default is one. Extraction groups
stay within a verified range group and share one staged JSONL file. A
restart checks and copies a finished group's JSONL in a single read. If
verification fails, Lab discards that copy and rebuilds the group. A hard
stop during extraction can require redoing the active group, up to the
configured number of members. Use the same group size on retry to reuse
those checkpoints. Changing the group size can leave the earlier receipts
in staging until publication.

```sh
klab corpus acquire PROJECT --wikimedia-checkpoint-members 8
```

Indexed acquisition can overlap bzip2 decoding with ordered selection.
Set an explicit budget for expanded bytes held ahead of the current
member. The largest member eligible in the current batch sets the per-slot
allowance. Available RAM, CPU affinity and `--workers` can lower
concurrency. The default budget is zero. Near a selection limit, workers
may finish decoding unused members in memory. Only selected rows are
staged, and the output and its identity are independent of worker count.

```sh
klab corpus acquire PROJECT --workers 3 --wikimedia-prefetch-bytes 67108864
```

To try process-based XML parsing, pass `--wikimedia-parse-bytes` along with
the decode budget. When there is room for multiple worker slots, Lab
divides the candidate JSONL budget across them. Each worker decodes and
parses its member. The coordinator cuts the candidates in source order
at the exact remaining scan, selection, and output limits. A worker that
cannot prepare a valid candidate within its bound leaves that member for
ordered serial extraction if needed. Candidate results stay in memory.
The selected member checkpoints are reusable across worker settings.

```sh
klab corpus acquire PROJECT --workers 3 --wikimedia-prefetch-bytes 67108864 \
  --wikimedia-parse-bytes 67108864
```

`--wikimedia-parse-bytes` defaults to zero. The byte budget covers candidate
JSONL payloads across the active window. The host memory estimate also
accounts for parser state, row positions, and process serialization.

A partial indexed acquisition is bound to the adapter implementation. After
an adapter update, the next attempt uses a new staging directory, verifies a
new range plan and extracts the selected prefix again. Lab checks at most
one eligible older committed dump and moves it into the current generation
if its SHA-1 and any declared SHA-256 match. The transport cache or a fresh
download supplies the dump if the candidate fails verification. The pinned
index is fetched if its cache entry is missing or invalid. Lab reports and
retains old `.wikimedia_dump-parts-<key>` directories with derived checkpoints,
unmatched or partial inputs, or other entries. Once all acquisitions for
that source have stopped, inspect those directories before removing abandoned
ones. Published snapshots remain reusable after verification.

### What identifies an acquisition

A snapshot's identity (`declaration_sha256` in its manifest, the acquisition
lock and the build identity's `lock`) depends only on what determines the
acquired bytes: `id`, `kind`, `canonical_uri`, `revision` and the whole
`acquisition` block. That block holds Git patterns and pinned blobs, Hugging
Face shards, row qualification and retained subsets, archive, PDF, MediaWiki and
Wikimedia pins and bounds, local file names and generator names. For a Git
source selected by `include` patterns, `rights.nested_metadata_path` is part of
the identity too, because the acquisition retains that file even when no
pattern selects it. For a local source, the file paths are not (only the
logical names), so moving a recipe does not orphan its snapshot.

Everything else is read only by builds and releases and never touches the
snapshot: `license`, `license_url`, `notes`, `rights` (including
`allowed_boundary_paths`, which classifies files after acquisition),
`explicit_training_restriction`, `domains`, `document_kinds`, `source_family`,
`origin` and `markdown_documents`. Editing them re-acquires nothing. They are
bound by the build identity instead, which records every source's full
declaration: a new rights statement is a new build, and release verification
refuses a `sources.json` row, license report or build identity that differs from
the declaration the build ran with.

### Transport cache

Editing an acquisition field that changes the identity (a larger cap, a wider
`include`) makes the snapshot stale, so acquisition downloads again. A transport
cache keeps the raw downloaded bodies, keyed by what was requested rather than by
the declaration, so a re-acquire after such an edit makes no request when the
request itself is unchanged.

It is a host setting, never recipe content: no recipe field names it. Choose the
directory per command or per host, in this order, and without one nothing is
cached:

```sh
klab --work-dir WORK corpus acquire PROJECT --transport-cache /pool/klab-transport
export KLAB_TRANSPORT_CACHE=/pool/klab-transport
```

It may live on a different disk from the work root (bodies are copied into
snapshot staging, which stays in the work root). Pre-fill it in the background,
with no snapshots written:

```sh
klab --work-dir WORK corpus cache-fill PROJECT --transport-cache /pool/klab-transport
klab corpus cache-fill PROJECT --source-id SOURCE_ID
klab corpus cache-list --verify
klab corpus cache-prune
```

`cache-fill` makes the same requests acquisition would and charges the
project's transport ledger the same way; a body already cached is re-hashed, not
fetched. `cache-list --verify` re-hashes every entry. `cache-prune` removes
entries that no longer verify, bodies no entry refers to (only after an hour, so
a concurrent writer is safe) and stale scratch. It never removes a valid entry;
delete cold storage you no longer want yourself. Copying a cache directory
between hosts seeds the other host, because nothing in it is trusted.

**What is stored.** Exactly the bytes acquisition downloads, and nothing it
derives: Hugging Face shard files (`bounded_shards`), archives, PDF files,
MediaWiki and Wikimedia dumps, an HTTP document, each GitHub blob of a
`bounded_blobs` Git source, and a bare Git repository for a Git source selected
by `include` patterns. Layout:

```text
bodies/<aa>/<sha256>      raw body, read-only, named by its own SHA-256
keys/<key-digest>.json    the request (kind, URL, revision, pinned SHA-256,
                          SHA-1 or Git blob id) and the body it resolved to
git/<key-digest>.git      bare repository for a pattern-selected Git source
tmp/                      private staging; bodies are published by atomic rename
```

The key digest covers the request only, so two requests that differ in kind,
URL, revision or pin never share an entry. Not cached, and why: a Hugging Face
source that selects files by `include` pattern (`snapshot_download` resolves the
file list over the network and has no pinned body), `retained_subset` (derived
offline from an existing snapshot), `local` files and generators (no network).

**Never trusted.** Every use re-hashes the body while copying it into snapshot
staging and checks the entry against the request and its pins (the declared
SHA-256, Git blob id or SHA-1). A truncated, altered or mismatched entry is
reported on stderr and downloaded again, replacing it. A Git repository is
reused only when `git fsck` re-hashes all of its objects and the pinned commit
is reachable, and each selected blob is checked against its object id. A body
is stored only after it matched its pin, so bytes from a server that miss the
pin are never cached. Writes are atomic and concurrent acquires and fills may
share one directory.

**Budget and receipts.** A hit reserves nothing and charges the ledger zero
body and zero metadata bytes. It also skips the pinned metadata cross-checks
(Hugging Face `paths-info` and splits, GitHub commit and tree), because the
cached bytes are verified against the pins in the declaration itself. A miss
downloads, charges as before and fills the cache. The acquisition lock records
each body under `transport_cache` for its source: `served_from` (`cache` or
`network`), `cache_key`, `sha256` and `bytes`. It sits outside the snapshot
identity, so the same bytes give the same snapshot whichever served them; an
HTTP document's recorded ETag and dates replay the original retrieval.

**Rights.** The cache is operator-local cold storage of exactly the bytes you
were entitled to fetch. Treat it with the source's license and access terms:
a hit does not recheck that access to a gated or private dataset still holds,
the files are as readable as the directory permissions make them, and it is
never published or committed. Declared rights, licenses and release policy are
applied to snapshots as always, not to the cache.

### Source kinds

Every downloaded body is pinned by SHA-256 and refused if a byte differs, and
every source carries the same [rights](#rights) fields. These three kinds reach
reference collections that have no Git mirror or Hugging Face copy. Each is
immutable, so a verified snapshot is reused rather than fetched again, and each
can run as a `--source-id` step under a transport budget.

**`archive`**: one tar, tar.gz or zip file, such as the IETF RFC collection.
Every regular member matching `include` (and no `exclude`) becomes one snapshot
file, so one document:

```yaml
id: ietf_rfcs
kind: archive
canonical_uri: https://www.rfc-editor.org/in-notes/tar/RFC-all.tar.gz
revision: "2026-11-01"
license: LicenseRef-IETF-Trust-Legal-Provisions
license_url: https://trustee.ietf.org/license-info
explicit_training_restriction: unknown
rights:
  training_eligibility: review_required
  redistribution_mode: metadata_reconstruction_only
  license_references: [https://trustee.ietf.org/license-info]
  notices: [Retain the IETF Trust copyright notice of each RFC]
domains: [standards]
document_kinds: [specification]
source_family: ietf
acquisition:
  expected_sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
  format: tar.gz            # tar, tar.gz or zip
  include: ["rfc*.txt"]
  exclude: ["rfc-index.txt"]
  max_archive_bytes: 700000000   # the downloaded body
  max_expanded_bytes: 2000000000 # archive extent scanned, including plain TAR seeks
  max_members: 12000
  max_member_bytes: 5000000
  max_bytes: 1500000000          # all selected members together
```

Members are streamed, never extracted by the archive library. Any member with an
absolute path or `..` refuses the whole archive; a selected member that is a
symbolic link, hard link, device, sparse or encrypted file is refused, and two
selected members may not share or nest inside one path. The snapshot records
each member's path, size and SHA-256 and the archive's digest and size.
Extraction from a pinned plain TAR seeks past excluded and intact staged
members. Their extents still count against `max_expanded_bytes`. Gzip TAR
decodes the sequential prefix. Both TAR readers process member headers
without retaining the parsed header history.
Extraction counts staging bytes and inodes as files grow and checks the
completed staging tree before publication. During extraction it persists
diagnostic resource counters when 128 more members have been opened or
64 MiB more have been written. A hard stop can leave the last periodic
reading. Completion and handled errors persist the latest counters. The
observable storage floor is still checked at file creation and after writes.
`admission-draft` writes one decision per member, as for Git files, and
`split-inventory` gives each member the family hint `archive-member:SOURCE:PATH`.

**`pdf_documents`**: a list of pinned PDF files, such as NIST special
publications, NASA handbooks or NTSB and CSB reports. The extracted text of
each PDF is one document. It needs the optional `pdf` extra
(`uv sync --locked --extra pdf`), which installs pypdf:

```yaml
id: nist_sp
kind: pdf_documents
canonical_uri: https://csrc.nist.gov/publications/sp
revision: "2026-11-01"
license: LicenseRef-US-Government-Work
license_url: https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications
explicit_training_restriction: none_found
rights:
  training_eligibility: review_required
  redistribution_mode: metadata_reconstruction_only
  license_references: [https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications]
domains: [security]
document_kinds: [standard]
source_family: nist
acquisition:
  documents:                  # sorted by name
    - name: NIST.SP.800-53r5.txt  # the extracted text's snapshot path
      url: https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf
      expected_sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
      max_bytes: 12000000
  extraction: {engine: pypdf, version: 7.0.1, max_seconds: 120}
  max_pages: 1000             # per document
  max_text_bytes: 50000000    # all extracted text together
```

Text is extracted page by page in order, with LF newlines, trailing spaces
removed and pages joined by a blank line. Each PDF is extracted in a child
process that is killed after `max_seconds` (default 120), and a PDF that takes
longer is refused. A PDF without a text layer is refused; there is no OCR. The snapshot keeps each PDF's bytes under `pinned/` beside the
text and records both digests, the page count and the exact pypdf version.
Verifying the snapshot extracts the text again from the pinned bytes and
refuses it if the text differs or the installed pypdf is not the declared
version, so the text is always reproducible from the bytes. Admission and
family hints work per file as for archives, with the hint
`pdf-document:SOURCE:NAME`.

**`mediawiki_dump`**: a pinned XML export (`dumpBackup.php` or
`Special:Export`, saved to a file) of any MediaWiki site, such as the Cynefin
wiki. It reuses the Wikimedia page parser; each selected page is one JSONL row
with its title, page and revision IDs and a `site_url?curid=ID` link:

```yaml
id: cynefin_wiki
kind: mediawiki_dump
canonical_uri: https://example.org/dumps/cynefinwiki-20261101.xml.gz
revision: "20261101"
license: CC-BY-SA-4.0
license_url: https://creativecommons.org/licenses/by-sa/4.0/
explicit_training_restriction: none_found
rights:
  training_eligibility: eligible_with_obligations
  redistribution_mode: redistributable_under_source_terms
  spdx_expression: CC-BY-SA-4.0
  license_references: [https://creativecommons.org/licenses/by-sa/4.0/]
  notices: [Attribute page authors and share alike]
domains: [management]
document_kinds: [wiki_article]
source_family: cynefin
acquisition:
  expected_sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
  compression: gzip           # bz2, gzip or none, matching the file suffix
  dbname: cynefinwiki         # must match the dump's siteinfo
  language: en                # must match the dump's language
  site_url: https://example.org/index.php
  namespaces: [0]
  max_compressed_bytes: 50000000
  max_decompressed_bytes: 500000000
  max_scanned_pages: 100000
  max_selected_pages: 50000
  max_emitted_bytes: 400000000
```

The URL must name a dump file; a live API or query URL is refused. Redirects,
pages outside `namespaces` and pages whose title or text marks them as
non-free or not for training are skipped. For `language: en`, predominantly
non-Latin pages are skipped too. Documents carry the declared `language`; every
other source's documents are labelled `en`. Each page's family hint is
`mediawiki-page:DBNAME:PAGE_ID`. `admission-draft` does not yet cover
`mediawiki_dump` or `wikimedia_dump` rows, so they go through `corpus build`
without a reviewed admission.

## Admit

```sh
klab corpus admission-draft PROJECT --template template.json \
  --policy-document policy.json --output draft.json
klab corpus inspect-admission --draft draft.json --policy-document policy.json \
  --selection selection.json --output inspection --max-input-bytes 1073741824 \
  --max-excerpt-bytes 2048 --max-output-bytes 16777216
```

`admission-draft` writes a conservative decision (qualify, exclude or
quarantine) for every row or file of the verified snapshots. `inspect-admission`
draws a deterministic sample for a reviewer; reissuing it after an interruption
resumes. A reviewed admission must be bound to that inspection (it needs
`rights.training_use: explicit_eligibility_required`).

### Qualifying Hugging Face rows

A bounded Hugging Face source can declare `acquisition.qualification` with a
profile and the original row fields to use:

```yaml
qualification:
  profile: code
  family_fields: [repo_name]
  language_field: language
  allowed_languages: [Python, JavaScript, TypeScript, Go, Rust, Shell, SQL, Markdown]
  repository_field: repo_name
  path_field: path
  license_field: license
  license_labels: {mit: MIT, apache-2.0: Apache-2.0, bsd-3-clause: BSD-3-Clause}
```

- **`code`** groups a whole repository into one family and quarantines rows
  with missing or unmapped license labels, disallowed languages, vendored or
  generated paths, detected credentials or conflicting notices.
- **`synthetic_text`** requires `family_fields` and
  `synthetic_provenance_fields`; only the acquisition `text_field` becomes text.
- **`web_text`** requires family fields and optionally an allowed language
  list. Dotted paths such as `metadata.url` reach nested fields.

An admission template may also set `row_use_policy.mode: record_attribution` for
such a source: rows keep their license labels and notice lines (unknowns
included) as attribution rather than passing a license allowlist, and rows with
a known explicit restriction are listed by original-row digest with the basis
and evidence, then excluded.

## Split

```sh
klab corpus split-inventory PROJECT --output inventory.jsonl
klab corpus freeze-splits PROJECT --inventory inventory.jsonl --clusters clusters.yaml --output splits.yaml
```

`split-inventory` records document IDs and family hints from verified
snapshots. A reviewed family-cluster declaration merges related families, maps
sources to strata and sets the seed; `freeze-splits` assigns whole families to
splits.

- **`split_weights`** sets family ratios, for example
  `{train: 98, validation: 1, test: 1}` (8/1/1 by default). They are ratios of
  families, not of bytes or tokens. A stratum needs at least as many eligible
  families as the weights' sum.
- **`family_fields_by_source`** groups a source's rows by original fields (for
  example `{cosmopedia_shard: [prompt]}`) without reacquiring it. Rows missing
  those values cannot enter training splits.
- **`prior_family_inventory`** adds a new release while keeping an earlier
  release's family assignments fixed. In the ordinary route, the inventory
  streams alongside the verified documents and checks its exact file digest
  during parsing. A reordered suffix uses a compact disk index. The completed
  preparation route uses the authenticated retained inventory member.
- **Output.** The splits YAML points to a digest-named
  `assignments-DIGEST.jsonl` companion; keep the two together. Exact content
  that would cross splits, or a family spanning strata, is refused.
- **Bundle reads.** The loader validates the same split YAML bytes it parses.
  Both freeze routes hand the checked assignment and candidate digests
  forward to the next command. Receipt-backed loads reuse those digests
  for unchanged generations. An unsigned or changed member is read and
  checked against its expected digest. Assignment lookup checks the digest
  while parsing the ordered rows.
- **Interrupted?** Repeat the identical command with `--recover`. It
  revalidates inputs and every existing member, then publishes only what is
  missing; a conflicting file stops it.
- **`--reuse-completed-preparation`** freezes from an already completed local
  inventory and admission without repeating source verification. The receipt
  records which checks were deferred.

On a synthetic Linux tmpfs workload with 100,000 ordered prior documents
and about 1 KiB of text per document, the ordinary prior join took 1.659 s
after release verification, down from 3.545 s. Logical process reads fell
from 747.47 MB to 138.72 MB and the operation database from 512.11 MB to
36.54 MB. Peak RSS stayed near 61–62 MiB. These are medians of three runs
against #652. The family, stratum and content binding digests matched.
This comparison excludes cold verification, reordered inventories and
production storage.

Two warm NVMe pairs loaded a frozen bundle with 2 million synthetic
assignments (198 MB) and the retained 4.88 GB Workshop family inventory
as the candidate fixture. With the member digests already signed, logical
reads fell from 403.03 MB to 0.34 MB. Time fell from 324–326 ms to
37–38 ms. One explicit cold load per implementation read 5.286 → 5.082 GB
and took 2.451 → 2.260 s. These were logical reads from cached pages.
Every load returned the same split declaration and assignment digest.
The trial isolates project loading from split production and native joins.

## Build and freeze

```sh
klab --work-dir WORK corpus plan PROJECT --json
klab --work-dir WORK corpus build PROJECT
klab --work-dir WORK corpus freeze BUILD
```

`klab corpus freeze BUILD --share-stage-artifacts` publishes verified
transform outputs by digest in `WORK/artifacts/corpus/release-stages`.
`klab corpus freeze BUILD --share-document-artifacts` publishes the release's
`documents.jsonl` and `spans.jsonl` by digest in
`WORK/artifacts/corpus/release-documents`.
`klab corpus freeze BUILD --share-lm-views` publishes the LM train,
validation and test text files in `WORK/artifacts/corpus/release-lm-views`.
The options can be combined. They use same-filesystem moves and bind the
physical placement into the release ID. When another release has the same
output digest, freeze authenticates the stored file before consuming the
duplicate staging copy. The receipts track the shared file generation.
When a verified file of at least 64 MiB moves into a digest store, freeze
records its new generation in a host-local signed placement receipt.
Matching receipts allow subsequent freezes in verified-reuse mode to
authenticate the same payload through metadata. Explicit cold verification
checks the bytes. Smaller members use the existing file verification path.
`corpus plan --build BUILD --inspect-verification` reports matching retained
placements as receipt-backed candidates and counts their bytes once per
digest. The plan inspects metadata and the signed records.

Retry interrupted publication with the same placement options. For a
shared document or span authenticated during recovery, staged verification
reuses that hash check while the file generation matches. Semantic replay
still reads the rows it validates. Referenced files are retained release
artifacts. Keep them with the release and its source snapshots when moving
a work area. Use Corpus commands or the verified release reader to resolve
shared members. Completed local preparation uses its retained publication.

To preview LM view placement, run
`klab corpus plan --build BUILD --share-lm-views --json`. LM lineage files
stay with each release. `klab corpus export` resolves shared view paths
for the tokenizer and training configs. When composing a token-mixture
config, use the exported dataset's `validation_path`. Keep the shared view
store with the release manifests and source snapshots when moving the work
area. See the [shared LM view measurements](#shared-lm-view-measurements).

Sharing a released view, document or span file requires exact bytes. Build still
renders its project-scoped files. A change to selection, duplicate policy
or row order can produce different release payloads. Source-level normalized
partitions continue to be reused separately during preparation.

Ordinary native disk builds can skip writing the flat evidence span file:

```sh
klab --work-dir WORK corpus plan PROJECT --reference-normalized-spans --json
klab --work-dir WORK corpus build PROJECT --reference-normalized-spans
klab --work-dir WORK corpus freeze BUILD
```

The option records a distinct build identity. Build authenticates the
ordered normalized partitions and seals their logical `spans.jsonl`
digest. If view emission is interrupted after that seal, a retry can
reuse it while the inputs still match. Freeze inherits the references
and verifies them as build inputs. `--share-document-artifacts` can
still share `documents.jsonl` by digest.

For an existing flat native build with a normalized span inventory, use
`klab --work-dir WORK corpus freeze BUILD --reference-normalized-spans`.
Freeze verifies that the normalized partitions reproduce the exact flat
digest before removing the flat file. Older builds can use inline or
digest-based publication.
Keep the referenced span files and their receipts under
`WORK/cache/corpus/normalized` when moving or retaining referenced builds
and releases.
The [explicit prune commands](#prune-shared-artifacts) account for these
references.

Three synthetic Linux tmpfs trials per size compared the span-emission
phase on fixed-width 1 KiB JSONL records. Reference sealing read the span
payload once. At 512 MiB it wrote about 7.9 KB of seal metadata in place of a
512 MiB flat span file. Restoring the flat checkpoint reread 512 MiB. Reusing
the completed projection read about 15.6 KB of metadata. These measurements
exclude normalization, indexing, other view emission and verification
replay on production storage.

| Span input | Flat emission | Reference seal | Flat checkpoint retry | Reference seal reuse |
| ---: | ---: | ---: | ---: | ---: |
| 16 MiB | 19.5 ms | 15.7 ms | 8.4 ms | 0.16 ms |
| 128 MiB | 192 ms | 116 ms | 61.9 ms | 0.36 ms |
| 512 MiB | 600 ms | 451 ms | 232 ms | 0.91 ms |

In a synthetic Linux tmpfs benchmark, verifying 256 normalized span
partitions (1 GiB total) took a median 0.854 s over three runs and read
1 GiB of payload plus about 81 KiB of process metadata and receipts.
The same flat payload took 0.421 s to hash once. Projection verification
computes the partition and logical release hashes in one read. These
measurements cover byte verification of sparse fixtures, excluding build,
semantic replay and production storage.

In a post-verification Linux tmpfs test with a 268.57 MB stage output,
the first move took 0.35 ms and preserved the inode. First reuse took
269 ms with a cold hash, and the median of three receipt-backed reuses took
72 ms. Two releases sharing those bytes retained one 268.57 MB stage file.
These measurements cover the stage publication step. Build, full release
verification and production storage were outside the benchmark.

Three Linux tmpfs runs per size measured the same handoff for two synthetic
document and span files. For 256 MiB combined, the first move read roughly
100 bytes of process metadata, first reuse read 268.86 MB including the
payload hash, and receipt-backed reuse read 0.22 MB. Each handoff left one
stored copy of each payload. The figures exclude build and semantic replay.

| Combined payload | First move | First reuse | Receipt-backed reuse |
| ---: | ---: | ---: | ---: |
| 4 MiB | 0.40 ms | 6.31 ms | 2.17 ms |
| 64 MiB | 0.37 ms | 34.51 ms | 2.11 ms |
| 256 MiB | 0.36 ms | 125.20 ms | 2.02 ms |

Inspect an existing ordinary build's freeze plan with:

```sh
klab --work-dir WORK corpus plan --build BUILD --share-stage-artifacts --json
klab --work-dir WORK corpus plan --build BUILD --share-document-artifacts --json
klab --work-dir WORK corpus plan --build BUILD --reference-normalized-spans --json
```

The freeze plan reports the release ID, the dependency order and whether
the build is ready to freeze, was interrupted during publication, or already
has a published release. It checks member locations and sizes. For shared
members, it gives the destination store and counts new store bytes, existing
candidate bytes and duplicate staging bytes by their planned actions. The
normalized span plan reports its partition count and logical bytes. Omit
the placement flags to plan inline publication. A retry must match the
interrupted placement.

Publication uses same-filesystem moves with zero payload-copy bytes. The
plan opens metadata only. This plan covers ordinary builds. Completed local
preparation uses its dedicated retained-release command option.

Inspect verification work and current scratch capacity with:

```sh
klab --work-dir WORK corpus plan --build BUILD --inspect-verification --json
klab --work-dir WORK corpus plan --build BUILD --scratch-dir /fast/disk --json
klab --work-dir WORK corpus plan --build BUILD --cold --json
```

Inspection reports each build, staged release or published release check as
`receipt`, `build_handoff`, `verify_bytes` or `after_placement`. A matching
complete receipt or verified build handoff forecasts zero verification
scratch. A check without either can reuse
lower-level proofs during verification. At an explicitly selected scratch
location, the plan reports matching narrow row index candidates and their
logical bytes. The span index is only used if the document index is rebuilt.
With `--cold`, the plan describes an independent check from bytes.

The capacity is the filesystem's currently available bytes. It uses the
nearest existing parent of a scratch directory that has yet to be created.
The plan leaves peak scratch unestimated when byte verification is required.
When the selected scratch directory has a recent measurement for the
artifact, inspection includes `prior_scratch_observation` with the attempt's
mode, completion status and sampled peaks. The previous observation and the
current receipt forecast can both appear in the same step. Inspection reads
up to 64 KiB from the progress journal tail.
These observations use metadata and perform no payload authentication or
scratch creation. Inspecting an existing signed receipt checks the source
snapshot and member file generations, so the default placement plan skips
that walk.

Three Linux tmpfs plans per size used synthetic receipts and sparse 4 MiB
source files. The matching-receipt case read about 1.95 KB of metadata at
16,384 files. The placement and missing-receipt plans read about 0.68 KB
at that size. These measurements cover planning with small build manifests.

| Source files | Placement only | Missing receipt | Matching receipt |
| ---: | ---: | ---: | ---: |
| 16 | 0.21 ms | 0.41 ms | 0.62 ms |
| 2,048 | 0.20 ms | 0.26 ms | 13.97 ms |
| 16,384 | 0.20 ms | 0.27 ms | 129.39 ms |

Three synthetic Linux tmpfs plans per size inspected 4 MiB sparse stage
files, with half of the digests already present in the shared store. The
largest plan accounted for 4.29 GB of logical build payloads.

| Stage members | Median wall time | Process reads |
| ---: | ---: | ---: |
| 4 | 0.53 ms | 1.16 KB |
| 128 | 7.31 ms | 28.24 KB |
| 1,024 | 54.96 ms | 225.41 KB |

Run `plan PROJECT` to see the native build ID, acquisition pins and stage
dependencies. If the build already exists, the plan shows whether its
payloads are still in the build directory or have moved into a release.
Otherwise it lists eligible source partitions, candidate normalized cache
hits and source bytes that need normalization. A missing lock reports
`acquisition_required`. An inconsistent inventory reports `blocked` with
a reason. In-memory and reviewed-row-admission builds report `unsupported`.

When every eligible partition has a published receipt, the plan computes
the index key. A matching published index receipt or sealed assembly also
provides the deduplication key. Retained stages report `verify_candidate`
and their payload bytes, which the build will hash before reuse.
`resume_candidate` identifies a retained checkpoint or assembly. If input
identities are still unknown, the plan leaves the dependent key unresolved.
`corpus build PROJECT --keep-stages 2` retains recent index and deduplication
results for subsequent builds. A view-only policy change can preserve both
keys. Changing raw or normalized key selection, overlap handling, or the
representative policy preserves exact group evidence and changes the decision
key. Changing whether canonical-origin evidence is collected uses a different
index key. With both upstream receipts, the plan can
also resolve the exact view checkpoint key, which binds the build ID and
the current normalized input generations.

A view `resume_candidate` reports committed document rows and checkpoint
records, the candidate prefix bytes to verify, the stage prefix bytes to
replay for its ordered digest, and the observed uncommitted output tail.
The plan checks the receipt filenames for gaps and reads only the latest
receipt and file metadata. Build authenticates the entire chain and can
resume from an earlier verified record if a checkpoint is damaged. A gap
or a short output leaves the byte forecast unresolved. Output byte counts
cover the checkpointed files.

Inspect native build storage with:

```sh
klab --work-dir WORK corpus plan PROJECT --inspect-storage --json
```

The inspection reports current filesystem capacity for the build and
normalized stores, with device IDs for paths on the same filesystem. It
totals published normalized candidate files from metadata. An incomplete
candidate inventory leaves the total logical span size unknown. When all
normalized inputs are present, the plan reports the expected flat span
output. A known view frontier also gives the candidate bytes still to append.
A build that references normalized spans has zero flat span bytes to write.
Build still authenticates its inputs and journal before reusing the prefix.

The last 64 KiB of the same build's progress journal can supply observed
logical output bytes for the sealed index, deduplication and checkpointed
view files, with their computation keys and the attempt's completion status.
`stage_storage_estimates` reports zero new stage payload bytes for a published
build or an eligible retained candidate. Reuse still depends on verification.
For a fresh or resumed stage, a prior output with the same computation key
can forecast the logical payload bytes remaining. For checkpointed views,
this subtracts the candidate committed prefix. A damaged or unresolved
frontier leaves the forecast unknown. A stage with no matching observations
leaves its fresh writes unknown. The span-specific forecast can still be
available from the current normalized inputs.

Fresh index, deduplication and view work also samples the stage's named
workspace at entry and before cleanup. Long stages can sample at progress
boundaries at most once every 30 seconds. Each sample visits at most 8,192
entries and counts a hard-linked file once. The journal reports initial and
sampled peak logical and allocated bytes, along with incomplete samples. The
planner can show a matching completed peak as a reference for repeating the
stage. These samples include staged outputs and checkpoints. Anonymous
SQLite files, unlinked mappings, physical write amplification and peaks
between samples are outside their coverage. Total peak build scratch and
fresh normalization output still require workload evidence.

On warm NVMe metadata, seven paired samples of sparse files took a median
of 0.12 ms per scan at 128 entries and 4.0 ms at 4,096. At 8,193 entries the
scan stopped at its limit, marked the sample incomplete and took 8.1 ms.

A recipe with 125,000 added synthetic rows reused normalized inputs and
rebuilt the index, duplicate decisions and views on NVMe. Across two trials
per revision, median build time was 24.88 s before instrumentation and
24.79 s after. Documents, spans, lineage, transform output and all three
LM split digests matched. The named workspace peaks were 124.84 MB for
indexing, 37.15 MB for deduplication and 783.67 MB for views. After the
test build and its stage outputs were removed, the planner forecast a
79.76 MB index payload and reported its matching historical workspace peak.
The deduplication and view estimate keys remained unresolved until their
input receipts became available.

The build progress instrumentation changes the native build implementation
digest and the source-snapshot and release verifier digests. Existing
releases stay addressable, and the new build can reuse matching normalized,
index and deduplication artifacts. Host-local receipts issued under the
previous verifier digests are refreshed through verification when reopened.

Three synthetic Linux tmpfs runs per size measured the added inspection
step over sparse normalized files and a populated progress journal. The
4,096-partition case accounted for 17 GiB of candidate files and 512 MiB of
candidate flat span appends. These timings cover storage inspection apart
from the existing build plan.

| Normalized partitions | Added inspection median | Process reads |
| ---: | ---: | ---: |
| 4 | 0.14 ms | 1.39 KB |
| 128 | 1.16 ms | 1.39 KB |
| 4,096 | 38.3 ms | 1.40 KB |

#### First-build storage from a canary

For a recipe you have acquired but have yet to build, run a canary and pass
the build path it prints to the planner:

```sh
klab --work-dir WORK corpus build PROJECT --offline --canary --canary-rows 1000
klab --work-dir WORK corpus plan PROJECT --storage-canary CANARY_BUILD --json
```

`--storage-canary` turns on storage inspection and reads the published
canary's build manifest, preparation receipts and progress journal. The
canary must come from the current project's canary workspace and match its
source pins and policy. The plan checks canary sample counts against the
published build. It reads metadata and performs no payload hashing.

`canary_calibration` reports pending and covered files and input bytes by
source. A pending partition uses its own sampled prefix where available.
Otherwise, it uses sampled partitions from the same source and file suffix.
The model scales the measured normalized document, span and rejected payload
bytes by source bytes. Retained normalization contributes its known sizes
and document counts. An unsampled format leaves the full normalization and
workspace estimates unknown. The report still includes estimates for the
covered pending inputs.

The model scales index and deduplication work by normalized document count
and inline view work by normalized document bytes. It preserves estimates
backed by exact stage keys. The named workspace scenario counts each stage's
modeled peak alongside outputs retained from earlier stages. When build and
normalized stores share a device, the model combines their estimated growth.
Resuming an in-progress stage or choosing a view placement absent from the
canary can leave the combined estimate unknown. Regular plan output still
reports any exact candidate and checkpoint bytes for those stages.

These estimates describe the supplied prefix sample. Changes in document
sizes, rejection rates, duplicates or spill behavior can change the result.
Use larger or better-covered canaries when the storage decision depends on
the estimate. The model is advisory and covers named storage. The full
incident workload and uncached rotational validation
remain in [#450](https://github.com/supernovae/model-lab/issues/450).

On an NVMe recipe fixture with 125,000 added synthetic rows, a 250-row
canary produced 325 sample documents. A 1,000-row canary produced 1,075.
Each canary took about 10 s. Each calibrated plan took 0.51 s including CLI
startup. The full build took 27.69 s. Its reconstructed named peak combines
the observed view workspace peak with retained index, deduplication and
normalized payload bytes on the same device.

| Measure | 250-row canary | 1,000-row canary | Full build |
| --- | ---: | ---: | ---: |
| Normalization payload | 392.70 MB | 393.63 MB | 392.38 MB |
| Index payload | 99.76 MB | 86.81 MB | 79.76 MB |
| Deduplication payload | 43.31 MB | 38.54 MB | 37.07 MB |
| View payload | 743.95 MB | 755.41 MB | 755.90 MB |
| Named workspace peak | 1.43 GB modeled | 1.36 GB modeled | 1.29 GB reconstructed |

Planning writes no artifacts or verification receipts. It streams the
acquisition lock and snapshot manifests, discards row-level inventories and
reads bounded file rights evidence where needed. Each lock or snapshot
manifest has a 4 MiB retained metadata limit. Large acquisition receipts
still cost a sequential metadata scan. The plan hashes normalized receipts
and reads stage receipts up to 4 MiB. It checks candidate file inventories
and sizes. Build authenticates snapshots and candidate outputs before
reuse. Candidate source byte counts describe the original inputs associated
with normalized cache locations. Stage candidate bytes cover the payloads
named by the stage receipt, with additional reads and write costs resolved
during execution.

Planning scans compact Hugging Face selected-row receipts in bounded batches.
Other valid formatting uses the same strict JSON parser used for the inventory.
Two warm scans per size on a local synthetic workload measured:

| Selected rows | Metadata read | Per-row parser | Batched scan |
| --- | ---: | ---: | ---: |
| 50,000 | 9.89 MB | 0.85–0.87 s | 0.015–0.016 s |
| 250,000 | 49.64 MB | 3.97–4.52 s | 0.077 s |
| 1,250,000 | 248.89 MB | 21.98–22.03 s | 0.39–0.47 s |

Peak process RSS was 22.0 MiB with the per-row parser and 22.2 MiB with
batching. These scans read each metadata file once and use no payload or
scratch I/O. Measure end-to-end planning separately on a production
inventory, where storage and the fraction of rows in compact form matter.

The downstream plan was measured independently on Linux tmpfs with sparse
4 MiB source files, published normalized receipts and synthetic index and
deduplication receipts. Each row is the median of three in-process plans.
The 1,024-partition case accounted for 4.29 GB of source bytes and 5.37 GB
of candidate stage payloads. Its process RSS peaked at 63.2 MiB, including
the Python process and fixture setup. These are planning measurements.

| Partitions | Median wall time | Process reads |
| ---: | ---: | ---: |
| 4 | 2.0 ms | 0.69 MB |
| 128 | 15.2 ms | 0.88 MB |
| 1,024 | 115.0 ms | 2.28 MB |

The view recovery forecast was measured separately on Linux tmpfs with 128
prepared partitions and synthetic 64 MiB checkpoints. The plan checked the
checkpoint directory, the last receipt, and file sizes. Three in-process
measurements per row left the sparse view payloads unread.

| Checkpoints | Candidate prefix | Median wall time | Process reads |
| ---: | ---: | ---: | ---: |
| 16 | 1 GiB | 1.75 ms | 29.6 KB |
| 256 | 16 GiB | 1.74 ms | 29.7 KB |
| 4,096 | 256 GiB | 3.58 ms | 29.7 KB |

Inspect shared normalized storage with:

```sh
klab --work-dir WORK corpus artifacts --json
klab --work-dir WORK corpus artifacts --source-id SOURCE --limit 20
klab --work-dir WORK corpus artifacts --release-references --source-id SOURCE --json
klab --work-dir WORK corpus artifacts --build-references --source-id SOURCE --json
```

The inventory reports published partition keys and the logical bytes of their
files, including receipts. It counts visible staging directories separately.
The default page has up to 100 rows. Use `--after` with the returned
`next_after` cursor to continue in source and key order. Totals describe the
whole selected namespace on each request. Each request scans directory
metadata and retains only one page. Concurrent changes can affect the results.
The command performs no payload reads or deletion. Its byte counts describe
retention, with no determination of which artifacts can be reclaimed.
On a local synthetic store with four sparse files per partition, a 20-row
page took 0.74–0.85 ms with 100 partitions and 42–44 ms with 5,000 partitions.
The larger scan counted 5.35 GB of logical file sizes. Both sizes had 37.9 MiB
peak process RSS.

Add `--release-references` to scan sealed published and staged release
manifests for normalized span references to the partitions on the current
page. Each row reports the number of published and staged releases. JSON
includes an example work-relative path. If a manifest is missing, invalid
or changes during the scan, the inventory reports `scan_status: incomplete`
with unknown reference counts. This scan reads manifests and directory metadata.
A zero release count only describes release manifests. Active builds,
unfinished preparation and future builds can also use a partition.

Use `--build-references` to include unconsumed builds and staged native
builds that have written `build.json` in the same scan. The inventory reports
build and release counts separately for each partition. A consumed build
passes its reference to a matching staged or published release. If the
release is missing or a native view has yet to seal its build manifest,
the combined scan reports incomplete with unknown counts. These counts
describe manifest references. Earlier preparation stages can also use
normalized partitions.

Three synthetic Linux tmpfs trials per size compared the same 20-row page
with and without the reference scan. The largest fixture had 64 span
references per release and 27.88 GB of logical normalized partition files.
The reference scan read only release manifests and process metadata.

| Partitions | Release manifests | Inventory median | With references | Scan process reads | Scan peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 20 | 1.3 ms | 7.4 ms | 0.05 MB | 44 MiB |
| 5,000 | 200 | 46 ms | 108 ms | 1.55 MB | 44 MiB |
| 25,000 | 2,000 | 223 ms | 1.29 s | 30.29 MB | 49 MiB |

Three Linux tmpfs trials per size also compared release-only and combined
inspection for the same 20-row page. Each fixture used equal numbers of
release manifests and build directories. Ten percent of the builds were
sealed native staging roots and ten percent were consumed tombstones.
The largest fixture declared 64 span references per manifest and 27.88 GB
of normalized files. The combined scan read control files and process
metadata.

| Partitions | Release manifests and build roots, each | Release-only median | Combined median | Combined process reads | Combined peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 20 | 6.4 ms | 7.7 ms | 0.10 MB | 44 MiB |
| 5,000 | 200 | 89.9 ms | 130 ms | 2.94 MB | 45 MiB |
| 25,000 | 1,000 | 576 ms | 826 ms | 28.77 MB | 50 MiB |

Inspect shared transform outputs, released document evidence and LM views, or preview
unreferenced payloads, with:

```sh
klab --work-dir WORK corpus artifacts --kind release-stages --json
klab --work-dir WORK corpus artifacts --kind release-stages --unreferenced --json
klab --work-dir WORK corpus artifacts --kind release-documents --unreferenced --json
klab --work-dir WORK corpus artifacts --kind release-lm-views --unreferenced --json
```

This view counts retained bytes once per digest. Each row gives the number
of published and in-progress release manifests in the work area that name
that digest and shows an example. Pagination uses the returned digest as
the `--after` cursor. Totals cover the whole store on each page.

The preview reads manifest and filesystem metadata. It checks the observed
release namespace and manifest generations for changes. When a scan is
incomplete, the JSON reports `scan_status: incomplete`, bounded examples of
problems and null unreferenced totals. The preview page is empty in that
case. Use the inventory as advisory retention evidence.

Three Linux tmpfs scans per size returned up to 20 unreferenced rows from
synthetic stores with ten distinct referenced payloads per release. The
largest scan counted 1.64 GB of logical payload sizes from metadata.

| Shared payloads | Release manifests | Median wall time | Process reads | Median peak RSS |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 40 | 15 ms | 0.10 MB | 44 MiB |
| 5,000 | 400 | 128 ms | 1.04 MB | 45 MiB |
| 25,000 | 2,000 | 658 ms | 5.18 MB | 54 MiB |

### Normalized annotation sidecars

#### Text-statistics sidecars

Build and inspect the text-statistics sidecar for a published normalized
partition. Get its `artifact_id` from `corpus artifacts --kind normalized`.

```sh
klab --work-dir WORK corpus annotate-normalized SOURCE/KEY --limit 20
```

The JSON includes aggregate counts, an optional page and `next_offset`.
Pass that value as `--offset` for the next page. The default limit of zero
returns aggregate counts and the artifact reference. Page size is capped
at 1,000 rows. Each normalized document gets a row in the input order,
including documents a later release policy excludes. The fields are the
document ID, UTF-8 bytes, Unicode codepoints and LF-separated lines. A
trailing LF terminates its line. Empty text counts as zero lines.

The fixed-width sidecar has 44 bytes per row. It stores the 32-byte
document ID followed by three little-endian unsigned 32-bit counts in
the order above. The receipt binds the normalized partition and its
receipt, the document bytes and the annotator implementation. It records
separate computation and payload digests. Callers can join the sidecar
to its exact input partition by document ID and ordinal. The annotator
processes one JSONL row at a time, with a 64 MiB input-row limit.

The first build verifies the normalized document digest while reading it
once. It hashes output as it writes, before publishing the completed
stage. Warm reuse verifies the receipt and file generations, then seeks
directly to a requested page. A retry after an interrupted write repeats
the unfinished partition. A view or release-policy change can reuse the
sidecar when the normalized input stays fixed. The operation holds a
normalized retention lease while reading its inputs. Later reuse requires
the exact input partition to remain available.

#### Source-language sidecars

```sh
klab --work-dir WORK corpus annotate-normalized SOURCE/KEY --kind source-language --limit 20
```

The `source-language` kind exposes separate evidence from the partition's
source declaration and upstream row metadata. The result's
`declared_language` is null when the source declares none, even if the
normalized document uses the English default. A row can report a
`row_label` and numeric `row_score` when those fields survived
normalization. A `code_context` flag identifies code documents or rows with
code qualification. An upstream label can name a programming language, and
scores retain upstream meaning. This annotator performs no language
detection. The optional selector below consumes the row label evidence.

Source-language sidecars use 45 bytes per row, in partition order. They
store a 32-byte document ID, a little-endian uint32 label code, a one-byte
code flag, and a little-endian binary64 score. The ordered `row_labels`
dictionary lives in the receipt and starts at code 1. Code 0 means the
label is missing. The maximum uint32 means the label is unusable. Labels
must fit in 64 UTF-8 bytes, and the first 4,096 distinct usable labels
are retained. Absent or unrepresentable scores use NaN on disk and null
in JSON. The totals count reported, missing, and unusable labels, code
rows, and recorded numeric scores separately.

Both kinds use the same verified partition reader and bounded page
path. Each missing annotation reads the normalized documents once. The
shared producer changes the text-statistics computation key, so the
first request after upgrade regenerates the text-statistics sidecar from
the existing normalized partition.

In three single-worker NVMe trials with cached input pages, the
source-language sidecar processed 1 million synthetic documents in a
median 3.06 s at about 60 MiB peak process RSS. It read 672.90 MB for a
672.60 MB partition, wrote 45.00 MB, and returned a warm 32-row page in
2.43 ms. On the same fixture, text statistics took a median 3.18 s on
the shared path and 3.23 s on the previous path. Both produced the same
payload digest.

#### Detected language and template lines

```sh
klab corpus annotate-normalized SOURCE/KEY --kind detected-language --limit 20
klab corpus annotate-normalized SOURCE/KEY --kind template-lines --template-min-support 4 --limit 20
```

`detected-language` keeps deterministic observations separate from upstream
`source-language` claims. It checks distinct function words in the first
8,192 codepoints for German, English, Spanish, French, and Portuguese. A
detection requires three distinct markers and a lead of two over the next
language. It reports `insufficient`, `ambiguous`, and `code` separately from
`detected`. Mixed-language and unsupported text can be misclassified.
The marker count and margin describe this heuristic. The recorded upstream
label remains the input to `train_row_language` selection.

`--memoize-content` reuses text-only detector results within a partition by
exact content SHA-256 and checks the cached prefix. The cache holds up to
256 prefixes. Use it on sources with many nearby exact repeats. Changing
the option records a separate computation key and leaves the decoded values
identical. The sidecar reports the number of detector calls it avoided.

`template-lines` samples the lowest document hashes from one normalized
partition. `--template-sample-documents` defaults to 256. It counts a
case-folded, whitespace-normalized line once per sampled document and marks
lines seen in at least `--template-min-support` sampled documents (default 4).
Each pass examines up to 128 nonempty physical lines per document. Eligible
lines have at least three whitespace-delimited words and up to 256 codepoints.
The sidecar includes a profile digest, eligible and repeated line counts, and
a flag for the line limit. It verifies source bytes during both scans and
serves later pages from compact observations. An interrupted partition repeats
its scans, and completed partitions stay reusable. Repeated content can be useful
material. Inspect the observations before using them to change a corpus.

The shared sidecar producer changes in this release. Earlier normalized
annotation sidecars are rebuilt on first use from the same normalized inputs.

Three single-worker NVMe trials used 100,000 synthetic records and about
140 MB of normalized JSONL. Template profiling and annotation took a median
0.93 s, read 280.41 MB across both passes, and wrote 3.7 MB at about 60 MiB
peak process RSS. A warm 32-row page in a fresh process took 28 ms and read
0.29 MB. On a partition with 64 distinct texts, language memoization reduced
the median from 2.65 s to 0.41 s and reused 99,936 detector results. On unique
text it took 2.68 s versus 2.59 s with the memo disabled. Sidecar payload
digests agreed within each pair.

#### Source-quality sidecars

```sh
klab --work-dir WORK corpus annotate-normalized SOURCE/KEY --kind source-quality --limit 20
```

The `source-quality` sidecar records `score`, `int_score`, and
`token_count` from the upstream metadata retained by normalization.
Scores keep their source-specific scales, and token counts describe the
upstream record. The annotator performs no scoring or tokenization.
It also records whether normalization saved a family hint, flagged its
qualification evidence as unresolved, or recorded neither. A family hint
is evidence of attribution. Admission and training rights are decided
by the existing release policies.

Each page shows null for missing or invalid fields and lists the
invalid ones in `invalid_fields`. Summaries count both states
separately. `score` accepts finite binary64 values and integers within
the exact binary64 range. `int_score` and `token_count` require integers
in the signed and unsigned 64-bit ranges respectively. A negative
upstream token count is invalid evidence.

The 57-byte rows are in partition order. Each holds the 32-byte document
ID, little-endian binary64 score, signed int64 score, unsigned uint64
token count, and one status byte. From the low bits upward, four
two-bit fields record the states for `score`, `int_score`, `token_count`
and qualification evidence. For numeric fields, 0 means missing, 1
means reported, and 2 means invalid. For qualification evidence, those
values mean not recorded, family hint recorded, and unresolved.
Unavailable numeric slots are zero on disk. The shared annotation
receipt binds the partition and payload, and warm pages seek directly
to the requested rows.

Three single-worker NVMe runs over 1 million synthetic documents with
cached input pages took a median 3.34 s at about 60 MiB peak process RSS.
The annotator read 720.37 MB for 720.07 MB of normalized input and wrote
a 57 MB sidecar. The median warm 32-row page took 2.48 ms.

#### Recorded privacy exclusions

```sh
klab --work-dir WORK corpus annotate-normalized SOURCE/KEY --kind privacy-exclusions --limit 20
```

Inspect a normalized partition's recorded `secret_or_private_identifier`
and `excluded_platform_terms_or_private_paste` outcomes. The command
reads the receipted `rejected.jsonl` member and counts the two reasons
separately. The result records the partition's exclusion policy and the
total rejection records checked. A partition prepared with
`exclusions: none` has no research-privacy screening evidence.

The result pages contain reason codes and numeric locators. They carry
no matched strings or source text. `rejection_ordinal` is one-based in
the original rejection inventory. `snapshot_row` is the one-based
sampled record ordinal when normalization recorded it, or null for a
file passage. These events precede assignment of normalized document IDs.
Each 17-byte sidecar row stores these two locators as little-endian
uint64 values (zero for an absent snapshot row), followed by reason
code 1 or 2 in the order above.

The cold build verifies the rejection inventory in one pass. Warm
inspection authenticates its generations and seeks directly to a page
of the sparse sidecar. It requires neither the source bodies nor the
normalized documents. Coverage is limited to recorded exclusions.

Three single-worker NVMe trials with cached input pages processed
1 million synthetic rejection records in a median 1.71 s at about
60 MiB peak process RSS. They read 105.14 MB for a 104.84 MB inventory
and wrote 400,000 findings in a 6.8 MB sidecar. A warm 32-row page took
a median 2.41 ms.

#### Privacy candidates in surviving documents

```sh
klab --work-dir WORK corpus annotate-normalized SOURCE/KEY --kind privacy-candidates --limit 20
```

This optional scan records two contact-detail indicators in surviving
normalized text. `email_like` recognizes bounded ASCII address patterns
with a dotted domain. `phone_like` recognizes formatted North
American-style numbers with a hyphenated suffix. Each category is a
presence flag. The summary reports documents with each flag and
documents with at least one flag. Examples, public contact information
and real private contact details can produce the same flags. The scan
covers these two formats and supplies no admission or exclusion decision.

Rows follow normalized partition order. Each 33-byte row stores the
32-byte document ID and one flag byte. Bit 0 marks email and bit 1 marks
phone. Pages contain the document ID and candidate categories without
matched strings or surrounding text. The cold scan verifies normalized
documents in one pass. Warm views can reuse the receipted artifact and
seek directly to a bounded page.

Three single-worker NVMe trials with cached input pages took a median
3.72 s to scan 1 million synthetic documents with frequent at-signs and
hyphens. The build read 642.30 MB for 642.00 MB of normalized input and
wrote a 33 MB sidecar at about 60 MiB peak process RSS. A warm 32-row
page took 2.41 ms. Searching for plausible endings before checking
bounded prefixes reduced the initial 17.82 s scan on the same fixture.
The output digest matched.

#### Select TRAIN text by source quality and privacy candidates

Use `train_source_quality` and `train_privacy_candidates` in the parameters
of the existing `lm_text` transform. Use either option or both.

```yaml
parameters:
  train_source_quality:
    web_fineweb:
      field: score
      minimum: 0.5
      missing: keep
  train_privacy_candidates: [email_like, phone_like]
```

Declare one field and an inclusive minimum per named source. The available
fields are `score`, `int_score` and `token_count`. Use an integer minimum for
the last two. Choose `keep` or `drop` for missing and invalid values.
Sources with no rule pass the quality filter. Set thresholds in each source's
own units using the source's score scale.
The privacy filter excludes TRAIN records with any declared candidate
category. These matches are heuristic. Review the sidecar to choose an
appropriate policy for the corpus.

The transform applies the filters after duplicate resolution. The first
failed filter determines the reported reason in this order: byte floor,
row language, source quality, privacy candidate. The report distinguishes
`below_source_quality_minimum`, `source_quality_unavailable`, and
`privacy_candidate`. Inspect the resolved options, evidence references, and
reason counts in `klab corpus describe RELEASE`. The original documents,
duplicate groups, validation, and test remain available. Mixture supply and
loading use the selected TRAIN lineage.

Native disk LM builds, including reviewed admission, verify or produce the
typed sidecars and join them by ordered document ID. Quality rules request
annotations only for their named sources. If multiple selection options
are enabled, the join uses one decision byte per document in addition to the
optional four-byte size map. Policy-only edits reuse normalization, the
native index, duplicate decisions and available annotations. The ordinary
native planner shows the view dependencies. Cold audit recomputes candidate
flags from normalized text and checks applicable metadata decisions against
pinned source rows. Completed preparation evaluates the same predicates
while emitting views from authenticated renders. It records render identities
and supplies signed selected lineage to retained mixtures. Canaries and
in-memory builds are outside this selection path.

The quality and privacy annotator producer digests change with this release,
so their previous sidecars are regenerated on first use.

In three single-worker NVMe trials on 1 million documents with warm sidecar
payloads, the quality-and-privacy join took a median 0.65 s and read 164.66 MB
including the document index. All four signals together took 0.87 s and read
253.66 MB at about 63 MiB peak process RSS. The byte-and-language join took
0.58 s before and 0.57 s after the change with identical output. The timed
interval starts at index access and ends when the scratch maps are ready.

#### Select TRAIN text by upstream row language

Set `train_row_language` in the parameters of an `lm_text` transform
for a native disk LM build. This includes reviewed admission and builds
using `--reuse-completed-preparation`.

```yaml
parameters:
  train_row_language:
    allowed: [en, fr]
    missing: keep
```

Use exact upstream label strings and explicitly choose `keep` or `drop`
for missing or invalid labels. The policy only uses upstream row labels
that normalization retained. Source declarations, the normalizer's
language default and upstream scores do not determine selection. Code rows
bypass the language filter. Validation and test retain their existing
views. A row excluded by the optional byte floor counts under that reason
first. For rows that pass it, the report counts `row_language_not_allowed`
and `row_language_missing` separately and estimates mixture supply from
selected TRAIN text.

The ordinary builder verifies or creates the source-language sidecars and joins
them to the existing index by document ID and partition ordinal. A
language-only edit reuses normalization, native indexes, duplicate
decisions and annotation. The ordinary native planner shows the
dependency for builds without reviewed admission. The join
uses one byte per document for language decisions, plus the existing
four-byte sizes when the byte floor is enabled. Dictionary overflow is
resolved from the same normalized row already decoded for view emission.
Cold verification checks the recorded language decisions against the
pinned source during raw replay and verifies coverage and quota supply.

Reviewed verification ties each checked HF language decision to the
source row identified by the reviewed admission. File-admitted documents
use the missing-label policy when they carry no upstream row label.
Verification then checks ordered views using narrow document metadata.

Completed preparation evaluates row labels during the same pass that
emits views from authenticated source renders and records those render
identities in the signed report. Policy edits can reuse source renders
and completed row phases. In-place freeze checks selected quota supply.
Retained additive mixtures join the signed selected TRAIN lineage to
existing offsets and keep their full duplicate-key isolation checks.

In three synthetic NVMe trials with 1 million projected documents and
550,000 selected rows across splits, the reviewed language comparison
took a median 4.43 s at about 59 MiB peak process RSS. It read 929.50 MB
for 929.50 MB of metadata, stage, and view inputs. The byte-floor
comparison took 4.35 s before and after this change with the same
selection and without language metadata. This measures the comparison
after source replay and metadata extraction.

In three single-worker synthetic trials over 1 million native index rows,
the warm language join took a median 0.45 s and read 119.66 MB. The combined
join took 0.58 s and read 163.66 MB, exactly one additional 44 MB
text-statistics payload. The byte-floor join on the same fixture took
0.44 s with the shared implementation and 0.42 s before it. These timings
cover reading the existing index and sidecars and writing the scratch
maps. Cold sidecar creation and full release verification have separate
costs.

Canaries and in-memory builds require separate integration for this option.

#### Text-statistics measurements

Three synthetic NVMe trials per size used 2,048 UTF-8 bytes of text per
document, with non-ASCII characters and a line break. The source partition
was already prepared and its pages were available in the OS cache. Warm
timings include authentication and a 32-row page.

| Documents | Normalized document file | Sidecar | Build median | Warm median |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 4.39 MB | 0.09 MB | 0.026 s | 2.30 ms |
| 32,768 | 70.19 MB | 1.44 MB | 0.173 s | 2.27 ms |
| 65,536 | 140.38 MB | 2.88 MB | 0.338 s | 2.24 ms |

A separate million-document fixture with 512 text bytes per document read
606.37 MB of logical process bytes from a 606.00 MB document file and
produced a 44.00 MB sidecar in 2.94 s. Peak process RSS was 63 MB. A warm
32-row page took 2.30 ms and read 0.26 MB of process metadata and sidecar
bytes.

#### Select TRAIN text by byte count

Set `minimum_train_utf8_bytes` in the parameters of the existing `lm_text`
transform. Use a positive integer. For example:

```yaml
id: lm
version: "1"
kind: lm_text
inputs: []
parameters:
  minimum_train_utf8_bytes: 256
```

The option filters TRAIN records after duplicate decisions and source
selection. It applies to the transform output and its LM view. Keep the
document inventory for lineage and split checks. Validation and test
records follow the existing view rules. The release report records the
threshold, selection inputs, total excluded under `below_minimum_utf8_bytes`,
and mixture supply from the selected TRAIN text.

Use a native disk-backed LM-only build, including reviewed file or row
admission and the completed-preparation build. A threshold-only edit reuses
the same normalized partitions, native index, duplicate decisions and
available sidecars. The native planner shows the sidecar dependency before view
emission for builds without reviewed admission. The build automatically
produces missing sidecars, checks their ordered document IDs against the
native index, and joins their sizes in a four-byte-per-document scratch map.
Ordinary reviewed builds use sidecars for their admitted normalized shards.
Canaries and in-memory builds require separate integration.

Cold release verification independently checks the byte counts, stage and
view coverage, and the resulting quota estimate. After the reviewed source
and admission audit, the verifier matches the stage and views in order
against narrow document metadata. The verified TRAIN lineage feeds ordinary
mixture materialization.

With `--reuse-completed-preparation`, the writer measures the normalized
text it already reads for view emission and records the authenticated source
render IDs in the report. The same source renders and ordered row phases
remain reusable across threshold edits. In-place freeze checks that the
selected TRAIN view can supply the declared mixture and authenticates the
signed build outputs. Additive mixtures join the manifest-bound TRAIN
lineage to kept source offsets in document ID order. They read text for
selected candidates and continue to check cross-release conflicts using
the full duplicate-key indexes.

Changing the floor requires a new build and release. On upgrade, an
existing mixture whose completion proof no longer matches the installed
producer can use the existing reseal path to refresh byte verification.

In a single-worker synthetic NVMe benchmark with 1 million eligible
references, ranking took 10.24 s with the floor unset. A floor that retained
every row took 11.67 s and read 97.00 MB of additional lineage. Retaining
half the rows took 6.52 s, read 462.71 MB in total and wrote 128.40 MB of
ranked offsets, down from 542.61 MB read and 256.80 MB written with the
floor unset. Peak process RSS was about 197 MiB in all three cases. Ranking
read the reference, deduplication and lineage inputs. It opens no source
document bodies until token scheduling requests a ranked candidate.

On a warm NVMe fixture, the ordered comparison processed 10,000, 100,000,
and 1,000,000 synthetic document metadata rows in 0.043, 0.429, and 4.21
seconds. The largest run read 914.22 MB for 914.20 MB of metadata, stage,
and view inputs, with about 58 MiB peak process RSS. The measurement covers
the comparison and report checks after metadata extraction. Full reviewed
source replay and end-to-end release verification have separate costs.

Three synthetic NVMe trials per size joined the sidecars to an existing
native-style document index. These medians cover sidecar authentication,
alignment and scratch-map writing. The fresh case also builds the sidecars.
The reuse case applies a different threshold. Source and index pages were
in the OS cache. The join timing starts after normalization and ends before
release emission and cold release verification.

| Documents | Fresh annotation and join | Join with verified sidecars |
| ---: | ---: | ---: |
| 2,048 | 0.030 s | 0.003 s |
| 32,768 | 0.201 s | 0.021 s |
| 65,536 | 0.373 s | 0.036 s |

On a separate one-million-document fixture, fresh annotation and alignment
took 3.42 s. The verified join took 0.52 s, read 118.77 MB from sidecars and
index work, and wrote a 4.00 MB scratch map. It reused the sidecar digest
across both thresholds. The size predicate took 0.08 s over the map, and
peak process RSS was 75 MB. The normalized document file was 613.50 MB.

### Prune shared artifacts

Preview pruning an exact digest and apply the same selection with:

```sh
klab --work-dir WORK corpus release-prune --kind release-documents --digest SHA256 --json
klab --work-dir WORK corpus release-prune --kind release-documents --digest SHA256 --apply --json
```

The command also accepts `--kind release-stages` and `--kind release-lm-views`.
Repeat `--digest` to select multiple files. The preview reports protected,
missing and eligible files.
Apply checks the published and staged release manifests in the work area
again while holding the publication lease and the selected digest locks.
Prune refuses the batch when a selected digest is referenced, a required lock
is held, or the release-root scan is incomplete. An already absent digest
can be retried safely. JSON reports each removed digest and logical bytes
removed. A refusal or partial apply exits nonzero.

Exports, prepared bundles and runs that use the digest stores reach the
files through their release manifests. Retain those manifests in the work
area for the lifetime of their consumers. Archives of a release need the
seal, shared payloads and source snapshots together.

Three Linux tmpfs trials per size measured explicit prune batches against
synthetic manifests with ten shared stage references each. The largest
applied selection removed 4 MiB of logical payloads. These timings include
the root scan and publisher locks. Reads cover manifests and metadata.

| Release manifests | Selected digests | Median preview | Median apply | Process reads |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 8 | 14.96 ms | 15.30 ms | 0.10 MB |
| 400 | 32 | 111.43 ms | 111.38 ms | 1.04 MB |
| 2,000 | 64 | 483.26 ms | 482.36 ms | 5.18 MB |

Select a normalized partition using its `artifact_id` from `klab corpus artifacts`:

```sh
klab --work-dir WORK corpus release-prune --kind normalized --partition SOURCE/KEY --json
klab --work-dir WORK corpus release-prune --kind normalized --partition SOURCE/KEY --apply --json
```

Repeat `--partition` to select multiple partitions. Preview reports build,
release and resumable-build references for each selection. A native build
pins its declared source namespaces before normalization, narrows the pin
to exact partition keys once resolved, and clears it after publication.
Published builds and releases protect normalized dependencies recorded in
their manifests. An inline build's optional span catalog is a reuse
candidate. If its partitions have been pruned, start a fresh build with
`--reference-normalized-spans` to create a referenced release.

Apply takes the normalized build lease, the release publication lease and
the selected partition writer locks before checking the roots again. Run
Corpus build and freeze commands from this revision or later while using
normalized prune on the same work area. Finish interrupted older native
checkpoints on their original revision when the scan reports them as
unregistered. Apply requires an owned store and refuses a batch with a
protected selection, an incomplete scan or a held lease. The payload bytes
stay unread. Apply removes the exact published partition directory and its
receipt. If removal is interrupted after the atomic rename, preview shows
`interrupted_prune` and the same selection can finish the removal.

Three synthetic Linux tmpfs trials per size measured normalized prune
with matching counts of release manifests and build roots, plus up to ten
resumable declarations. The 64-partition batch removed 71.34 MB of logical
files. The measurements include root and receipt checks, locking and
retirement. An exact 25,000-partition declaration took a median 21.6 ms to
write and occupied 1.88 MB. These figures cover the metadata operations.

| Release manifests and build roots, each | Selected partitions | Median preview | Median apply | Apply process reads |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 4 | 4.7 ms | 5.4 ms | 0.11 MB |
| 200 | 16 | 74.5 ms | 77.0 ms | 2.98 MB |
| 1,000 | 64 | 608 ms | 620 ms | 28.85 MB |

### Build publication and recovery

`build` normalizes admitted documents, applies the frozen splits, removes exact
duplicates (refusing cross-split or incompatible-rights duplicates) and writes
documents, spans, lineage and language-model and chat views. `freeze` publishes
an immutable release with a content-derived ID.

`freeze` verifies the build (by its receipt if it has one), then publishes it in
place: the build directory is renamed to the release ID, `manifest.json` takes
the place of `build.json`, and no file is copied, so a release costs no extra
disk and no time proportional to its size. The build is consumed: its path keeps
only `build.json` and `consumed.json` naming the release, `freeze BUILD` again
returns that release, and `build` of the same project returns the consumed
build. A build file written while `freeze` was verifying is refused, so a
change after verification is never published. A `freeze` that was stopped part
way leaves `releases/.freezing-BUILD_ID`. Run `freeze BUILD` again to verify
the staging directory and publish it. Once that check completes, a signed
receipt covers the staged files and pinned snapshots. A further retry can
reuse it at the same staging path, and `--cold` verifies the bytes again.
Before the publishing rename, `freeze` refuses changes since the staged
check. It writes the release receipt at the final path for later commands.
See [verification cost, scratch and receipts](#verification-cost-scratch-and-receipts).
Progress goes to `--scratch-dir`.

`release.build.strategy` chooses the builder: `auto` (the default) uses the
disk-backed builder for a language-model-only release without a `fraction`, so
peak memory is bounded by individual records and no reviewed admission is
needed; `memory` holds the corpus in RAM and `disk` fails if the release needs
the in-memory builder. Both builders decide every duplicate group with the same code
(`dedup_policy.py`).

### Resume a failed build

The disk builder reuses verified outputs after a failure or a kill:

| Stage | Output | Reused when |
| --- | --- | --- |
| normalize | `WORK/cache/corpus/normalized/<source>/<key>`, one shard per source file | the typed shard receipt and three output hashes verify |
| index | `WORK/corpora/<id>/builds/stages/.index-<key>.groups` for parts and assembly, then `stages/index/<key>/index.sqlite` under the build root | a part receipt, exact retained-row comparison or completed index receipt verifies |
| dedup | `WORK/corpora/<id>/builds/stages/.dedup-<key>.groups` for incomplete work, then `stages/dedup/<key>/dedup.sqlite` and `groups.jsonl` under the build root | the ordered group prefix verifies or the completed stage receipt verifies |
| views | `../.views-<key>/build` with receipts beside the staged output | matching build and stage inputs, with a verified append boundary |
| publish | the build directory itself, renamed into place atomically | the build exists and verifies |

The key of a stage is the SHA-256 of exactly the inputs it depends on, recorded
in its `receipt.json` next to the SHA-256 and size of every output file:

- **normalize**: the pinned source and file, resolved rights, applicable
  admission decisions, normalizer and document options, row limit and source
  digests for the parser, shard writer and their normalization dependencies.
  The completed-preparation build passes the same document policy into its
  renderer and also binds the execution and admission adapter.

- **index**: the receipt digest of every prepared shard in order (which bind the
  source bytes, rights decision, normalizer options and document policy), the
  split declaration (with the digest of its assignment file), the declared
  evidence methods, source ranks, reviewed row-level files and the digests of
  `native_index.py`, `duplicate_evidence.py` and `split_assignments.py`.
- **dedup**: the verified index receipt digest, the whole
  `release.policy.duplicates` section and the digests of `native_dedup.py`,
  `dedup_policy.py` and `view_checkpoints.py`. The shared checkpoint
  implementation is part of the dependency because dedup uses it for its
  group and decision journals.

Native LM builds in the same work root share normalized source partitions.
Each project resolves rights and admission from its own declarations before
the lookup. Matching pins and resolved options reuse the same computation
key. The `normalized_source_partition` receipt records that key and the
digests of the document, span and rejection payloads. Document IDs keep their
pinned snapshot and source locations. Appending a source reuses the
unaffected partitions. Replacing a source snapshot can change document IDs
and rebuilds partitions bound to that snapshot.

Each key has one writer and one private staging directory. An interrupted
writer can promote a complete verified partition on retry. The native cache
is outside project-specific `--keep-stages` retention. Canary builds keep
their own scratch. After upgrading, the first native build materializes the
new shared generation from verified snapshots. Completed-preparation
renders retain their authenticated project stage placement.

A stage output is trusted only after its receipt verifies: the recorded key is
the digest of the recorded inputs, the directory holds exactly the receipted
files, and every size and hash matches. File names and modification times prove
nothing. An index or dedup stage with a bad receipt is rebuilt. A damaged
shared normalized partition stops the build. Shards become visible only
after a complete receipt and an atomic rename. In the ordinary disk build, changes confined to view emission
reuse both retained stages. A resolver change or an option such as
`duplicates.rights_conflict` reuses the retained index and reruns deduplication.
A split or index change reuses the normalized shards and reruns both stages.
Changing the normalizer, its implementation or the document policy produces
new shard receipts. A successful build removes these stage outputs by default.
Use `--keep-stages` to retain them for another iteration.

The indexed group summaries change existing index and dedup keys once.
Verified normalized shards can supply that rebuild.

In one NVMe pair, the normalization phase used 200,000 synthetic rows,
425 MB of pinned input and 767 MB of prepared payloads. Fresh runs
took 19.65 s with project-local storage and 19.77 s with the shared
cache. The second project took 19.59 s to produce its own partition
and 1.73 s to verify the shared partition. Both produced identical
document and span digests. The shared hit wrote zero payload bytes
and read 767 MB from storage to verify the prepared files. The
project-local miss read 425 MB of input and wrote 767 MB. Acquisition
and downstream build stages were outside the timed interval.
Ordinary published releases remain readable. The completed-preparation
route still checks its own execution producer scope.

The checks that fail fast, such as the empty-source check and the admitted
inventory check, run on every start against the verified index, so a fix to the
recipe is judged in seconds, not after the stage that produced the data.

The index stores file and byte offsets into the verified prepared shards,
alongside split, duplicate and admission metadata. The builder indexes groups
of prepared files up to about 64 MiB. A larger prepared file is indexed in
paired document and span ranges of about 64 MiB. A document and its span stay
together and can cross the byte threshold. Retry verifies each completed
part and derives the next two byte offsets from its last indexed row.
Parts hold compact row metadata. The assembler builds the document-ID
uniqueness indexes once across the merged tables. A single small group uses
the direct index writer.

The compact merge commits each part and its cursor in a single SQLite
transaction. The merged rows, each SQL index, and the duplicate-group
summary then have separate commits. In receipt-backed mode an authenticated
local receipt covers the committed database generation. A retry with a
matching receipt for the complete row merge opens the merged database
directly and resumes at the unfinished SQL phase.

If SQLite rolls back an unfinished transaction and the receipt no longer
matches, Lab compares the retained rows with the verified parts and runs
SQLite integrity checks on the committed indexes. A cold retry also takes
that path. The duplicate-group summary is derived again when its generation
needs verification. A damaged assembly is rebuilt from the parts. A stop
inside an individual SQLite sort or the summary aggregation can repeat
that operation. A sealed index can be published by rename on retry, and
successful publication removes the part files.

The producer fingerprint changes the index and dependent dedup keys.
Verified normalized partitions remain reusable. A changed input starts
a new index generation.

Spans retain acquisition order and documents and views retain document-ID
order. The emitter reads the original normalized payloads by reference. When
the operating system supports cache probes, a complete view with a working
set below 1 GiB and one eighth of available memory can read cold source files
sequentially before its indexed access. Other reads use batches of up to
8 MiB or 2,048 requested rows with at most 64 open payload files. An individual
row may exceed the batch byte limit.

The native disk builder commits ordered span and view boundaries on reaching
25,000 rows or 64 MiB of input. A row can cross the byte threshold.
Each receipt binds the committed output offsets, prefix SHA-256 digests,
cursor and report counts. On retry the writer verifies the committed
prefix, truncates uncommitted or damaged suffixes and seeks to the last
verified row. The writer extends each prefix checksum during writes and
validates each checkpoint by reading only its new range. The final prefix
checksum is the whole-file SHA-256. The manifest reuses those checksums
after confirming that the file generations still match. Resume reads each
committed prefix range once and reconstructs the framed stage output
identity from those same bytes. The stage and file inventory use the same
checksum for a stage's JSONL file.
Report measurement uses the existing lineage and view range
checkpoints. The finished census has its own receipt bound to the verified
view frontier and release options. A retry with the same frontier reuses the
finished census. The audit writer streams duplicate groups in bounded blocks.
It uses one pass over rejection events for the audit, rejected rows and
source ledger. Both output hashes carry through to the manifest. The
`writing_manifest` phase still hashes other ancillary outputs such as
assignment files.

With trusted local verification enabled, native publication signs a ready
receipt after syncing the staged build and before renaming it. Retry with
matching output and dependency generations can publish that directory
without opening its payloads again. A changed or missing output invalidates
the receipt and takes the normal view recovery path. Explicit cold
verification also takes that path. The receipt does not skip earlier source
and stage checks. Successful publication removes the staging journal,
census scratch and ready receipt. Abandoned checkpoints from other build
identities can be removed between builds once they are no longer needed.
The renderer change starts a new view generation. Matching normalized
partitions and native index and deduplication stages retain their keys.
Import-based verification authorities for source snapshots, builds,
releases, exports, tokenizers, native mixtures and stage bundles advance
with the renderer. Their receipts require a first-use refresh. File,
inventory hash and prepared-data verification authorities retain their keys.

**Disk cost.** The index holds compact references and metadata per
record. Completed index groups and the assembled index overlap
briefly. Deduplication reads the index metadata and writes its
decisions into `dedup.sqlite` beside `groups.jsonl`. Its passes
report progress as `dedup_groups`, `dedup_compress` and `dedup_reasons`.
Use fast storage for `WORK/corpora/<id>/builds/stages`. A symlink works.

Native dedup checkpoints the ordered group report and a binary file of
document links. A window covers up to 100,000 duplicate keys and can close
after 64 MiB of group and link output. Groups through
4,096 members are resolved in memory. Larger groups stream member IDs to the
audit in document-ID order and record five bytes per member in the link
journal. Every 100,000 members or 64 MiB, at the next 4,096-member batch
boundary, the journal saves the last document ID, report and link prefixes,
and bounded duplicate-policy state. The final group result follows its
links so earlier bytes stay append-only. An unfinished report row remains
private. Its completed receipt can precede replay into the disposable
decisions database.

Retry verifies the append prefixes and restores completed links in bounded
batches. It resumes an active group after the last saved ID. SQLite can
still visit earlier group members to filter the suffix, and an interrupted
sort may repeat. Previously accepted members skip policy and report
generation. The final report is linked into the published stage on the same
filesystem, and the link file and journal are reclaimed after publication.
The binary link layout is part of the dedup producer identity. After upgrading,
an unfinished build starts a new dedup checkpoint generation from its verified
normalization and index stages.
The chain resolver checkpoints compression and final drop decisions in
windows of 100,000 document numbers. For transitive links it resolves roots
through two file-backed ordinal arrays and records only changed final
representatives. The arrays use eight bytes of scratch per document. Groups
with only direct links need a single detection scan and no ordinal arrays.
The receipts bind each window to the complete group report. A partial
compression retry replays group links and committed representatives,
reconstructs the ordinal arrays when more work remains, and continues from
the saved document number. A completed compression receipt skips that
reconstruction. After the last decision window commits, retry verifies the
report hash and applies the final decisions directly to a fresh database.
The ranked resolver keeps union parents, component winners and flags in
file-backed ordinal arrays. Singletons select themselves. It checkpoints
component reduction and final decisions in 100,000-document windows and
retains only component state changes and nontrivial decisions. A partial
retry still replays group links to reconstruct components. A complete
decision journal skips group replay and reduction. Conflict checks still
run before final decisions, and conflict diagnostics report the total
membership with up to five example IDs. The disposable decisions database
rebuilds after a stop.

- Publishing a stage output removes incomplete directories and every older
  output of that stage except the newest one, so at most two of each remain
  while a build is failing and being retried.
- A same-generation index retry clears abandoned staging directories and
  retains its verified groups until the final index is durable. Abandoned
  group directories from other generations can be removed between builds.
- A successful build removes all index and dedup outputs. `--keep-stages N`
  keeps the newest N of each, for example to try several duplicate policies
  against one index.
- Prepared shards are kept; they are the normalize checkpoint.

Run one build of a project at a time.

### Inspect exact duplicate groups

The native index records raw and normalized duplicate keys and split counts
once. Each group refers to the ordered document references in the index.
The separate dedup stage applies the enabled keys, overlap and rights rules,
and writes final representative IDs and drop reasons. An accepted release
records its active group decisions in `audit.json` and document decisions in
`documents.jsonl`.

Retain the index and decision stages with `--keep-stages`. Get `INDEX_KEY`
from the planner's index computation key, the build's `report.json`, or
`report.duplicate_evidence.index_key` in `corpus describe RELEASE`.

```sh
klab corpus build PROJECT --keep-stages 2
klab corpus duplicate-groups PROJECT INDEX_KEY --method normalized --limit 25
klab corpus duplicate-groups PROJECT INDEX_KEY --method normalized --group SHA256 --limit 25
```

Use the previous page's `next_after` as `--after`. Group pages use SHA-256
order and member pages use index ordinal order. Each page returns up to
1,000 rows. The command verifies the retained index receipt and opens no
document bodies. It can reuse a host-local verification receipt, and
`--cold` checks the stage bytes again. A member page includes final
representatives and drop reasons when the index has a verified decision
stage matching the project's current policy. Policy violations such as
exact train/held-out overlap can be reviewed from the retained index even
after a rejected build. The `policy_error` value describes the selected
group's own keys. Use the build's diagnostics for component-level conflicts
across multiple keys.

### When a build fails

A failure that stops a build is one of three kinds, and its message says which
by naming where it happened and what would change it:

1. **Fatal recipe error.** The declaration cannot be built whatever the data
   is: an unregistered transform, `release.policy.build.strategy: disk` with a
   source kind the disk builder cannot read, an admission file that no longer
   matches `release.record_admission.sha256`. The message names the field.
   Fix the recipe.
2. **Data-dependent condition, decided by a policy option.** The data meets a
   rule the recipe chose. The message names the source, file, row or
   duplicate group and the option:

   | Condition | Where it is named | Option |
   | --- | --- | --- |
   | an empty or non-text passage | source, file, row or line | `release.policy.documents.empty_text` (`error` or `skip`) |
   | a file without training eligibility | source and file, in `rejected.jsonl` and `license-report.json` | `release.policy.rights.training_use` and the source's `rights` |
   | a source with no document left | the source, an example file and its top reasons | the two options above |
   | text shared across splits | duplicate group (method, key, document IDs, splits) | `release.policy.duplicates.heldout_overlap` |
   | duplicate text with different rights evidence | duplicate group | `release.policy.duplicates.rights_conflict` |
   | validation and test sharing a page or paper, or discordant metadata-only cleaning, in one component | component (a document ID and its members) | no option allows it; `duplicates.keys` and the split assignments decide whether it arises |
   | a split unit in several splits | the unit and its splits | `splits.unit`, `splits.assignments` |

   `klab corpus build --canary` finds these on a sample first.
3. **Internal error.** A prepared shard, stage output or receipt that does not
   verify, or an invariant of the builder. These are never caused by a policy
   option; a stage output that fails its receipt is rebuilt, and an error that
   remains is a bug to report with the build ID.

### Try the build first: the canary

```sh
klab --work-dir WORK corpus build PROJECT --canary
```

runs the whole disk pipeline (rights decisions, normalize, index, deduplication,
views, the per-source ledger, the empty-source check and publishing) with the
full release policy on a deterministic sample of the acquired snapshots, in
minutes. It publishes into `WORK/scratch/canary/<id>/builds`, which each canary
run replaces, and never writes to `WORK/corpora/<id>/builds`. It prints the
sample and the source ledger; a failure stops with the same message the full
build would give.

The sample is, per source, the first 3 rights-eligible files in path order
(until 64 MiB of files are covered; the first file is always taken) and the
first 1000 rows of each JSONL file. Change it with `--canary-files`,
`--canary-rows` and `--canary-bytes`. Every file's rights decision is still
made, so a source whose files are all set aside fails the canary exactly as it
would fail the build.

What a canary can show: recipe and policy failures (a strict rights policy that
sets aside whole sources, an unknown domain or stratum, a source that yields no
documents), data-shape failures in the sampled files and rows
(`documents.empty_text: error` on an empty passage, unreadable rows), and
rights conflicts or held-out overlaps among duplicates that are both in the
sample. What it cannot show: a rare bad row or file past the sample, a
duplicate group whose members are in different, unsampled files, a rights
conflict between files outside the sample, the actual size of the full build,
and anything that depends on the whole corpus (token counts,
mixture proportions, sources that are only empty after deduplication). Its
counts describe the sample. [Storage planning](#first-build-storage-from-a-canary)
can extrapolate them as an advisory scenario. A canary refuses a
release with `release.record_admission` (every reviewed row must be present) and
a release the memory builder would build.

### Release policy

Behaviour is chosen by named options in `release.policy` and `release.normalizer`, never by a version
number. Every option is required, and the resolved policy is recorded in
`build.json`, the release manifest, `report.json` and `license-report.json`.

```yaml
policy:
  duplicates:
    heldout_overlap: error          # or drop_train_copy
    keys: [raw, normalized]         # also canonical_origin
    resolution: chain_smallest_id   # or component_ranked
    rights_conflict: error          # or allow
  documents:
    empty_text: error               # or skip
    exclusions: none                # or research_privacy
    markdown_kind: first_declared   # or prose_when_declared
    row_files: buffered             # or streaming
  rights:
    training_use: explicit_eligibility_required
    # or allowed_unless_explicitly_prohibited
  build:
    strategy: auto                  # or disk, memory
  mixture:
    total_tokens: 12000000000       # the budget the release's mixture weights divide
    max_exposures: 2                # uses of each unique token
    bytes_per_token: 3.0            # optional; the default is shown
```

- **`heldout_overlap`.** `error` fails the build on any text shared across
  splits. `drop_train_copy` keeps the held-out document and drops the train
  copies as `contaminated_heldout` when exactly one held-out split shares the
  text; text shared by two held-out splits still fails.
- **`resolution`.** `chain_smallest_id` links each duplicate group to its
  smallest document id. `component_ranked` resolves connected components of
  shared keys (including `canonical_origin` page and paper identities), keeping
  one document ranked by held-out split, source rank, non-paper kind and id; it
  requires `heldout_overlap: drop_train_copy` and `rights_conflict: allow`, and
  fails on validation/test overlap within a component.
- **`rights_conflict`.** `error` fails the build when identical normalized text
  carries differing rights evidence.
- **`documents`.** `empty_text: skip` records empty or non-text passages in
  `rejected.jsonl`. `exclusions: research_privacy` drops passages with secrets
  or private identifiers, disallowed platform mirrors and unknown page
  provenance. `row_files: streaming` reads JSONL row files row by row.
- **`rights.training_use`.** `explicit_eligibility_required` admits only
  sources with explicit eligibility evidence and allows a reviewed
  `record_admission`. `allowed_unless_explicitly_prohibited` allows
  private-research training unless a prohibition is recorded; every source then
  declares `explicit_training_restriction`.

- **`mixture`.** The release's `mixture` weights are shares of
  `total_tokens`, so a stratum is asked for `weight * total_tokens` tokens and
  can supply at most its unique tokens times `max_exposures`. Freeze refuses a
  build where a stratum's kept TRAIN bytes, divided by `bytes_per_token`, times
  `max_exposures`, is below its request. It names the stratum, the supply and
  the request; fix it by lowering the quota and weight together, giving the
  difference to a larger stratum, raising `max_exposures` or adding sources.
  Quotas are part of the release identity, so this is the cheapest point to
  learn it. `bytes_per_token` should be a lower bound so the check errs toward
  refusing: 3.0 is below English prose and code; a tokenizer audit of a 12B-token run
  measured 2.47 (Python) to 4.41 (web), and a recipe whose strata sit near the
  bound should set it from its own audit. The estimate and verdict are recorded
  in `report.json` as `mixture_supply`. Keep the mixture template's
  `target_quotas` and `max_exposures` equal to the same budget; the exact
  check against real tokens is `describe --mixture`, below.

### Normalizer options

`release.normalizer` declares how documents are cleaned. It is required, never a
version, and Lab recognises no source by name: the recipe lists the sources that
get a pass.

```yaml
normalizer:
  structure_cleaning: true          # false: only NFC and LF line endings
  front_matter_extra_keys:          # source ID -> keys removed with the built-in set
    docs_with_covers: [cover, hero, hero_alt_text, pdf, style]
  gutenberg_boilerplate:            # sources whose Project Gutenberg wrapper is stripped
    - books
```

- **`structure_cleaning`.** `false` applies only NFC normalisation and LF line
  endings, and the other two options must be empty. `true` removes recognised
  YAML front matter (keys `title`, `weight`, `categories`, `category`, `tags`,
  `date`, `draft`, `slug`, `description`; anything else leaves the header in
  place and flags it), records retained and removed line spans with reasons and
  the document structure, and drops metadata-only front matter from
  language-model views while keeping it in the release.
- **`front_matter_extra_keys`.** Additional lowercase YAML keys accepted as
  front matter for the named source only.
- **`gutenberg_boilerplate`.** Removes the Project Gutenberg header through the
  start marker (or a short production credit) and the footer from the end
  marker, for the named sources only.

Every source ID must be declared in the project. The options are recorded in
`build.json`, the release manifest and `report.json`, and their digest names the
normalizer (`normalizer-<16 hex>`) in each document identity, span and lineage
row, so any change builds a different release. Replaces the earlier
`normalizer-structure-v2`/`-v3` names, which hard-coded source IDs: rebuild
releases that used them. `normalizer-structure-v3` for a corpus with a
`project_gutenberg` source and a PagerDuty docs source is `structure_cleaning:
true` with those sources listed in `gutenberg_boilerplate` and the PagerDuty
source given `front_matter_extra_keys: [cover, hero, hero_alt_text, pdf,
style]`.

A record admission manifest has one format (`schema_version: 2`): it lists
every project source, with reviewed rows for Hugging Face sources and a
per-file decision for pinned Git sources. The earlier Hugging Face-only format
is no longer read; redraft such a manifest with `klab corpus admission-draft`.

The reviewed-admission and completed-preparation builds implement only the
strict policy (`heldout_overlap: error`, `keys: [raw, normalized]`,
`resolution: chain_smallest_id`, `rights_conflict: error`) and refuse any other.

`--reuse-completed-preparation` on both commands continues from completed local
preparation: `build` renders admitted shards without replaying the acquisition
audit, and `freeze` publishes the release in place without copying the payload.
Both record what was deferred. Keep the work root and its completion records
with the release. Admission materialization binds the reviewed manifest, source
declarations and its producer. Each source render binds that source's
fingerprint, resolved normalizer and document policy, reviewed decision
digests and renderer. A downstream edit can reuse authenticated input phases
without reading their source bodies again. A changed input generation or
renderer invalidates the affected source receipt. The shared decision-table
adapter participates in both input phases.

When the signed local build proof is unavailable, retained freeze accepts
only the explicit completed executor evidence for that build. Keep the
original producer checkout at the path recorded by the executor, with the
declared Git commit available and its scoped Corpus source files unchanged.
The executor receipt must match the complete native producer module map at
that commit; a copied source directory without the pinned commit or a partial
module list is not sufficient. The checkout's current HEAD need not still
point to that commit if all scoped files still match it. Explicit executor
adoption requires a POSIX host with no-follow file access.

The completed row phases reuse authenticated sort, split join, family join,
duplicate-key, deduplication and final-family outputs by their inputs and
producer digests. With an external assignment file, the reference sort
leaves split labels open. A new assignment file then reuses that sort and
reruns the join and its dependent phases. A resolver change can reuse the
duplicate-key sort. A change confined to view emission can reuse all six
row phases. Publication keeps the complete execution producer check and
binds the shared artifacts used by retained mixtures to the signed build.

The narrower keys require a one-time run of phases recorded only under the
older build-wide keys. Completed admission and renders with the scoped input
keys can feed that run.

The completed-preparation builder uses the same view checkpoints as the
native disk builder. The checkpoint records the input shard and byte
position for spans and the ordinal and byte position in the sorted
document references. Retry validates the written prefix and seeks to those
positions. Earlier documents do not need to be read from their source shards
again. Before rendering, the builder makes private verified copies of the
reviewed admission manifest, frozen assignments when declared, and final
family inventory. Each copy has its own signed receipt bound to the view
inputs, expected digest and staged file generation. A retry reuses intact
copies and writes a new copy of each missing or changed control. The
manifest uses the authenticated copy hashes. Transfers stay outside the
build directory. Large same-filesystem controls try a private clone first.
When cloning is unavailable, the writer keeps durable 512 MiB windows and
resumes an unchanged signed prefix. Small and cross-filesystem controls use
the ordinary copier and can repeat the unfinished transfer.

A signed local receipt binds the finished staging files to their
generations before rename. Retry can publish those intact files without
reopening them for sync, or finish recording completion after a stop between
rename and the completion record. A replacement directory with the same
bytes cannot supply that receipt. Keep the work root and its verification key
available across retries. The completed build producer changes with the
control-copy implementation. A new build request can reuse independently
keyed admission, source renders and row phases. Build, release, export,
tokenizer, native mixture and stage-bundle verification authorities
refresh on first use. The compared standalone snapshot, file, inventory
hash and prepared-data verification authorities stayed stable, along with
native normalization, index and dedup producer keys.

Each transform file in the project names one `kind`:

- `lm_text`: source documents as language-model text.
- `lexical_candidates`, `semantic_candidates`: candidate terms and key/value
  facts drawn from sources.
- `source_qa`: question-answer pairs over literal key/value spans.
- `manual_semantic`: hand-written records from a snapshotted file.
- `inference_qa`: recorded model responses, replayed, never generated live.
- `deterministic_scenarios`: worlds from a registered generator and its oracle.
  The generator ID carries its version (`platform_fault_v2`); a source
  declares `acquisition.generator` only, and the transform `version` must equal
  the ID's suffix.
- `chat_sft`, `tool_episode`: chat and tool-trace views of the records above.

`release.normalizer` is required and chooses the text cleaning by named options
(see Normalizer options below).

A Markdown file becomes one document per heading section. A source declaration
with `markdown_documents: files` keeps each file whole as one document instead,
for long-context training. The choice is part of the source declaration, so it
changes the build's identity; a declaration without it builds as before.

### Rights

Each source declaration records three independent decisions: training
eligibility, redistribution and the license of trained weights. No license name
settles all three.

```yaml
id: upstream_docs
kind: git
canonical_uri: https://example.org/upstream.git
revision: 0123456789abcdef0123456789abcdef01234567
license: Apache-2.0
rights:
  training_eligibility: eligible
  redistribution_mode: metadata_reconstruction_only
  weight_license_status: separate_analysis_required
  spdx_expression: Apache-2.0
  license_references: [https://example.org/upstream/blob/0123456789abcdef0123456789abcdef01234567/LICENSE]
  notices: [Retain upstream copyright, Apache license and NOTICE when applicable]
```

- **Training states:** `eligible`, `eligible_with_obligations`,
  `review_required` and `ineligible`. Only the first two produce training
  documents.
- **Redistribution modes:** `redistributable_under_source_terms`,
  `metadata_reconstruction_only`, `derived_only`, `not_redistributable`.
- **File-level evidence.** Git sources may pin a REUSE-style
  `nested_metadata_path`; SPDX headers in the first 30 lines of each file are
  recorded.
- **Release policy.** The release declares a `publication_mode` and
  `policy.rights.training_use` (see Release policy above). With
  `allowed_unless_explicitly_prohibited`, sources record
  `explicit_training_restriction` (a build input: editing it rebuilds but does
  not re-acquire); identical text from several sources keeps one
  copy and every origin's attribution.
- **Conflicts.** With `duplicates.rights_conflict: error`, identical text with
  incompatible rights fails the build.
- **Reports.** `license-report.json` counts eligibility, redistribution modes
  and SPDX expressions. `klab corpus publication RELEASE` emits a metadata
  manifest (source URIs, revisions, file paths and hashes) for sharing what was
  used without the text. It takes the acquisition declarations and rights
  report digest from the verified release. A warm publication need not read
  the snapshots' selected-row manifests. `corpus export` is never a publication.
- **Per-source ledger.** `report.json` (`source_ledger`) and `report.md` list
  every declared source with the files seen, the files and records set aside
  with their most common reasons (rights decisions, path boundaries,
  unreadable or empty input), the documents the duplicate policy dropped by
  reason, and the documents retained. A source that retained nothing is named
  at the top of `report.md`.

### Lineage

Every record carries three independent labels:

- **Origin:** `primary_source`, `human_authored`, `deterministic_synthetic`,
  `source_transformed_synthetic`, `multi_source_synthetic`,
  `free_generated_synthetic` or `model_self_generated`.
- **Verification:** `unverified`, `schema_validated`, `source_entailed`,
  `oracle_verified`, `cross_source_verified`, `human_reviewed` or `rejected`,
  with the evidence behind it.
- **Training shape:** `raw_document`, `direct_qa`, `troubleshooting_scenario`,
  `decision_record`, `tool_trace` and other registered shapes.

None of them is a quality score.

### Inspect a release

| Command | Shows |
| --- | --- |
| `klab corpus releases [RELEASE]` | Published release locations or a bounded page of the named release's control metadata |
| `klab corpus describe RELEASE [--tokenizer PATH [--mixture TEMPLATE]]` | Record counts by origin, verification and shape; token counts with a tokenizer. `--mixture` also checks the mixture template's `target_quotas` against the measured TRAIN tokens per stratum at its `max_exposures` (and `strata` overrides), failing with `required quota impossible for STRATUM`, as `materialize-mixture` does, for every short stratum. Runs on `--workers` processes and keeps each finished run under `WORK/cache/describe`, so a stopped or repeated describe measures only what is missing |
| `klab corpus sources RELEASE` | Sources and their rights |
| `klab corpus audit RELEASE` | The build audit |
| `klab corpus sample RELEASE --limit N` | Sample records, filterable by domain, kind and status |
| `klab corpus review RELEASE --kind chat` | Records to read before accepting a release; same filters as `sample` |
| `klab corpus lineage RELEASE RECORD_ID` | One record's lineage |
| `klab corpus near-duplicates RELEASE` | MinHash near-duplicate pairs across splits |
| `klab corpus consumers RELEASE --runs-dir RUNS` | Runs that trained on it |

Use `corpus releases` to browse without opening document payloads. With no
reference it lists published locations, including releases frozen in place.
With a `CORPUS@RELEASE` reference or an exact location in the selected work
root, it checks the manifest identity and the control files' recorded sizes
and hashes. It shows view and refinement counts, source and rights pins,
sidecars recorded by TRAIN selection, and published duplicate decisions.

```bash
klab corpus releases --corpus-id CORPUS --limit 20
klab corpus releases CORPUS@RELEASE --section annotations --limit 20
klab corpus releases CORPUS@RELEASE --section duplicate-decisions --limit 20
klab corpus duplicate-groups --release CORPUS@RELEASE --method normalized --limit 20
```

Continue the catalog with `--after` and detail pages with `--offset` from the
returned cursor. Each metadata file is capped at 16 MiB in this view, and a
published duplicate decision shows its count and up to five member IDs.
The indexed `duplicate-groups --release` form uses the exact index and
duplicate policy from the release instead of a mutable project declaration.
It needs retained native stages for indexed membership and decisions.
Use `corpus audit` for complete release verification and the full audit.

`sample`, `review`, `lineage`, `sources`, `audit` and `describe` resolve declared
members of one verified release generation. Sampling streams lineage until it
has the requested matches. For rows that need supplementary parent domains,
it builds a temporary index of document IDs and domains under `--scratch-dir`.
A lineage lookup streams only the tables needed for the requested record and
keeps its matching parents. Late lookups may still scan a whole table.

`describe` stores the completed measurement under `WORK/cache/describe` or
the designated scratch directory. The result binds the verified release,
measurement implementation and tokenizer digest when supplied. A repeat
loads the verified result directly. Mixture quota checks use that result and
read the requested template on each call. Interrupted descriptions retain
their finished shards and rebuild the final result on retry. Existing
description caches from before the reader change are repopulated on use.

On synthetic Linux tmpfs, a tokenized description of 100,000 roughly
1 KiB documents was measured after release verification. The table shows
medians of three processes per case with one worker. Fresh measurements
started with empty measurement caches. Complete report digests matched.

| Measurement cache | Wall time before → after | Logical reads before → after | Peak RSS before → after |
| --- | ---: | ---: | ---: |
| Empty | 8.870 s → 8.952 s | 371.44 MB → 373.11 MB | 136 MiB → 138 MiB |
| Warm | 199.8 ms → 16.8 ms | 26.28 MB → 1.65 MB | 116 MiB → 69 MiB |

The warm run verifies and parses the completed measurement in one read.
Cold release verification and production storage were outside this comparison.

The following local measurements isolate inspection after verification.
The synthetic 100,000-row corpus had 1 KiB of text per document. Each query
ran in a fresh Python process with warm files. Reads use Linux process
`rchar` counters.

| Query | Logical reads before / after | Wall time before / after | Peak RSS before / after |
| --- | --- | --- | --- |
| Sample one early match | 125.77 / 0.13 MB | 587 / <1 ms | 308 / 43 MiB |
| Trace first document | 128.06 / 0.39 MB | 683 / <1 ms | 341 / 43 MiB |
| Trace last document | 128.06 / 128.06 MB | 687 / 428 ms | 342 / 44 MiB |

### Verification cost, scratch and receipts

A release is verified from its bytes once. Every command that reads a release
then checks a signed receipt instead: `freeze` records one, and so does any
verification that had none. A verification checks each file's size and SHA-256
against the manifest. For stage outputs, the ordered replay computes the
inventory checksum alongside the stage identity. It checks stage outputs,
documents, spans, lineage and view rows against the pinned source snapshots.
The verifier can run on several processes. Its disposable index keeps
identities, digests and source offsets in place of document and span payloads.
The verifier for reviewed admission, fractional selection and chat indexes
keys and byte ranges into the verified release members. It holds compact
document metadata for split and selected-view checks. Source replay sorts
range references and reads the cited document and span together. Lineage,
transform and chat checks read the full record where required. The indexed
file generations must still match when verification completes.

On the streaming LM path, receipt-backed verification with an owned
`--scratch-dir` separately commits the checked span rows, their sorted
lookup, the document rows, the global duplicate decisions, and the ordered
raw-replay facts. A stop during a sort or global reduction retains the
checked input to that step. A stop during the span or document scan can
still repeat the unfinished scan.

A signed checkpoint binds the closed SQLite files to their exact
filesystem generations, source inputs and verifier. A retry checks that
receipt before opening the files read-only. It can skip a second byte
hash and reuse the raw-source group counts computed by the ordering
pass. The document lookup and the raw-replay lookup live in separate
scratch files. The independent `--cold` pass rebuilds them from bytes.

Reviewed admission, fractional selection and chat use the same scratch
workspace for separately sealed span and document range indexes. With an
owned `--scratch-dir` and the default receipt-reuse mode, each completed
index gets a host-signed receipt. Resume opens the signed index read-only
and rebuilds any incomplete or changed index. Source replay, admission
coverage, lineage, transformation and view checks still run. An independent
`--cold` audit builds disposable indexes from the release payloads.

The streaming replay uses one file-backed bitmap for lineage, each transform
and the LM views in turn. Workers validate a record before returning its
document row ID. The coordinator checks duplicates in the bitmap and matches
the number of unique rows against the eligible document count. Bitmap size
is one bit per indexed document, rounded up to a byte.

```sh
klab --work-dir WORK corpus audit RELEASE --scratch-dir /fast/disk --workers 16
```

- **`--scratch-dir`** selects the verification index and progress journal
  location. The default is the host temporary directory. Use fast storage
  for indexes and sorts. Inspect previous scratch observations with
  `corpus plan --build BUILD --inspect-verification`. Disposable indexes
  are removed after verification. A progress journal and completed row
  index checkpoints can survive a stop.
- **Scratch observations** in the progress journal report logical bytes and
  allocated bytes for named files in the row verification workspace. Samples
  occur at existing progress boundaries and once before cleanup. The final
  record keeps the observed peaks. Retained index files already in this
  workspace count toward its footprint. Separate processes, anonymous SQLite
  sort files and other verification phases can add disk demand.
- **`--workers`** sets the worker processes for every parallel pass over corpus
  files (default: half the CPU count; never more than the CPU count). Use `1` for
  a single-process run. A file smaller than a few hundred MB is read in-process.
  The same option is accepted by `klab tokenizer train`, `klab tokenizer verify`,
  `klab corpus export`, `klab corpus derive-family-inventory`, `klab corpus materialize-mixture` and `klab corpus verify-mixture`. Each parallel stage prints `STAGE: N shards, up to W workers` when it
  starts and `STAGE: S s wall, C s cpu, K cores used` when it ends. Cores used
  is CPU seconds over wall seconds. Stages whose receipts are managed by the
  shard runner also report `reused R/N`.
- **Worker capacity.** The shard runner also caps large parallel passes by
  CPU affinity and available RAM. Its default planning estimate is 512 MiB
  per worker slot with 1 GiB left for the coordinator and other work. It
  refuses a parallel pass when RAM cannot be measured or cannot fit one
  slot. This estimate governs the worker window, while each operation owns
  the memory it needs to merge results. Spawned workers set common BLAS,
  OpenMP and Rayon thread counts to one. Cached results are read inside the
  same bounded window as newly finished results.
- **Shards.** A parallel stage cuts its file into line-aligned byte ranges
  (shards), runs them on the worker pool and merges results in file order, so the
  output never depends on `--workers`. With `--scratch-dir`, the stage also keeps
  each finished shard under `SCRATCH/shards`, so a killed run reuses them. Every
  stage is either sharded or states why one process is the limit:

  | Stage | Parallelism |
  | --- | --- |
  | `wikimedia member decode` | opt-in threaded decoding of verified compressed members, consumed and checkpointed in source order |
  | `wikimedia member parse` | opt-in process decoding and XML parsing of verified members, with bounded candidates consumed in source order |
  | `authorized command operator` | one approved command with private input snapshots and validated atomic output |
  | `procedural world simulation` | independent pinned world shards with committed observation and offset files |
  | `procedural scope validation` | one writer validates semantic families and world IDs across shards |
  | `procedural curriculum compilation` | one ordered writer streams split files and validates any structural parents |
  | `mechanism membership join` | one streaming release scan against a bounded indexed set of mechanism labels |
  | `relation source extraction` | independent pinned source files, with receipted typed assertions and unresolved locators |
  | `relation index reduction` | single writer builds compact dictionaries and split-scoped adjacency |
  | `relational sequence compilation` | one ordered writer streams split partitions from the read-only adjacency index |
  | `release verification` | shardable: byte ranges of release files, including durable lineage and LM stage coverage ranges in owned scratch |
  | `tokenizer sampling: TRAIN lineage` | shardable: byte ranges of the lineage view |
  | `family inventory` | shardable: byte ranges of `documents.jsonl`, written in file order |
  | `near-duplicate evidence` | shardable: byte ranges of `documents.jsonl`, with ordered compact shingle evidence |
  | `export document licenses` | shardable: byte ranges of `documents.jsonl`, merged as a set |
  | `export split statistics` | shardable: byte ranges of LM and chat splits, with chat bytes counted by the training reader's renderer |
  | `describe: lineage index` | shardable: byte ranges of `lineage.jsonl`, checkpointed as compact arrays and assembled into one sorted index |
  | `describe: view links` | one sequential scan per split link file, with reusable row counts and offsets |
  | `describe: view lines` | shardable: byte ranges of each view file, counting rows |
  | `describe: view rows` | shardable: runs of consecutive view rows, merged by sums and set unions |
  | `describe: source rights` | shardable: byte ranges of `documents.jsonl`, merged in file order |
  | `tokenizer sampling: rank histogram` | shardable: byte ranges of `documents.jsonl`; bytes per stratum and hash bucket are summed |
  | `tokenizer sampling: candidates` | shardable: byte ranges of `documents.jsonl`; each keeps only the documents in the lowest hash buckets of their stratum |
  | `mixture index: documents` | shardable: byte ranges of `documents.jsonl`; kept documents merged in file order |
  | `mixture index: family inventory` | shardable: byte ranges of the family inventory, each row ranked; joined to the documents after the merge |
  | `mixture index: TRAIN lineage` | shardable: byte ranges of `lm/train.lineage.jsonl`; distinct record IDs, joined after the merge |
  | `tokenizer fit` | single process: the Hugging Face BPE trainer is multithreaded natively and selects merges sequentially |

- **Progress** goes to stderr and to `scratch/verify-<release>.progress.jsonl`
  in the builder's progress format: phase, documents and bytes processed,
  documents and MB per second and an estimated time remaining for the phase.
  Phases: `hash_files`, `stage_receipts`, `snapshots`, `spans`, `documents`,
  `raw_replay`, `lineage`, `stage:<id>`, `view:<split>:boundaries`, `view:<split>`.
  During inventory hashing, `input_bytes_reused` records bytes covered by
  signed file proofs. `input_bytes_processed` records bytes actually hashed
  in that phase.
- **Receipts.** The receipt names the release ID, the verifier that accepted
  it and a digest of the stat index (device, inode, mode, size, mtime and ctime)
  of every file in the release and in the snapshots it cites. A command that
  finds a matching receipt makes one `lstat` call per file and reads no bytes:
  tens of thousands of files take seconds, however large the release. `audit`,
  `describe`, `sources`, `sample`, `review`, `lineage`, `publication`,
  `near-duplicates`, `export`, `derive-family-inventory`, `materialize-mixture`,
  `verify-mixture`, `audit-protected-lineage`, `preflight` and the training
  gate all use it, and each prints `release ID: verified by receipt` or
  `verified from the bytes in N s`. `build` and `export` have receipts of
  their own.
  The complete receipt is refused when any file was written, replaced, added or removed (an
  edit that restores the modification time still changes ctime), when the
  verifier changed, when the receipt does not carry this host's key, or when a
  file has another hard link or is writable by others. The verifier digest
  includes `corpus.release`, its scoped Corpus imports and shared verification,
  schema and rendering helpers. Export also binds the dataset and tokenizer
  validators and the config loader. An export opened by receipt still parses
  the full run config using the current schema and checks its dataset and
  vocabulary against the export. Model and optimizer schema edits can reuse
  the release and export receipts. The tokenizer, mixture and prepared-data
  receipts also bind data schemas independently. Full staging keeps its run
  schema dependency because it verifies model and runtime settings too.

  The change to verifier scope refreshes existing affected receipts on their
  next use. Published releases and exports retain their identities. Existing
  native mixtures can use `verify-mixture --reseal` to refresh their proof.
  Preparation code uses a new cache identity on this revision.
  Receipts trust the filesystem's own metadata and the key under your
  configuration directory: they are not protection against an account that can
  write both. `--cold` (also on `acquire` and `build`) ignores receipts, verifies
  every byte and refreshes the receipt; use it on `audit` after copying or
  restoring a release, or when you want an independent deep check.
  Receipts need a work directory owned by you and not writable by others, and
  files with a single hard link; when they cannot be recorded the command says
  why and verifies every time.

  For published source snapshots that verify files by SHA-256, a receipt-backed
  retry reuses completed file checks of at least 64 MiB at the same path and
  file generation. A complete snapshot receipt still requires the snapshot's
  declared inventory and adapter checks. Its verifier scope follows Corpus
  snapshot dependencies and includes the PDF extraction program and its
  bounded launcher. Model and optimizer edits can reuse snapshot receipts.
  The receipt-backed path uses the captured manifest for identity and
  dependency binding and for comparison with the cold verifier's result on a
  miss. It then independently hashes the bound manifests and checks their
  filesystem generations before returning. Release verification retains the
  declarations and file inventories for replay. It retains retrieval evidence
  for releases that declare record-admission checks.
  Wikimedia verification uses its own replay checks, and an explicit cold
  check reads the evidence again.

  When a complete proof is missing, receipt-backed build and release checks
  can reuse independently signed SHA-256 checks of files at least 64 MiB.
  Each proof binds the file's path, filesystem identity and expected digest.
  A retry hashes incomplete or changed files, including any file moved to a
  new path. The verifier still runs the remaining source, row and lineage
  checks before it signs a complete proof.
  Stage outputs of at least 64 MiB get a signed checkpoint after the checksum,
  canonical rows and ordered stage identity pass validation. The proof also
  binds the exact stage receipt and inventory entry. A retry at the same path
  can skip both stage scans, which are recorded as reused bytes in progress.
  An independent cold check reads the stage again.

  The completed-mixture, tokenizer, prepared-data and stage-bundle receipts are
  keyed the same way: on the data identities they bind and the source of only
  the modules that decide their result (the mixture, tokenizer, packing and
  staging code and what they import within the corpus and data packages), not
  the whole program. Editing the memory estimator, engines, command line or
  documentation does not make any of them unverified or force an audit replay;
  editing a module they run does. After upgrading Lab across this change, each
  such receipt is re-verified once.

`audit` verifies exactly what `freeze` did and nothing more; it prints the build
audit that was written with the release. Run it for that audit, not to verify.

`near-duplicates` compares every document, including dropped ones, against the
other splits by three-word shingles and reports pairs at Jaccard 0.65 or more
by default (`--min-jaccard`),
plus identical text. Training documents are compared with validation and test
documents, and validation with test; training documents are not compared with
each other. It is a lexical screen: it does not catch paraphrases, and MinHash
banding (16 bands of 4 hashes) finds a pair at Jaccard 0.65 about 96% of the
time, at 0.7 about 99%, and above 0.8 almost always.

It indexes the validation and test documents, then streams the training split
past that index. Memory grows with the held-out side, not the corpus: about 8
bytes per held-out shingle plus about 4 KB per held-out document, so about 6 GB
at the default bounds. The training split adds only its longest document.
`documents.jsonl` is cut into line-aligned shards of about `--shard-bytes`
(default 256 MiB). The shared runner bounds the first pass's worker
admission by CPU and memory. Training-pass workers fork and share the
held-out index read-only. Both passes use `--workers` and merge shards in
file order, so changing worker count preserves the report.
The comparison pass reports completed shards, covered training documents
and scored cross-split pairs on standard error. A resumed count includes
the records covered by accepted checkpoints.

The first pass saves verified ranges of held-out metadata and binary
shingles, with the sampled training shingles for template analysis.
The training pass commits its accumulators and byte offset every
`--checkpoint-every` training documents (default 200,000) and at each
shard's end. Both use `SCRATCH/near-duplicates`. The key binds the
release, local file generation, implementation, screen options and
shard plan for training checkpoints. Each checkpoint also binds its own
shard number and exact source byte range. A misplaced checkpoint or an
invalid cursor causes that range to replay. Each commit syncs the file and
its directory entry before returning. Retry reads healthy evidence shards,
regenerates missing or damaged ranges, rebuilds the in-memory index and
template tables, and resumes unfinished training shards. Checkpoint data is
reclaimed on success by default. Interrupted generations remain available at
the same key.

The range-binding update changes the screen identity. Rebuild comparison
checkpoints and retained shingle evidence created before this update.
When `--retain-evidence` is enabled, later changes confined to the
comparison checkpoint reader or writer can reuse the first-pass evidence.

Four paired ZFS trials each wrote 64 retained training comparison accumulator
states serially. Median writer time was 0.529 s with a file sync and rename,
and 1.014 s with the additional directory sync. This measures checkpoint
publication alone, with the production comparison run active on the host.

`--max-heldout-documents` (default 1,000,000) and `--max-heldout-shingles`
(default 200,000,000) bound the index; passing one stops the command with no
report, because every document is screened or none is.

The report's `coverage` lists documents, text bytes and documents without
words (matched by identical text only) for each split and source.
`candidate_count` counts every pair found. `--max-candidates` (default 20,000)
limits only how many are listed, in document-ID order, and
`candidates_truncated` says when the list is shorter than the count.

#### Template-aware screening

Threads, issues and pull requests of well-run projects repeat issue templates,
bot comments and CI notices, so a plain screen lists thousands of pairs that
share a template and nothing else, which hides the few that share content.
`--template-aware` scores each pair a second time over its content, and drops
nothing from the corpus:

```sh
klab corpus near-duplicates RELEASE --template-aware > near-duplicates.json
```

Use `--retain-evidence` to keep the first-pass shards for a series of screens.

```sh
klab corpus near-duplicates RELEASE --template-aware --retain-evidence
```

Repeat `--retain-evidence` with the same scratch directory to reuse verified
held-out shingles, coverage counts and sampled training shingles. Changes to
boilerplate frequency and share thresholds, candidate limits and worker counts
reuse these shards. The resolved documents file and its local generation,
shard size, sampling stride and producer behavior must match. This also works
for a lexical-only screen, which retains its own evidence without a training
sample. Every screen still verifies the release, rebuilds the index and
compares training documents against it. Reports are identical to a fresh
screen with the same comparison settings.

Retained evidence includes held-out document IDs, source locations and
shingle hashes. Its size grows with the held-out text and training sample.
It belongs to scratch and is unused by published releases. Remove inactive
`near-duplicates-*.retained-evidence` directories from `SCRATCH/near-duplicates`
to reclaim disk space. Missing or damaged ranges are regenerated.

A shingle is boilerplate in a source when at least
`--boilerplate-heldout-documents` (default 20) held-out documents of that
source contain it, or when at least `--boilerplate-sample-documents` (default 4)
of the training documents sampled one in `--boilerplate-sample-stride` (default
256, chosen by document ID) do. The held-out counts are exact. The training
sample is counted in a fixed 256 MB sketch, and the held-out side is read
before the training split is screened, so no extra pass over the corpus is
needed. A pair whose raw Jaccard reaches the threshold is classed:

| Class | Meaning | Needs a decision |
| --- | --- | --- |
| `leak` | content Jaccard (over the non-boilerplate shingles) reaches the threshold, or the text is identical | yes, listed in `candidates` |
| `content_too_short` | no non-boilerplate shingle on either side, so content cannot tell the documents apart | yes, listed in `candidates` |
| `partly_template` | raw Jaccard reaches the threshold, content Jaccard does not, but boilerplate is under `--boilerplate-min-share` (default 0.5) of what the two share | yes, listed in `candidates`: the match is mostly content that falls just under the threshold |
| `template_only` | raw Jaccard reaches the threshold, content Jaccard does not, and boilerplate is at least that share | no: counted, summarized per held-out document in `template_only` |

Each candidate carries `jaccard` (raw), `content_jaccard` and
`boilerplate_share` (the share of its shared shingles that are boilerplate).
Each `template_only` entry gives the held-out document, its number of pairs, the
highest raw Jaccard, the lowest boilerplate share, and its closest partner by
content Jaccard, so a reviewer can spot-check the pairs nearest the line.
`class_counts`, `template_only_count` and `template_only_document_count` count
everything, listed or not, and [`klab preflight`](pretraining-preflight.md)
prints them. Because a `template_only` pair is not a candidate, no decision
record is needed for it; the strict screen (the default) lists every pair.
LSH also proposes pairs from the content shingles, so the same text inside two
different templates is found. This doubles the hashing of documents that
contain boilerplate.

It can miss in one direction that matters: text that many documents repeat is
taken for template, so a held-out document whose content is also repeated by 20
or more held-out documents of its source (or by roughly a thousand training
documents) can be called `template_only` against a training copy. A template
used by only a few documents is not recognised, and its pairs stay candidates.
Raise `--boilerplate-heldout-documents` to be stricter.

Add `--list-template-pairs` to retain the pair-level `template_only`
classifications in the JSON report. The separate `template_pairs` list is
independently bounded by `--max-candidates` and has its own truncation flag.

#### Passage screening and labeled audits

```sh
klab corpus near-duplicates RELEASE --passage-words 64 --template-aware --list-template-pairs --retain-evidence > passage-screen.json
klab corpus audit-evidence LABELS.json
```

`--passage-words` accepts widths from 16 to 512 lexical words. Each paragraph
has deterministic windows with half-width overlap and a final shorter window
when needed, with an eight-word minimum. Pair records carry passage IDs and
half-open codepoint offsets in their parent normalized documents. In passage
mode the held-out cap and frequency thresholds count passages. The training sample still selects
parent documents by ID and contributes their windows. Coverage and template
totals count windows, including overlap. Checkpoints commit after whole
parent documents. The width enters the retained evidence key.

Passage matches are advisory. Segmentation and lexical proposals can miss
embedded copies, and exact repeated passages can be ordinary boilerplate.
Pretraining acceptance uses a separate document-level screen. An upgrade
starts new near-duplicate checkpoint and retained evidence keys.

The audit reads a local JSON file with optional `annotations` and `screens`
arrays. For each annotation group give `kind`, `partition`, `offset` (default
zero), and consecutive `rows` with `document_id` and `expected`. Supply an
ISO-style language label or null for `detected-language`, an array of
`email_like` and `phone_like` for `privacy-candidates`, a boolean for
`template-lines`, or a keep boolean for `source-quality`. The quality group
also takes `quality_rule` with the same `field`, `minimum`, and `missing`
options as TRAIN selection. Optional `options` for template groups are
`sample_documents` and `min_support`. Detected language groups can set
`memoize_content`. The audit verifies the annotated page and its exact
document order.

For each screen group give `report` relative to the labels file or an
absolute path, `sha256` of the report bytes, and `pairs`. Each pair has a
two-element `units` array of document IDs or passage IDs and `expected` set
to `candidate`, `template_only`, or `absent`.

```json
{
  "screens": [{
    "report": "passage-screen.json",
    "sha256": "SCREEN_SHA256",
    "pairs": [{"units": ["PASSAGE_ID_A", "PASSAGE_ID_B"], "expected": "candidate"}]
  }]
}
```

The output binds the labels, sidecar payloads and screen digests and reports
precision, recall, and language coverage with abstentions. The audit counts
an omitted pair as `unlisted` when a required list is incomplete and excludes
it from precision and recall. Keep label sets to at most 1,000 examples and
screen files to 64 MiB. Use multiple label files for larger audits.

The connected synthetic fixtures cover a planted document copy, a contained
passage, template-only and unrelated pairs, repeat lines, multilingual text,
an unsupported Italian row, and a phone format outside the detector's
coverage. The four labeled document pairs and the planted passage agreed
with the screen. Ten labeled annotation rows yielded nine correct language detections and
one abstention, phone recall of 1/2, and quality keep recall of 2/3 for the
declared score threshold. The repeated-line labels all agreed. These are
controlled sample results. Evaluate thresholds on source-specific labels
before applying them to a production recipe.

Three single-worker lexical scans on a warm NVMe fixture of 40,000 documents
returned identical document reports in a median 4.89 s before and 4.90 s after.
Passage mode screened 80,000 windows in 7.02 s. Logical reads were 105.27 MB
for the document screen and 106.26 MB for passages. Peak process RSS was about
164 MiB and 168 MiB respectively. Release verification was outside the interval.

#### Record document-level overlap decisions

Save the report to a file and decide every listed pair in a decision record
that names the report by the SHA-256 of that file, so a record cannot be reused
for another screen:

```yaml
schema_version: 1
release_id: RELEASE_ID
report_sha256: SHA256_OF_THE_REPORT_FILE
accepted_by: NAME
accepted_on: 2026-01-31
decisions:
  - documents: [DOCUMENT_ID, DOCUMENT_ID]
    decision: merged   # merged, dropped, or kept (kept needs a reason:)
```

When a report is dominated by one kind of match (for example thousands of
GitHub threads that share issue templates and bot comments), accept that class
once and list only the exceptions. A `default` decides every listed pair that has
no entry of its own; it can only be `kept` and needs a reason, and the record's
`accepted_by` and `accepted_on` still name who accepted it:

```yaml
default:
  decision: kept
  reason: Matches are templated or boilerplate text, not shared content.
decisions:
  - documents: [DOCUMENT_ID, DOCUMENT_ID]
    decision: dropped   # an exception to the default
```

A record is complete when every listed pair has a decision (its own or the
default), `kept` pairs give a reason, and the report is not truncated. [`klab preflight`](pretraining-preflight.md)
checks all three, and that the screen covered every document of this release.

## Long steps and what a failure costs

The recovery inventory starts from Lab `fa567164` and incorporates the later
recovery changes noted below. A committed unit is work a retry can authenticate
and reuse. A completed verification receipt can
avoid repeating a check on unchanged inputs in normal receipt-backed mode.
An independent cold audit reads the evidence again. Timings describe the named
workloads and revisions. The cost of interrupting today's large runs still
needs measurement where the table gives historical or fixture evidence.

### Recovery acceptance batches

Use the retained Workshop release and its pinned inputs for production trials.
[#485](https://github.com/supernovae/model-lab/issues/485) preserves the incident history
and earlier measurements. Each current trial has a specific stopping point.

- [#985](https://github.com/supernovae/model-lab/issues/985) measures interrupted native release assembly.
- [#986](https://github.com/supernovae/model-lab/issues/986) checks a native multi-segment preparation and loader handoff.
- [#987](https://github.com/supernovae/model-lab/issues/987) measures manual training and development evaluation replay.
- [#988](https://github.com/supernovae/model-lab/issues/988) covers an opt-in supervised restart on the same layout.

The table below records the wider coverage still needed. Each trial qualifies
only the workload, fault point and layout it exercises.

The [retained 12B-target packing trials](runtime.md#retained-recovery-after-an-appended-block)
cover checkpoint recovery for exact and changed contiguous array generations.
The [referenced trial](runtime.md#retained-referenced-packing-recovery) covers
the packing stage at the same scale using a schedule over the retained
contiguous IDs. The native multi-segment workflow, complete upstream handoff
and slower-storage trials remain open.

| Batch | Remaining validation | Acceptance evidence |
| --- | --- | --- |
| Acquisition through release | Extend the [measured Git and archive restart trials](design/corpus-workarea.md#interrupted-transfer-and-file-selection) to wider dump ranges. Run the outstanding native index, duplicate-group, family split and finalization faults on the retained workload, including remaining unmeasured verification and publication boundaries. Profile the held-out template screen and the biggest replay units. Include slower storage where practical. | State the largest replayed range, group, sort, transfer or publication step. Compare the resumed release and audit outputs with an uninterrupted run and retain the corrupt-checkpoint refusals. |
| Release through prepared training inputs | Run the ordinary preparation commands on the pinned release and one plain local workload. Interrupt encoding, final assembly and the release-to-prepared handoff. Compare contiguous and referenced preparation and loading on the same schedule. Measure native snapshot replay, pinned tokenizer verification and the replay cost of the native fit call. | Record reused files and ranges, bytes read and rewritten, and identical tokens, masks, selected counts and schedule order. Identify any full fit, source scan or finalization step that still exceeds its intended replay bound. |
| Prepared inputs through training and results | Verify recovery of model, optimizer, RNG and data-order state in a supported supervised training run. Record the device layout and any acknowledged changes as described in [checkpointing](checkpointing.md#resume). Measure the replay units for warmup, evaluation and probes, post-training objectives and weight export. | Compare uninterrupted and resumed state and outputs at the declared recovery granularity. Record the observed maximum lost work, checkpoint overhead, scratch and retention, and the progress and refusal evidence for each path. |

For each batch, record the pinned workload and revision, carried-forward
receipts, fault point, fresh and resumed wall time, peak RSS, peak scratch,
and logical and device I/O. Record which paths have measured replay
bounds and verified equivalent outcomes on their supported configurations.
Track expensive indivisible operations separately until their replay cost
is reduced or explicitly accepted. An
isolated fixture demonstrates its own workload and recovery boundary.

#### Retained release audit and receipt reuse

The November 28, 2026 audit verified all 390.03 GB of declared members,
33 source snapshots and coverage for the retained Workshop release
`2bc68a80c4853fbcf9b3362b0d166147fbf41a55e824c8f5bbddfea566decc7a`.
The pinned manifest SHA-256 was
`aa0275b71c7f8cd6f17ad2f57a805434cb19be9d4187fc14528827e35f294d26`.
The full verification started on revision `60d4252e` in receipt-backed mode.
The previous whole-release receipt predated its verifier. The workspace used
NVMe for the inputs, private ZFS scratch and at most eight workers.

| Audit path | Wall time | Peak process RSS | Verification evidence |
| --- | ---: | ---: | --- |
| Full verification and receipt publication | 27 min 38 s | 7.98 GB | 1.06 TB of cumulative verification reads reported across passes |
| Fresh audit command on `93ec16b5` | 1.80 s | 120 MB | Signed receipt matched 46,386 filesystem entries, zero device bytes read |

The progress journal recorded a peak of 20.11 GB of logical scratch
and 11.61 GB allocated. Multiple passes over the same artifacts contribute
to the cumulative read counter. The two commands printed byte-identical
audit JSON with SHA-256
`de3ab2c3bd363add624fb17e249466f83a557520706867be57f186332e49a882`.
An isolated receipt lookup on the same revision took 1.47 s including
opening the verified release and read 2.29 MB logically. The receipt
covered the five previously committed inventory files totaling 308.37 GB,
along with the subsequent row, snapshot and coverage checks. This is evidence
for the complete verification and its next consumer. The individual
[restart trials](#retained-workshop-inventory-recovery) measure recovery at
specific fault points. [#485](https://github.com/supernovae/model-lab/issues/485)

### Acquire, build, and publish a release

| Step | Committed unit | Work repeated after a stop | Measured evidence |
| --- | --- | --- | --- |
| Acquisition and transport cache | Published source snapshot, verified transport body or adapter-specific checkpoint. See [recovery by source adapter](#recovery-by-source-adapter). | Indexed Wikimedia retains committed planning and extraction groups. Eligible pinned archive and wiki bodies reuse their signed pin check. Partial archive and MediaWiki transfers reuse the available prefix when the server supports byte ranges. | On a 287 MiB Wikimedia shard, a stop after 128 planned members avoided 539.88 MiB of retry decompression. [#592](https://github.com/supernovae/model-lab/pull/592) |
| Snapshot verification | Signed byte checks of eligible files in published snapshots, then a complete snapshot proof. | Reuse completed file hashes or a signed hash prefix for a large file. An explicit cold check reads the bytes again. | Historical Workshop cold pass, about 15 min for 33 snapshots and 108 GB. See [snapshot hash recovery measurements](#snapshot-hash-recovery-measurements). |
| Native disk build, normalize | Receipted shard per source file with normalization-specific producer identity. | Verify completed shards and re-normalize unfinished files or shards with changed normalization inputs. | See [native normalization reuse measurements](#native-normalization-reuse-measurements). Historical Workshop normalize took about 25 min for the 6.7M-document workload. [#491](https://github.com/supernovae/model-lab/pull/491) |
| Native disk build, index and dedup | Verified prepared-file groups and ranges, transactional compact index parts and individual SQL indexes, duplicate-group and member windows, chain compression and ranked component windows, and final decision journals. Reviewed row admission uses indexed file and row numbers. | Repeat the unfinished index group, range, or SQL operation. Signed complete rows can bypass the compact part files. Restore verified binary links and resume the unfinished group window or member suffix. Apply a complete decision journal directly. Partial chain compression and ranked reduction can still reconstruct ordinal state. | See [native compact assembly recovery measurements](#native-compact-assembly-recovery-measurements), [chain compression](#native-chain-compression-measurements), [ranked reduction](#native-ranked-reduction-measurements), and [large duplicate groups](#native-large-duplicate-group-measurements). Historical Workshop indexing took about 30 min for roughly 13M rows. [#485](https://github.com/supernovae/model-lab/issues/485), [#450](https://github.com/supernovae/model-lab/issues/450) |
| Native disk build, views and publication | Verified span and view append boundaries at 25,000 input rows or 64 MiB, lineage and view measurement checkpoints, a receipted census, and a signed ready receipt before rename. | Publish an intact ready build by rename. On partial retry, reconstruct both stage digests during prefix verification and render the uncommitted tail. Reuse finished census work for matching inputs. Carry view, audit and rejection checksums into the manifest. A stop in the final lineage sort or measurement merge may repeat that step. | See [native build census measurements](#native-build-census-measurements) and [native finalization recovery measurements](#native-finalization-recovery-measurements). [#579](https://github.com/supernovae/model-lab/pull/579) |
| Completed-preparation build | Authenticated admission and source renders, reusable row phases, view range checkpoints and a signed receipt before publication. | Reuse authenticated upstream phases after downstream changes. Repeat an unfinished phase. View recovery verifies the committed prefix and resumes from stored span and document cursors. Intact staged views can publish directly, and a renamed build can recover completion from the signed receipt. Reuse signed copies of unchanged controls. A stop inside a copy can repeat that file. | See [completed-preparation input reuse measurements](#completed-preparation-input-reuse-measurements), [row phase measurements](#completed-preparation-row-phase-measurements), [view recovery measurements](#completed-preparation-view-recovery-measurements) and [control copy recovery measurements](#completed-preparation-control-copy-recovery). |
| Freeze | Native staging rename and build tombstone, then the public release. Inline native freeze records a signed handoff after build verification. Completed preparation seals a retained release against its existing build. | Reuse the complete staged receipt or the unchanged verified build after its first rename. Other resumes can reuse eligible file and replay proofs. | See [staged freeze recovery measurements](#staged-freeze-recovery-measurements). [#501](https://github.com/supernovae/model-lab/pull/501) |
| Native release verification row indexes | Signed checkpoints for span scanning and ordering, document scanning, duplicate decisions and raw replay ordering in explicitly chosen owned scratch. | Reuse completed phases by exact file generation. An interruption during a scan or an SQL reduce or sort repeats that phase. Raw replay and downstream coverage retain their own recovery boundaries. | See [native release row index measurements](#native-release-row-index-measurements). |
| Streaming LM view verification | Each payload and lineage member has receipted line-boundary scan windows. Paired coverage ranges use both member generations and the sealed document index. | Resume the unfinished boundary scan and coverage ranges. Keep valid offsets for an unchanged member when its counterpart changes. | See [LM stage and view recovery](#lm-stage-and-view-recovery). |
| Release verification, `audit`, and `sources` | Signed inventory hashes, ordered canonical-stage and raw-replay cursors, completed check receipts, and checked lineage and LM stage ranges in owned scratch. `audit` and `sources` read the published report after verification. | A receipt-backed retry skips eligible completed checks and continues the remaining work. Cold mode starts the checks from bytes. | See [inventory hash recovery measurements](#inventory-hash-recovery-measurements), [stage output verification measurements](#stage-output-verification-measurements), [raw source replay recovery](#raw-source-replay-recovery) and [lineage and LM stage range recovery](#lineage-and-lm-stage-range-recovery). An earlier cold audit took 67.3 s on 13.2 GB synthetic data, and the first receipt-backed audit took 0.94 s. [#500](https://github.com/supernovae/model-lab/pull/500), [#450](https://github.com/supernovae/model-lab/issues/450) |
| `describe` | Cached measurement runs, per-split link offsets and verified lineage index ranges when a proof store or persistent scratch is available. Release verification has its own receipt. | Resume missing index ranges, link files and measurement ranges. An unfinished index sort or cold release check can repeat. Each chat view is one measurement run. | See [describe lineage index recovery measurements](#describe-lineage-index-recovery-measurements) and [describe link planning recovery measurements](#describe-link-planning-recovery-measurements). An earlier full measurement took 55.1 s for 5M synthetic rows (23 GB), 12 workers, without a tokenizer. [#502](https://github.com/supernovae/model-lab/pull/502) |
| Corpus `export` | Signed measurements for document license labels and each LM or chat split. Range checkpoints with persistent scratch. Final export directory and verification receipt. | Reuse completed measurements after interruption or a change to the run config or vocabulary. Persistent scratch also recovers finished ranges inside an unfinished measurement. | See [export verification measurements](#export-verification-measurements), [export license scan measurements](#export-license-scan-measurements) and [chat export split measurements](#chat-export-split-measurements). |

#### Native release row index measurements

On Linux tmpfs, the row verifier reported the following logical and allocated
peaks for named files while building the streaming span and document indexes.
The measured peaks matched the sum of the completed SQLite files. The
synthetic inputs used unique documents with about 2 KiB of text and one
normalized duplicate key each. These figures cover index construction with
one worker. Full verification also runs source replay and view checks.

| Documents | Document and span input | Observed named index scratch |
| ---: | ---: | ---: |
| 10,000 | 25.02 MB | 8.86 MB |
| 60,000 | 150.17 MB | 53.09 MB |
| 180,000 | 450.61 MB | 159.64 MB |

One cold NVMe pair used 300,000 synthetic documents, 875 MB of
document JSONL and 41 MB of span rows. The measured interval covered
index construction or restore through planning raw-source replay.
Release inventory hashing, raw replay, lineage and view checks were
outside the interval. Retry followed SIGKILL after both indexes were
complete. Ordered index rows matched across all cases.

| NVMe run | Wall | Logical reads | Device reads | Device writes | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior fresh | 7.431 s | 5.93 GB | 916 MB | 342 MB | 194 MiB |
| Checkpointed fresh | 8.125 s | 6.22 GB | 916 MB | 342 MB | 201 MiB |
| Prior retry | 7.803 s | 5.93 GB | 916 MB | 342 MB | 194 MiB |
| Checkpointed retry | 0.955 s | 326 MB | 287 MB | 16 KiB | 98 MiB |

The two indexes totaled 342 MB. Sealing added a read of the new
index files. With a same-generation retry, the completed document
index is checked by digest and opened read-only. The verifier keeps
one generation per index for the selected release path, reclaims its
abandoned replay scratch when restarting and clears the indexes after
successful row verification.

With source files on NVMe and scratch on a rotational ZFS pool, one
pair took 14.473 s before and 18.623 s with checkpoints when fresh.
Retry took 7.881 s before and 0.558 s with checkpoints. The retry
used the pool's warm cache, so it measures saved work with that cache
state. Both backends produced the same index rows.

##### Retained Workshop row-index recovery

On the retained pretraining release, eight workers indexed 20,869,920
document rows and the same number of span rows, with NVMe input and
private NVMe scratch. SIGTERM stopped the audit as raw-source replay
began. The retry used the same scratch and proof namespace. It
authenticated the completed document index and skipped both index
builds. About 200 GB of source members were reused. The two sealed
indexes and their file lookup table occupied 15.09 GB.

| Row-index measurement | Fresh | Retry |
| --- | ---: | ---: |
| Wall time through raw replay entry | 375.30 s | 7.07 s |
| Logical process reads | 443.77 GB | 13.74 GB |
| Process storage reads | 212.41 GB | 0 GB |
| Peak named scratch | 18.38 GB | 15.09 GB |

The timed interval starts at row indexing and ends when raw replay
begins. The retry hashes the document index and reads its replay
groups. These were single trials with the host's page cache in place.
The document index seals after duplicate validation and source-order
sorting. Interrupting inside the document pass or sort
can still repeat that pass. Raw replay and downstream lineage, freeze
and export remain in the [recovery matrix](#recovery-acceptance-batches).

##### Signed streaming row index phases

The streaming verifier writes the document ID index during ingestion and
keeps its checked source-order spool for the final sort. If the sort
is interrupted, the retry starts from that spool. Completed duplicate
decisions and raw replay group counts also have their own checkpoints.
`corpus plan --inspect-verification` reports `reuse_verified` for
a matching signed phase, with zero bytes scheduled for verification of
its SQLite output.

The verifier discards the span spool after the sorted lookup is ready.
It keeps the checked document facts and their spools until the audit
finishes. Changing a source or the verification code invalidates the
affected checkpoints. Changing an index generation also invalidates
downstream coverage ordinals. Existing release manifests require no
rebuild. Scratch indexes from the previous verifier are rebuilt when
needed.

On the retained Workshop release, eight workers scanned 20,869,920
span rows and the same number of document rows. Inputs and scratch
were on NVMe with the host's existing page cache. These isolated runs
start at row indexing and stop before raw source replay. In the new
path a separate attempt received SIGTERM six seconds into replay sorting.
Its retry skipped input scanning and duplicate decisions, rebuilt the
unfinished sort in 30.66 s, and produced the same 30,161 ordered source
groups and group digest as the prior verifier.

| Row index operation | Prior verifier | Signed phases |
| --- | ---: | ---: |
| First pass through entry to replay sorting | 333.74 s | 354.05 s |
| Retry with completed indexes | 6.03 s | 0.40 s |
| Logical reads for that completed retry | 13.75 GB | 8.14 MB |
| SQLite scratch retained before raw replay | 12.93 GB | 19.60 GB |

Retaining the checked spools increased scratch use and made the first
pass to the sort boundary about 20 s longer in these trials. Full
uninterrupted wall time on the new path was outside this trial. The
recovery boundary is the completed scan or SQL phase. A stop within a
scan can still repeat it, and the sort itself starts over after a stop.
[#485](https://github.com/supernovae/model-lab/issues/485)

##### Compact span lookup

Native releases emit spans in acquisition order and documents in ID
order. The verifier writes the checked span facts into a temporary
table, sorts by document ID and seals a primary-key table that
contains the lookup values. Canonical hex IDs occupy 32 bytes in the
index. Document replay can find its span with one B-tree lookup. The
temporary table and sort can spill to the verifier's scratch device.
Interrupting before the span stage seals still repeats that stage.

A four-worker build of a synthetic 2,097,152-span fixture on ext4 NVMe
took 6.15 s with the previous index and 6.48 s with the compact index.
Logical writes rose from 949 MB to 1.02 GB, and the sealed span index
shrunk from 475 MB to 275 MB. The build times are single trials.
In a separate lookup comparison, one process queried every ID in
sorted order under a 400 MiB cgroup limit. Both layouts returned the
same ordered raw-span digest in three paired trials. Each trial
requested file-local cache eviction on its private index.

| Lookup measurement | Previous index | Compact index |
| --- | ---: | ---: |
| Median wall time | 15.99 s | 7.33 s |
| Median process reads | 9.43 GB | 309 MB |
| Median process storage reads | 772 MB | 275 MB |

On the retained 20,869,920-span release, the sealed span index shrank
from 4.87 GB to 2.72 GB. Both layouts contained the same row count.
All 16,384 span lookups sampled across the ID space matched on every
field. The production compact build took 61.68 s in an isolated
span-stage run. The previous layout took 56.95 s in the full audit
above. These single timings used eight workers, NVMe scratch and
uncontrolled cache state. The synthetic lookup comparison isolates the
effect of the layout on ordered reads.

The changed verifier rebuilds existing row-index checkpoints on first
use. Other receipts issued by the changed verifier domains also
refresh. Released corpus artifacts remain usable.

#### Streaming replay coverage measurements

Three synthetic Linux tmpfs runs per size compared the lineage, stage and
view coverage reducers over the same immutable document index. The largest
case read 1.63 GB through the previous SQLite reducer and 45.58 MB through
the bitmap reducer. Peak process RSS was 78.9 MiB and 63.3 MiB respectively.
These figures cover membership reduction, excluding payload replay and
index construction.

| Indexed documents | SQLite time | Bitmap time | SQLite logical scratch | Bitmap logical scratch |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3.0 ms | 1.3 ms | 430 KB | 125 bytes |
| 25,000 | 77.1 ms | 29.0 ms | 9.95 MB | 3.13 KB |
| 180,000 | 715 ms | 234 ms | 71.97 MB | 22.50 KB |

Separate cold audits used local prose sources, one worker and the same
release bytes on both revisions. These are medians of three synthetic Linux
tmpfs runs. Scratch is the sampled peak allocated space for named files,
including the span and document indexes.

| Documents | Prior audit | Bitmap audit | Prior named scratch | Bitmap named scratch |
| ---: | ---: | ---: | ---: | ---: |
| 136 | 103 ms | 103 ms | 303 KB | 205 KB |
| 2,056 | 725 ms | 725 ms | 3.30 MB | 2.35 MB |

#### Streaming duplicate verification measurements

The document scan records each declared duplicate key with its representative.
The `document_duplicates` phase groups that compact evidence in one file-backed
sort. It verifies that every key resolves to one representative. Raw and
normalized hashes use binary encoding and canonical origins keep their exact
text. Each key method has its own namespace. The intermediate evidence is
discarded once checked, before the document index is sealed. A retry can
reuse the checked index and only repeats grouping if that index did not seal.
SQLite can spill its sort to a temporary file. Include that file in storage
provisioning alongside the named scratch files.

Three paired single-process trials per size used NVMe-backed scratch and
warm database pages from the preceding insert. The synthetic inputs had
two digest keys per document and a canonical origin for every second
document. A quarter of the documents were in five-member groups. These times
include inserting the synthetic rows and building the common ID index,
plus duplicate-key validation. They exclude reading real release payloads,
raw replay, and the remaining release checks.

| Documents | Prior time | Grouped check time | Prior sampled peak scratch | Grouped sampled peak scratch |
| ---: | ---: | ---: | ---: | ---: |
| 25,000 | 0.167 s | 0.135 s | 23.83 MB | 14.64 MB |
| 300,000 | 3.209 s | 1.707 s | 286.04 MB | 229.95 MB |
| 1,000,000 | 12.026 s | 6.351 s | 1.08 GB | 775.17 MB |

For one million documents, duplicate validation alone fell from 8.626 s to
1.563 s and from 23.95 GB to 557 MB of logical process reads. The resulting
document index occupied 390 MB, down from 953 MB. Sampled peaks include
SQLite's open temporary sort files. Peak process RSS was 153 MiB before
and 162 MiB after. The logical read counters include cache hits.

A separate full cold audit used the same 40,002-document local Markdown
release on both revisions, with one worker and input-cache eviction
requested before each trial. Across three pairs, median time was 2.681 s
before and 2.625 s after. Storage reads stayed at 253 MB, and storage writes
fell from 45.0 MB to 32.2 MB. Sampled peak allocated space for named scratch
fell from 44.85 MB to 32.06 MB, and peak RSS fell from 134 MiB to 130 MiB.
Both revisions returned the same release ID. Whole-audit performance
on the production release and slower storage remains to be measured.
[#450](https://github.com/supernovae/model-lab/issues/450)

#### Staged freeze recovery measurements

For an ordinary inline build frozen in its existing Corpus work root,
freeze records a host-local signed handoff before moving the verified build.
A retry checks the staged payload and pinned input generations against that
handoff, including the inode of the moved directory. The release manifest
still has to match the expected build and placement. A stale handoff falls
back to staged verification. Shared placement uses its existing checks, and
`--cold` runs the byte checks even if a handoff exists.

A synthetic NVMe fixture contained 896 local documents, 401 MB of build
artifacts and 131 MB of pinned source files. An initial SIGKILL stopped
freeze with a sealed staging directory. Three trials measured the retry
up to the publishing rename, with cache eviction requested between
attempts. Only the staged receipt was removed for the receipt-backed
control. Earlier eligible file and stage proofs could still be used.

| Staged freeze attempt | Median wall time | Storage reads |
| --- | ---: | ---: |
| Complete staged check required | 2.234 s | 534 MB |
| Completed staged receipt available | 0.234 s | 72 KiB |
| Explicit cold check | 2.606 s | 534 MB |

The final retry published in 0.247 s and preserved the staged manifest
and release ID. These NVMe measurements predate the signed build handoff.

##### Retained Workshop freeze recovery

A private copy of the retained 390.03 GB Workshop release and its 33
source snapshots used rotational ZFS storage for payloads and NVMe for
scratch. The trial used eight workers and the existing host page cache.
The first build verification started without receipts and took 2,938 s.
SIGKILL stopped freeze immediately after the verified build moved into
staging, before it wrote a staged release manifest. The interrupted
attempt read 1.31 TB logically.

The plan found the signed build handoff and forecast zero verification
scratch. The retry published in 3.03 s, with 2.08 MB of logical reads,
and reproduced the original manifest byte for byte. The log confirmed
reuse of the build handoff. These times measure the first full check
and a restart from one committed boundary.
[#450](https://github.com/supernovae/model-lab/issues/450), [#485](https://github.com/supernovae/model-lab/issues/485)

#### Snapshot hash recovery measurements

A local source snapshot contained four synthetic files totaling 1.22 GB on
NVMe. Fresh receipt-backed verification took medians of 1.525 s before the
change and 1.527 s after it, with two workers and three fresh processes per
condition. Before each run the fixture requested page-cache eviction.
Both versions read the same 1.22 GB from storage.

Three SIGKILL trials stopped a serial verifier after it signed the largest
file's check. The two-worker retries took a median of 1.128 s. Each reused
537 MB of verification and read 688 MB from storage. An explicit cold
pass read all 1.22 GB. The signed file proof was 1,642 bytes on the fixture.
These results cover snapshot verification before signed prefix recovery.
Snapshots verified through the file inventory now share the large-file
recovery path described below.

##### Snapshot receipts across model edits

Two retained Workshop snapshots were copied to private NVMe scratch. One
contained 3,812 Git documentation files. The other contained one 4.06 GB
row shard with a 223 MB manifest. Each timed verification used a separate
process and the bounded metadata store with a 1 GiB database cap. The files
were already in cache. A trial deleted just the complete snapshot receipt
from the private proof store, leaving member SHA-256 checkpoints in place.
The other trial changed the AdamW peak learning-rate validator after a
snapshot receipt had been recorded.

| Snapshot | Logical reads after model edit, prior vs scoped | Logical reads on receipt miss, prior vs scoped | Peak RSS on receipt miss, prior vs scoped |
| --- | ---: | ---: | ---: |
| Git documentation | 35.2 MB vs 4.2 MB | 34.5 MB vs 29.3 MB | 89 MiB vs 86 MiB |
| 4.06 GB row shard | 1.17 GB vs 447 MB | 1.17 GB vs 674 MB | 771 MiB vs 79 MiB |

Both model-edit trials reused the scoped snapshot receipt. Wall times
after the edit went from 1.64 s to 0.61 s for Git and from 26.89 s to
23.28 s for the row shard. The member hash receipt already covered the
row shard in the prior model-edit trial, so the saving came from avoiding
the repeated snapshot checks. All trials reported zero device reads. The
row trials held about 267 MB of named SQLite scratch. Snapshot identities
matched for every trial. On a receipt miss the row shard took 27.60 s on
the prior code and 24.67–34.93 s in two trials with the scoped verifier.
The slower trial ran alongside the local test suite. Both scoped trials
read the same number of bytes.

The shared verifier-source update refreshes affected receipts on next use.
The completed-preparation producer key and prepared-cache identity match
the previous revision, so their existing payloads remain selectable.

##### Snapshot receipts across builder edits

Frozen-split verification lives with its input parser. The standalone
snapshot authority follows that check without importing split generation,
build emission or completed-preparation publication. Inventory completion
has its own dependency closure for row validation, normalization, rights
and inventory writing. It still requires signed execution and current
input and output generations.

On the same retained NVMe snapshots, a simulated edit to split generation
and the two build emitters expired the prior snapshot receipt. The new
authority retained it. The trials changed only the source read by the
authority calculation. Each row is a paired comparison with cached pages
and unchanged snapshot IDs.

| Snapshot | Logical reads after edit, prior → current | Wall time |
| --- | ---: | ---: |
| Git documentation, 3,812 files | 30.15 → 3.34 MB | 1.030 → 0.417 s |
| 4.06 GB row shard | 674.69 → 447.24 MB | 1.671 → 1.379 s |

The shard still opens its 223 MB manifest through the bounded metadata
store. The first refresh under the new snapshot authority used the existing
member byte receipt. It read 672.87 MB for the shard and 28.33 MB for Git.
The snapshot scope fell from 88 to 40 modules. Exact file, inventory hash
and prepared-data authorities match the prior revision.

The new split loader advances the native normalization and index producer
keys, and dependent build work follows the new inputs. Existing published
payloads keep their content identities. Other Corpus semantic receipts
refresh on first use. An inventory completion with the former dependency
scope needs current producer evidence for reuse.

#### Inventory hash recovery measurements

Six synthetic files totaling 2.38 GB were hashed with two workers on
NVMe. The cold trials requested removal of the fixture from the page cache
before each pass. Three runs gave median times of 1.815 s before the change
and 1.801 s after it, with the same 2.38 GB fetched from storage.
In an interleaved follow-up, fresh receipt-backed runs took 1.70–1.96 s
and fetched the same bytes.

SIGKILL stopped a serial attempt after the two largest file proofs were
durable. The retry with two workers took 0.742 s, reusing 1.54 GB and
hashing 840 MB. After all four eligible proofs existed, the inventory
pass took a median of 41 ms and hashed the remaining 35 MB of small
files. The four signed proofs contained 6,196 bytes. An explicit cold
pass still hashed every file. These times cover inventory hashing.
At the time of this measurement an unfinished file repeated as a whole.
[#450](https://github.com/supernovae/model-lab/issues/450)

##### Retained Workshop inventory recovery

On November 28, 2026, the retained Workshop pretraining release
`2bc68a80c4853fbcf9b3362b0d166147fbf41a55e824c8f5bbddfea566decc7a`
contained 20,869,920 documents and 390.03 GB of declared members. Its pinned
manifest SHA-256 was
`aa0275b71c7f8cd6f17ad2f57a805434cb19be9d4187fc14528827e35f294d26`.
The manifest inventory pass checked 308.49 GB, including the manifest bytes.
Stage outputs are verified in a separate phase.

The input was on ext4 over NVMe, with the progress journal in private ZFS
scratch and four hash workers. Each trial used receipt-backed mode. The
full inventory comparison used an empty proof domain outside the release
root to measure a complete byte scan. The recovery trials used a fresh
private namespace under the owning work root. The OS cache was left in
place between attempts.

SIGTERM interrupted the recovery trial after it processed 225.03 GB, when
four file receipts covering 120.14 GB were durable. They covered the
release's spans, document lineage, TRAIN view and TRAIN view lineage.
The retry reused all four. The unfinished 188.23 GB document file had no
receipt, so the retry hashed it from byte zero, repeating about 105 GB.
This was the largest file in the inventory.
The trials wrote only to dedicated scratch and proof paths.

| Inventory attempt | Wall time | CPU time | Process reads | NVMe reads | Verified bytes reused | Peak observed RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full scan | 255.2 s | 168.4 s | 308.53 GB | 308.53 GB | 0 GB | 172.1 MiB |
| Interrupted scan | 151.7 s | 125.3 s | 225.08 GB | 214.77 GB | 0 GB | 147.4 MiB |
| Retry | 191.3 s | 99.8 s | 188.39 GB | 173.79 GB | 120.14 GB | 115.0 MiB |

The retry avoided 38.9% of the inventory's hashing work. Across both
recovery attempts, the verifier hashed 413.38 GB, including the repeated
105 GB. These were single runs under the host's existing cache conditions.
The NVMe column uses whole-device read counters.

The measurement stopped at stage verification. The subsequent
[stage-output trial](#retained-workshop-stage-recovery) uses the same
release and inventory receipts. [#485](https://github.com/supernovae/model-lab/issues/485)

##### Recovery inside a file hash

Receipt-backed inventory verification checkpoints every 512 MiB for
eligible release and snapshot files. The signed checkpoint binds the
absolute path, file generation, expected SHA-256 and verifier. It stores
one block-aligned offset and the SHA-256 state. A retry seeks to that
offset and still compares the final SHA-256 against the manifest. A
damaged or stale receipt starts the file at byte zero. Completed files
retain their usual signed verification receipt.

The checkpoint path uses the OpenSSL loaded by Python when its SHA-256
context API is available and a restore test succeeds. Other providers,
FIPS mode and ineligible files use the ordinary file hash. `--cold`
always hashes from byte zero. Eligible Corpus receipts refresh under
the new verifier authority. Prepared-file verification retains its
existing authority. Release and snapshot manifests use the same digest
and format.
The [canonical stage](#recovery-inside-a-canonical-stage) and [raw replay](#recovery-inside-a-raw-source)
checks have separate semantic cursors. [OpenSSL SHA-256 API](https://docs.openssl.org/3.0/man3/SHA256_Init/)

The 188.23 GB document inventory above was checked in single-worker
trials on NVMe. SIGKILL stopped the checkpointed pass at 96 GiB plus
504 MiB. The retry reread those 504 MiB and verified the remaining
suffix. Each completed pass checked the same manifest SHA-256.

| Attempt | Wall time | File bytes hashed | File bytes reused | Process storage reads |
| --- | ---: | ---: | ---: | ---: |
| Ordinary byte scan | 185.34 s | 188.23 GB | 0 GB | 187.38 GB |
| Fresh checkpointed scan | 175.91 s | 188.23 GB | 0 GB | 150.02 GB |
| Interrupted scan | 91.49 s | 103.61 GB | 0 GB | 68.83 GB |
| Retry | 73.46 s | 85.15 GB | 103.08 GB | 72.58 GB |
| Completed receipt | 0.046 s | 0 GB | 188.23 GB | 0 GB |

The trials used the existing host page cache and measured the file
hash only. The fresh scans fetched different volumes from storage.

On a 7.91 GB member of a pinned snapshot from the retained release,
SIGKILL stopped the scan 504 MiB after a signed 2 GiB prefix. The retry
reused that prefix, hashed 5.76 GB in 6.56 s and matched the pinned SHA-256.
This was one file-level trial on the private rotational ZFS copy used for
the [freeze measurement](#retained-workshop-freeze-recovery).

#### Stage output verification measurements

Stage verification checks canonical JSON in line-aligned ranges. The
coordinator consumes the verified ranges in order and folds each into the
stage identity and file checksum while its pages are still likely to be
cached. The shared runner bounds the number of ranges in flight by its
worker window. Both reads count in verification progress, and the verifier
checks that the file generation stays stable throughout the operation.

A synthetic stage had 600,000 records and occupied 644 MB on NVMe. The table
uses medians of three runs. Cold trials requested eviction of the fixture from
the page cache. These times cover inventory and stage-output verification.

| Cache and workers | Previous time | Combined checksum and identity pass |
| --- | ---: | ---: |
| Warm, four workers | 2.049 s | 1.771 s |
| Cold, four workers | 2.359 s | 1.757 s |
| Cold, one worker | 4.092 s | 3.548 s |

For the four-worker cold trial, process reads fell from 1.96 GB to 1.31 GB.
Storage reads were 644 MB in both cases. The fixture fit in the page cache,
so the measured savings came from avoiding repeated processing of cached
bytes. The retained release results below cover NVMe. HDD stage-output
performance remains unmeasured. [#450](https://github.com/supernovae/model-lab/issues/450)

On the same 644 MB fixture, a separate SIGKILL trial stopped just after the
stage proof was durable. The first retry in a new process took 214 ms and
skipped both stage scans, accounting for 1.287 GB of reused verification
work. A full pass took a median of 1.757 s. With checkpointing enabled and
no existing proof, the median was 1.777 s. An explicit cold pass after the
stop took a median of 1.750 s and read the stage again. The signed proof
contained 464 bytes. The fixture measures stage and inventory verification.
See the [in-stage trial](#recovery-inside-a-canonical-stage) for recovery
before the whole stage receipt exists. [#485](https://github.com/supernovae/model-lab/issues/485)

##### Retained Workshop stage recovery

Four NVMe attempts on the same retained release used four workers and
the existing inventory proofs. Both verifiers authenticated the same
81.54 GB stage output. Each audit was stopped at the snapshot boundary.
The signed stage receipt covered both reads, and each retry reused
163.08 GB of stage verification.

| Stage attempt | Wall time | Process reads | Process storage reads |
| --- | ---: | ---: | ---: |
| Previous verifier | 234.5 s | 163.50 GB | 162.92 GB |
| Previous receipt-backed retry | 0.38 s | 55.0 MB | 8 KiB |
| Range-local verifier | 133.5 s | 163.50 GB | 79.46 GB |
| Range-local receipt-backed retry | 0.41 s | 53.9 MB | 24 KiB |

These are single trials under the host's existing cache conditions. This
revision could only resume at a completed stage boundary.

Three paired trials per size measured range-local hashing on two
synthetic ext4 NVMe files. Each trial used four workers and a 1.5 GiB
cgroup limit, including page cache, and requested file-local cache
eviction on the private fixture. Both implementations verified the
same stage, file digest and row count in every trial.

| Stage size | Wall time before / after | Process reads before / after | Storage reads before / after |
| --- | ---: | ---: | ---: |
| 537 MB | 1.02 / 0.86 s | 1.10 / 1.10 GB | 0.54 / 0.54 GB |
| 3.22 GB | 6.28 / 3.42 s | 6.48 / 6.48 GB | 6.44 / 3.23 GB |

The medians show the effect when the stage exceeds the cache available
to the verifier. Peak RSS of any individual test process stayed below
46 MiB. Published artifacts and manifest identities remain usable. On
upgrade, host-local release and source verification receipts refresh
under the updated verifier authority. Per-file SHA-256 receipts keep their
existing authority.

##### Recovery inside a canonical stage

For trusted stage outputs of at least 512 MiB, receipt-backed verification
saves both ordered SHA-256 states, the byte offset and the verified row
count in a signed cursor. It publishes the cursor at a verified range
boundary after another 512 MiB. A retry starts parsing and hashing at that
boundary and still checks the file digest, row count and canonical stage
identity. When interrupted, the uncommitted suffix includes any ranges
prefetched by workers.

With sufficient host capacity, the verifier reserves one configured worker
slot for the file digest while the coordinator computes the ordered row
digest. At most one file-hash block is in flight. Each block is 4 MiB plus
any record needed to finish its last line. The coordinator waits for both
digests before signing each cursor.

The cursor binds the verifier, expected output and exact file generation.
It stores at most 63 pending bytes per SHA-256 state in the private proof
directory. If the cursor or native digest state is unavailable, the
verifier can start at byte zero. An explicit cold audit always starts
there. Eligible Corpus receipts refresh once under the new authority.
Published files and their identities can be reused.

The retained 81.54 GB Workshop stage has 20,850,709 rows. An NVMe run
with an eight-worker limit injected a stop after sealing 25.78 GB and
6,582,320 rows. Each complete attempt checked the same SHA-256, row count
and stage identity. These isolated trials used the host's existing page
cache. The runner reported 471.1 CPU seconds before this change and
508.7 CPU seconds on the fresh checkpointed pass. Peak coordinator RSS
rose from 117 to 160 MiB.

| Canonical stage attempt | Wall time | Process reads | Storage reads |
| --- | ---: | ---: | ---: |
| Prior full pass | 83.04 s | 163.47 GB | 14.10 GB |
| Fresh with checkpoints | 75.54 s | 163.46 GB | 13.86 GB |
| Interrupted pass | 25.20 s | 52.25 GB | 3.49 GB |
| Retry from signed cursor | 51.61 s | 111.79 GB | 9.92 GB |

The retry skipped both reads of the sealed prefix, accounting for 51.56 GB
of reused verification work. Actual process reads include range
discovery and worker lookahead. [#485](https://github.com/supernovae/model-lab/issues/485)

##### Retained Workshop snapshot recovery

Two more attempts on the same release started with the inventory and
stage receipts and stopped when the span index began. The first
authenticated all 33 source snapshots and published their signed
receipts. The retry reused those receipts. Both include source
declaration and rights checks performed before span indexing.

| Source phase attempt | Wall time | Process reads | Process storage reads | Peak observed RSS |
| --- | ---: | ---: | ---: | ---: |
| First verification with receipt publication | 294.7 s | 164.98 GB | 123.33 GB | 12.63 GiB |
| Receipt-backed retry | 90.0 s | 37.50 GB | 0 GB | 10.88 GiB |

The retry used cached pages and still spent CPU and memory on source
manifest verification. The storage column covers reads attributed to the
audit process. The host's NVMe counter advanced 9.81 GB during the retry.
These single trials used four workers and the host's existing cache.
The snapshot identity and rights checks passed through to the same
boundary. Production row and lineage replay, interruption inside a
snapshot, freeze and export remain in the [recovery matrix](#recovery-acceptance-batches).

##### Source manifest reuse

The retained release's 33 snapshot manifests total 4.13 GB. The
largest is 993 MB. The receipt-backed comparison checks those same
snapshots and their source declarations and rights. It stops before
span indexing. Each revision first verifies the snapshots with a
private proof namespace seeded with the same per-file receipts.
The warm pass uses the snapshot receipts that revision just signed.

The new verifier decodes the primary manifest once when constructing
its signed proof binding. It independently rehashes the bound manifests
and checks file generations before returning. This detects an edit
during reuse even when the filesystem does not expose it through the
observed timestamps. For ordinary release verification, the decoded
acquisition details are dropped before moving to the next source.
The active source manifest still determines peak memory.

| Source check | Wall time before / after | Logical reads before / after | Peak RSS before / after |
| --- | ---: | ---: | ---: |
| Publish snapshot receipts | 129.69 / 58.31 s | 46.09 / 17.20 GB | 12.62 / 7.40 GiB |
| Reuse 33 snapshot receipts | 92.09 / 21.65 s | 37.45 / 8.56 GB | 10.87 / 4.05 GiB |

Both revisions verified the same snapshot identities, file inventories
and rights. These are single NVMe trials with the host's page cache in
place. The warm passes attributed zero storage reads to the process.
Logical reads on the warm path fell from 9.07 to 2.07 times the manifest
volume. Hosts refresh receipts for the changed verifier domains on
first use. Per-file SHA-256 receipts remain eligible for reuse.

#### Frozen document assignment verification

Build and release verification compare frozen assignments with the IDs and
splits that document validation already decoded. The streaming validator
checks the projected document batches as they arrive. The validator used
for reviewed releases checks the same fields in its existing document loop.
The assignment lookup validates its pinned digest, row order and count as
it builds the memory-mapped index. Extra assignments for documents outside
the release are permitted.

On NVMe, an isolated check of 150,000 shuffled document IDs used a 720 MB
document file and a 15.1 MB assignment file. Each time is the median of
three runs. The new path consumes previously decoded document IDs and
splits. The timings exclude the document validation common to both paths.

| Page cache | Previous check | Reused document rows | Storage reads before and after |
| --- | ---: | ---: | ---: |
| Warm | 1.386 s | 0.797 s | 0 MB in both |
| Cold | 1.430 s | 0.800 s | 735 MB to 15.1 MB |

Process reads fell from 751 MB to 15.1 MB in both trials. End-to-end release
time, peak memory and performance on slower storage remain to be measured.
[#450](https://github.com/supernovae/model-lab/issues/450)

#### Raw source replay measurements

During native build and release verification, row replay checks raw files
against the digest pinned by the verified snapshot. The streaming verifier
hashes bytes as it reads the cited records and completes the hash over any
unread tail. Rewinding for overlapping spans does not hash the same prefix
twice. The reviewed verifier uses the pinned digest in its JSONL cursor or
checks the in-memory bytes it already loaded. Snapshot verification and
the source, rights and document checks still run independently.

Keep each source snapshot immutable while verification runs. For JSONL
forward replay, the digest covers the bytes the verifier read, including
skipped rows and the unread tail. File identity, size and timestamps provide
an additional best-effort check. An equal-length in-place edit to bytes
already buffered can escape detection within one filesystem timestamp tick.
A successful replay therefore verifies the stream consumed during the run.
It cannot guarantee the contents of a mutable path at completion. Publish
revisions as separate snapshots and acquire a new lock before using them.

A synthetic NVMe run replayed 85,714 selected documents from a 120,000-row,
516 MB JSONL source against 423 MB of documents and 44 MB of spans. The
table shows medians of three trials, with cache eviction requested before
each cold trial. The timings cover the source replay phase.

| Page cache | Separate checksum pass | Checksum during replay | Storage reads |
| --- | ---: | ---: | ---: |
| Warm | 1.363 s | 1.362 s | 0 MB in both |
| Cold | 1.652 s | 1.421 s | 1.00 GB in both |

Process reads fell from 1.432 GB to 1.002 GB in both cache conditions.
Peak RSS across individual cold runs ranged from 46 to 52 MiB before and
48 to 49 MiB after. End-to-end release time and HDD behavior remain
unmeasured. The [file cursor below](#recovery-inside-a-raw-source)
adds recovery before a completed source receipt exists.
[#450](https://github.com/supernovae/model-lab/issues/450), [#485](https://github.com/supernovae/model-lab/issues/485)

#### Raw source replay recovery

In receipt-backed mode, the streaming LM verifier records a signed check
after replaying every document citing an eligible raw file of at least
64 MiB. The check binds the build identity, snapshot, source file,
documents, spans and rights evidence to their verified location and
filesystem generation. A retry at that location resolves the checked
row index and reuses matching source checks. The progress journal counts
the size of each skipped raw file as reused bytes. Reviewed and chat
releases verify source evidence as part of their indexed audit. An explicit
cold audit replays all source files.

On a synthetic NVMe fixture, one worker replayed 180,000 documents from
two 352 MB JSONL source files with 820 MB of document rows and 93 MB of
spans. In each of three trials, SIGKILL stopped the verifier after
the first source check was signed and committed. The retry replayed only
the second file. All trials requested cache eviction before timing.

| Source replay phase | Median wall time | Storage reads |
| --- | ---: | ---: |
| Fresh, receipt-backed mode | 2.857 s | 1.66 GB |
| Retry after SIGKILL | 1.520 s | 829 MB |
| Explicit cold check with both receipts present | 2.645 s | 1.66 GB |

The first receipt occupied 994 bytes. The isolated receipt-backed runs
included about 0.25 s to compute the verifier identity, which is shared
with other checks in the same operation. Index construction, snapshot
verification and end-to-end release recovery were outside this benchmark.
[#450](https://github.com/supernovae/model-lab/issues/450), [#485](https://github.com/supernovae/model-lab/issues/485)

On the retained Workshop pretraining release, SIGTERM stopped raw replay
after nine file proofs covering 34.90 GB and 9,352,871 document rows were
committed. The next audit reused all nine and replayed the remaining
84.20 GB and 11,517,049 rows before starting lineage. That retry took
229.68 s from raw replay entry to the lineage boundary, including
the source summary queries. Both attempts reused the existing row
indexes under their original verifier revision, `a1f04858`. The input
and scratch were on NVMe. These trials recovered completed files. Reads
by active workers at the stop were outside the committed-byte count.

##### Recovery inside a raw source

For eligible files of at least 512 MiB, receipt-backed raw replay reuses
a signed snapshot inventory hash for the exact file generation. It still
checks all required records and spans. An authenticated tail beyond
the last required row can be skipped. If there is no matching byte proof,
replay can checkpoint its running SHA-256 and still checks the final digest.

A signed cursor records how many replay rows passed and where the next
row starts in the checked document index. Replay commits at the next
safe seam after hashing or consuming another 512 MiB. The seam separates
ordered rows so a later overlapping span can rewind within the suffix.
Long rows and overlapping spans can extend the uncommitted interval.
Retry with the same owned scratch and sealed index. A changed input or
index generation starts the affected check again. An explicit cold check
reads and verifies the full source independently.

One NVMe trial used a 7.91 GB pinned JSONL member and 421,456 replay
rows from the retained Workshop release. The stop was injected after the
first eligible cursor at 2 GiB, covering 155,355 rows. Each completed run
verified the same inputs and row count. Logical reads include SQLite access.

| Raw replay attempt | Wall time | Process reads | Source prefix reused |
| --- | ---: | ---: | ---: |
| Prior full pass | 48.10 s | 7.98 GB | 0 GB |
| Fresh with verified byte proof | 46.29 s | 7.98 GB | 0 GB |
| Retry with verified byte proof | 39.55 s | 5.81 GB | 2.15 GB |
| Retry with resumable SHA-256 | 35.39 s | 5.81 GB | 2.15 GB |

The byte proof for the fresh run took 4.50 s in the separate snapshot
inventory phase. The source was read through its last row, so the
measurement shows prefix recovery. The initial baseline fetched 7.91 GB
from storage and the following replay runs used cached pages. These
single trials do not isolate fresh-pass throughput or differences
between the two retry paths. [#485](https://github.com/supernovae/model-lab/issues/485)

#### Lineage and LM stage range recovery

With owned scratch and receipt-backed verification, the streaming LM
verifier seals each checked lineage or stage-output range. Each checkpoint
holds eight bytes per verified row for its document-index ordinal.
The checkpoint binds the input range, the payload digest declared in the
manifest, its filesystem generation, and the exact generation of the
signed document index. Rebuilding the index invalidates its ordinals.

On retry, the verifier checks cached range digests and merges cached and
fresh ordinals into the same coverage bitmap. The final check still rejects
duplicate, missing, or out-of-range IDs across the entire phase. Corrupt or
unfinished range payloads are rebuilt from the original file. Retrying with
the same scratch directory preserves completed ranges, and a successful row
audit removes the temporary coverage data. An independent cold audit
validates the original rows. A range normally covers 64 MiB plus any
record crossing its boundary. At interruption, only uncommitted or
damaged ranges need to repeat.

The retained Workshop release supplied 27.07 GB of lineage. The older
verifier checked it in 43.99 s during the raw-replay retry above.
An isolated production lineage trial used the same sealed document
index and eight workers. A fault after 64 new range results interrupted
the verifier in 8.21 s. Worker lookahead had sealed 71 ranges covering
4.76 GB by the time the attempt exited.

| Lineage retry | Time | Payload bytes reused | Payload bytes checked | Logical reads |
| --- | ---: | ---: | ---: | ---: |
| After the interrupted attempt | 37.01 s | 4.76 GB | 22.31 GB | 28.49 GB |
| With all 404 ranges available | 2.52 s | 27.07 GB | 0 GB | 337 MB |

Both retries produced the same coverage digest for 20,869,920 rows.
The complete range payloads occupied 167 MB. On a separate 3.22 GB
production prefix, a fresh lineage pass took 5.65 s without range
publication and 6.17 s with it. Both passes produced the same
coverage digest. These are single NVMe trials with the host's page
cache in place. The LM stage and view measurements follow below.

#### LM stage and view recovery

The streaming LM verifier finds row-aligned offsets in each view payload
and its lineage file. With owned scratch, it commits each member's
boundary scan at 256 MiB byte windows. A retry checks the journal and
continues at the last verified offset. Each complete offset table binds
the member digest, its filesystem generation, the line stride and the
verifier. A generation change in one member clears that member's scan
history. The other member can reuse its offsets.

Coverage checkpoints bind both members and the document index. A retry
replays unfinished or damaged ranges and rebuilds the coverage bitmap
across all splits. The final check still rejects duplicate records,
missing selected documents and split or lineage mismatches. The cold
path scans the original files and runs the same checks. Successful
row verification clears the boundary and coverage checkpoints.

The retained Workshop release contains an 81.54 GB LM stage with
20,850,709 selected rows. In an isolated NVMe trial using the sealed
document index and eight workers, an injected fault left 263 stage
ranges covering 17.66 GB. The retry reused those ranges and checked
63.88 GB in 36.52 s. With all 1,215 ranges sealed, a second retry
verified coverage in 3.97 s and read 526 MB logically. The complete
range payloads occupied 167 MB. Both retries reproduced the coverage
digest of the ordinary LM view check on the same input.

For the 81.58 GB of paired view files in that release, the baseline
check took 112.60 s and read 170.64 GB logically. Boundary discovery
accounted for 65.94 s and 81.58 GB of those reads. After an injected
stop during boundary discovery, the checkpointed scan skipped a sealed
16 GiB prefix. A second stop during train coverage left 91 sealed ranges.
Finishing the audit took 45.72 s. It reused 81.50 GB of boundary scans
and 17.86 GB of checked coverage ranges. With all 418 ranges sealed, a
repeat took 3.27 s and read 336 MB logically. Both completed runs
matched the baseline coverage digest for all 20,850,709 rows. These
single NVMe trials used the existing host page cache and a sealed
document index. They measure the recovery phases in isolation from
release freeze and export.

#### Raw replay from checked index facts

The streaming verifier checks source attribution, file rights, span
identity and source locators while building the row indexes. Raw replay
uses those facts and streams the pinned source bytes, including bytes
outside selected ranges. It compares the cited byte ranges or row text
and replays the declared structure cleaning where applicable. The
raw-replay phase no longer seeks back into the release's document and
span files. A matching retry receipt still binds their generations.

Three paired one-worker audits used the same 100,002-document synthetic
Markdown release on NVMe. Input-cache eviction was requested before each
full audit. Earlier phases read the files before raw replay, so the
replay-phase read counters mainly measure userspace I/O from cache.
Both revisions returned the same release ID.

| Measure | #673 | Raw replay from checked index facts |
| --- | ---: | ---: |
| Raw replay elapsed | 1.116 s | 0.272 s |
| Raw replay logical reads | 739.5 MB | 476.6 MB |
| Full cold audit elapsed | 5.962 s | 5.836 s |
| Full cold audit logical reads | 2.60 GB | 2.35 GB |
| Full cold audit storage reads | 633.5 MB | 633.5 MB |
| Full cold audit storage writes | 94.33 MB | 95.79 MB |
| Peak allocated space for sampled named scratch | 80.29 MB | 81.75 MB |
| Peak process RSS | 180 MiB | 177 MiB |

The full audit still hashes release members and reads them to construct the
row indexes. Production-sized and slower-storage audits remain open.
[#450](https://github.com/supernovae/model-lab/issues/450)

#### Shared LM view measurements

Two synthetic native builds from different projects each rendered 24.23 MB
of identical LM views across 24,002 documents. Three paired one-worker NVMe
trials compared full cold freeze with inline and shared views. The view
digests matched in every trial.

| Operation or output | Inline views | Shared views |
| --- | ---: | ---: |
| First freeze | 1.574 s | 1.579 s |
| Second freeze | 1.563 s | 1.596 s |
| Second freeze storage reads | 176.12 MB | 200.36 MB |
| LM view bytes retained across both releases | 48.46 MB | 24.23 MB |

The extra second-freeze read authenticated the existing shared files.
Storage writes during both full freezes were about 21.18 MB per release
for either placement. These measurements include verification and exclude
the earlier build and repeated rendering.

An isolated placement benchmark on the same NVMe used three actual JSONL
files totaling 256 MiB, with the staged files already verified and synced.
Median inline placement took 1.32 ms. The first shared placement took
5.76 ms. Authenticating the cold retained files took 294 ms and fetched
256 MiB from storage. Warm placement with existing receipts took 13.0 ms
with no storage reads. Shared placement wrote metadata and moved or
discarded the staged view files. Production-sized freeze and slower
storage remain to be measured. [#567](https://github.com/supernovae/model-lab/issues/567)

#### Shared payload placement receipts

Three paired NVMe trials measured placement of already verified LM views.
The train view held seven eighths of the bytes. Each of the
other files was below the 64 MiB placement-receipt threshold.
Input-cache eviction was requested before the first reuse. Both
implementations retained exactly one file for each digest.

| View bytes | First placement before / after | First reuse before / after | First-reuse storage reads before / after |
| ---: | ---: | ---: | ---: |
| 256 MiB | 4.74 / 7.15 ms | 288.24 / 44.89 ms | 256 / 32 MiB |
| 512 MiB | 4.74 / 7.41 ms | 476.53 / 78.96 ms | 512 / 64 MiB |

First placement wrote a small signed record for the moved train file.
An unchanged generation matched that receipt at first reuse. Both
versions used receipts on later warm reuse and fetched no payload
bytes from storage in those trials.

The full NVMe verification and freeze comparison used two native
72,002-document builds with 72.71 MB of identical LM views. Across
three paired trials, median second freeze read 601.16 MB before and
528.45 MB after. Median time moved from 5.049 s to 5.001 s. First freeze
was near 5.0 s on both revisions. The timing includes byte verification
of the second build. Production-sized and slower-storage freezes remain
to be measured.

#### Source-ordered replay index measurements

The checked document index stores narrow replay facts in source file and
position order. A binary document ID breaks ties. The storage order lets
raw replay scan a file's facts without following a secondary index into
document rows. The `raw_replay_order` phase sorts temporary facts on disk
after duplicate validation has released its evidence. The sorted table
seals with the document index. A stop before that seal can repeat the
document pass and sort. A verified retry reuses the sorted table.

The isolated NVMe comparison generated 16 source files' worth of facts
with source positions permuted across document rows. A third of the
facts included a structure digest. Each size had three paired trials
with identical ordered replay evidence. Cache eviction was requested
before each cold index scan. The warm scan followed immediately.

| Facts | Cold scan before / after | Warm scan before / after | Cold storage reads before / after |
| ---: | ---: | ---: | ---: |
| 100,000 | 0.535 / 0.071 s | 0.135 / 0.069 s | 37.36 / 12.51 MB |
| 1,000,000 | 2.592 / 0.711 s | 1.500 / 0.682 s | 373.81 / 128.27 MB |

At one million facts, logical scan reads dropped from 4.18 GB to 128.26 MB.
Index construction took 3.143 s before and 3.970 s after. The sealed index
shrank from 448.27 MB to 418.95 MB. Sampled peak allocated scratch,
including open SQLite sort files, grew from 464.93 MB to 585.26 MB.
An immediately repeated scan of the 100,000-fact index on rotational ZFS
took 0.199 s before and 0.071 s after. Those ZFS trials measure cached
scans on that filesystem.

Three paired full cold audits on the same 100,002-document NVMe Markdown
release took 5.816 s before and 5.831 s after. Replay alone took
0.270 s before and 0.200 s after, with logical reads falling from
476.56 MB to 93.74 MB. The complete audit's logical reads fell from
2.35 GB to 1.96 GB. Storage reads stayed at 633.5 MB and writes rose
from 95.79 MB to 102.19 MB. Sampled peak allocated space for named
scratch fell from 81.75 MB to 78.00 MB. Peak RSS rose from about 176 MiB
to 190 MiB. Both revisions verified the same release ID. Production-size
and media-cold rotational audits remain open.
[#450](https://github.com/supernovae/model-lab/issues/450)

#### Reviewed release range index measurements

Three paired one-worker trials audited the same two synthetic file-admitted,
frozen-split Markdown releases on NVMe. Cold trials requested input-cache
eviction. Warm trials immediately repeated full verification from bytes.
Each revision verified the same release ID. Scratch columns are sampled
peak allocated bytes for named files.

| Reviewed release | Cold audit before / after | Warm byte audit before / after | Named scratch before / after |
| --- | ---: | ---: | ---: |
| 25,000 documents, 160 MB of release members | 6.713 / 4.592 s | 6.721 / 4.521 s | 378.47 / 25.74 MB |
| 10,000 wider documents, 277 MB of release members | 6.688 / 5.201 s | 6.425 / 5.072 s | 272.19 / 8.18 MB |

For 25,000 documents, logical process reads fell from 2.35 GB to 788 MB
and storage writes fell from 436 MB to 25.8 MB. For wider documents,
logical reads fell from 2.31 GB to 1.16 GB and storage writes fell from
370 MB to 8.26 MB. Cold storage reads stayed near 184 MB and 357 MB
respectively. Median peak RSS across cold trials was about 88 MiB before
and 87 MiB after for the 25,000-document release, and 83 MiB before and
79 MiB after for the wider release.

With the 25,000-document release and snapshots on NVMe and scratch on
rotational ZFS, three paired cold-input trials took a median 7.441 s
before and 4.922 s after. This measures slower scratch with NVMe inputs.

The indexed verifier still reads full evidence where the check requires
it, including cited text and generated payloads. Raw replay retains
its existing per-adapter reads. [#450](https://github.com/supernovae/model-lab/issues/450)

#### Reviewed audit recovery measurements

A second recipe-shaped synthetic release had 125,077 documents and used
the verifier for reviewed admission, fractional selection and chat.
The fixture enabled the chat view and contained source documents. The
connected test also exercises chat records and their lineage. In each
restart trial, `SIGTERM` stopped the audit when its journal entered raw
replay. The retry used the same owned scratch and proof store.

| NVMe measurement | Before | With signed row indexes |
| --- | ---: | ---: |
| Independent cold audit | 23.18 s | 22.83 s |
| Cold storage reads | 927.21 MB | 927.21 MB |
| Cold sampled combined scratch | 150.66 MB | 150.68 MB |
| Cold peak individual RSS | 169 MiB | 160 MiB |
| Warm retry after interruption | 23.07 s | 20.89 s |
| Warm retry logical reads | 4.46 GB | 3.73 GB |
| Warm retry sampled combined scratch | 254.23 MB | 150.67 MB |

The retry reopened 103.78 MB of signed indexes. The old run kept abandoned
disposable scratch after termination. The current run removed its abandoned
private workspace and retained the two sealed indexes until verification
completed. The 200 ms sampler observed a 9.64 MB unlinked-file peak in
each cold and restart case, at a different point from the combined peak.
Signed full-release reuse took about 0.37 s.

The same release and inputs were copied onto rotational ZFS. Direct writes
placed 926.89 MB of logical fixture bytes before the audit pair. The three
drives' read counters increased by 139.47 MB over independent replay and
receipt reuse. Independent replay took 27.66 s, with 63.29 MB of sampled
combined allocation. Receipt reuse took 0.37 s. The replay and retry
trials each produced the same release ID and audit digest. These times
are single fixture observations. The historical 6.7-million-document
incident retains its original reported measurements.

New verifier code refreshes old host-local verification receipts when
reopened. Release manifests and payload formats stay compatible.

#### Describe link planning recovery measurements

When measurement caching is enabled, `describe` stores the row count
and one offset per 4,096 physical lines for each nonempty view's link file.
The checkpoint binds the file generation, stride and implementation.
An interrupted scan can reuse completed link files. The in-flight file
repeats.

A synthetic NVMe fixture had 3 million LM rows across two splits, with
294 MB of links and 222 MB of payloads. The table shows medians of three
trials with requested cache eviction. Times cover view planning and
exclude release verification, lineage index construction and view
measurement. Every run produced the same plan.

| Planning attempt | Previous time | With link checkpoints | Storage reads before and after |
| --- | ---: | ---: | ---: |
| Fresh | 0.455 s | 0.446 s | 516 MB in both |
| Repeat with prior checkpoints | 0.283 s | 0.002 s | 294 MB to 512 KiB |
| Retry after SIGKILL following the first link checkpoint | | 0.213 s | 273 MB on retry |

Each killed run committed the 243 MB train link file. The retry replayed
the validation link file and the payload counts. Production-scale and
slower-storage results remain open.
[#450](https://github.com/supernovae/model-lab/issues/450), [#485](https://github.com/supernovae/model-lab/issues/485)

#### Describe lineage index recovery measurements

Persistent measurement caches checkpoint each line-aligned lineage
range as a compact array of hashes, offsets and lengths. A retry checks
the range receipts and scans missing or damaged ranges. The assembly
maps one range at a time into the arrays for the final stable sort.
Ranges are removed after the sorted lookup is durably published.
An interruption during the final sort can still repeat that sort, and the
sort still needs memory proportional to the number of indexed records.

One worker indexed 2.4 million rows (1.11 GB) on a synthetic NVMe
fixture. The table reports medians of three runs with an eviction
request before each attempt. All completed index files matched byte for byte.

| Index build | Wall time | Storage reads | Peak verifier RSS |
| --- | ---: | ---: | ---: |
| Previous fresh build | 2.434 s | 1.11 GB | 170 MiB |
| Fresh with checkpoints | 2.591 s | 1.11 GB | 141 MiB |
| Retry after SIGKILL | 1.452 s | 572 MB | 133 MiB |

Each interrupted run reused eight verified ranges totaling 537 MB of
lineage input. Fresh writes rose from 48 MB to 96 MB while the range
files and sorted index overlapped. A completed-index retry took about
1 ms and read no lineage payload. One three-worker fresh comparison
took 1.172 s before and 1.242 s with checkpoints. These timings
cover index construction. Production-scale and slower-storage results
remain open. [#450](https://github.com/supernovae/model-lab/issues/450), [#485](https://github.com/supernovae/model-lab/issues/485)

#### Native admission coverage measurements

The disk builder records file numbers and source row ordinals in the
narrow index when a file has reviewed row-level admission. The
`checking_admissions` phase checks exact coverage using those rows once
the index is verified. A file-level review requires no row scan. The
index key binds the ordered reviewed file list and the prepared shard
receipts. The updated producer key causes older in-progress native build
checkpoints to rebuild on first use.

One worker indexed 150,000 synthetic normalized documents (798 MB),
including 100,000 reviewed rows, on NVMe. The table shows median times
over three runs. Cold coverage trials requested eviction of the index
files before checking.

| Phase | Previous time | Narrow admission evidence | Storage reads before and after |
| --- | ---: | ---: | ---: |
| Index construction | 2.957 s | 3.009 s | 814 MB in both |
| Warm coverage | 1.081 s | 0.346 s | 0 MB in both |
| Cold coverage | 1.219 s | 0.404 s | 961 MB to 1.18 MB |

The narrow index grew by 1.16 MB. The separate document index matched
byte for byte. These timings cover indexing and the coverage check.
This fixture used the prior document index layout. Build-wide restart
cost and slower-storage performance remain open.
[#450](https://github.com/supernovae/model-lab/issues/450), [#485](https://github.com/supernovae/model-lab/issues/485)

#### Native index and payload read measurements

The synthetic NVMe fixture contained 144,000 documents in 24 prepared
shards, totaling 700 MB with their spans. Three trials per condition
compared index construction and the ordered payload read used by view
emission. Cold trials requested eviction of the relevant inputs. Every
condition emitted the same ordered payloads and decisions.

| Operation | Previous time | References and index checkpoints |
| --- | ---: | ---: |
| Fresh index construction | 2.724 s | 2.641 s |
| Index retry after SIGKILL following six committed groups | | 1.578 s |
| Cold ordered span and document reads | 1.669 s | 1.531 s |
| Warm ordered span and document reads | 0.799 s | 0.767 s |

The index shrank from 833 MB to 113 MB. The group files occupied 86 MB
while they overlapped the new index, and fresh index writes fell from
857 MB to 223 MB. Each retry reused groups covering 350 MB of prepared
input. Cold ordered reads fetched 809 MB before and 767 MB after.
The buffered sequential cache assist was eligible for this fixture.
An initial batch-only reference reader took 5.588 s for the same cold
ordered reads.

A separate 1.70 GB fixture with 96,000 rows exceeded the cache budget.
In one paired run, index construction including the final receipt took
4.979 s before and 2.557 s with references. The index shrank from 1.83 GB
to 74 MB. Cold ordered reads took 2.390 s before and 3.275 s with
references. Warm ordered reads took 1.216 s before and 1.149 s after.
The sum of index and cold-read times fell from 7.369 s to 5.832 s.
These were separate timed phases with byte-identical ordered payloads.
Production-scale restart and slower storage remain open.
[#450](https://github.com/supernovae/model-lab/issues/450), [#485](https://github.com/supernovae/model-lab/issues/485)

#### Native build census measurements

The census uses the measured training origins to skip replay when there are
no generated training records. For mixed releases it uses the existing
lineage lookup for held-out rows and scans training lineage in file order.
SQLite holds only unique selected IDs, so there is no second copy of the
lineage payload. The held-out overlap and generated-record rules stay the same.

One-worker synthetic trials on NVMe used cold file pages. The 608 MB native
fixture included 304,000 lineage rows and LM view rows. The mixed fixture
included 92,000 rows and was measured with disposable scratch on both runs.
The measurements cover the census after view emission and exclude final
manifest hashing. Logical reads and device I/O are Linux process
counters. Report digests matched for every run of each fixture.

| Census run | Wall time | Logical reads | Device reads | Device writes | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native, prior implementation | 11.209 s | 6.78 GB | 601 MB | 495 MB | 205 MiB |
| Native, new with checkpointing | 6.975 s | 1.24 GB | 609 MB | 76 MB | 207 MiB |
| Native, retry after SIGKILL following one view range | 5.178 s | 488 MB | 487 MB | 50 MB | 206 MiB |
| Native, retry with all measurement ranges and no final census receipt | 0.482 s | 65 MB | 65 MB | 4 KiB | 197 MiB |
| Mixed, prior implementation | 3.636 s | 1.46 GB | 173 MB | 149 MB | 113 MiB |
| Mixed, new with disposable scratch | 2.755 s | 782 MB | 184 MB | 8.8 MB | 115 MiB |

The native SIGKILL retry reused one of seven view ranges, the assembled
lineage lookup, and every view link and line-count result. The completed
measurement cache held about 70 MB before publication cleanup.
A connected build fixture covers reuse of the finished census after a
publication stop. Larger mixed releases, production NVMe and slower storage
remain unmeasured.

#### Native build manifest measurements

An NVMe fixture rendered 70,000 documents and spans into 1.49 GB of
inventory files. The renderer ran without the census so the measurements
cover view emission, recovery and manifest creation. Three runs per
implementation used the same prepared input. Each ran through manifest
creation, stopped with SIGKILL before publication, and retried with cold
staged file pages. Every build manifest matched byte for byte. The append
journal held about 17 kB in both implementations.

| Run | Prior median manifest time | Inline checksum median | Prior total logical reads | Inline checksum total logical reads |
| --- | ---: | ---: | ---: | ---: |
| Fresh emission and manifest | 653 ms | 3.3 ms | 2.41 GB | 468 MB |
| Retry through publication | 646 ms | 3.8 ms | 3.89 GB | 1.95 GB |

Device reads were about 465 MB for fresh emission and 1.49 GB for a retry
with either implementation. The older extra reads came from the page cache
on this fixture. Whole-phase wall times varied with host load. Larger
working sets and slower storage remain unmeasured.

#### Native finalization recovery measurements

The fault trials exercise the shared renderer through native publication
from ordered fixture inputs. They exclude acquisition, normalization,
indexing, deduplication and the descriptive census. The 80,000-document
fixture produced 1.316 GB of inventory files. A synthetic 400,000-member
duplicate report and 40,000 rejection rows exercised the ancillary output
paths. A partial-view SIGKILL followed 41,022 committed documents and a
178.12 MB stage prefix. A separate SIGKILL stopped after sync, just before
the publication rename. Output file digests, manifest bytes and the framed
stage identity matched across fresh and recovered builds.

| Retry point and scratch | Wall time, prior → current | Logical reads | Logical writes | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Partial views, NVMe ext4 | 3.928 → 3.924 s | 1.247 → 0.885 GB | 691 → 691 MB | 119 → 67 MiB |
| Partial views, rotational ZFS | 4.662 → 4.505 s | 1.247 → 0.885 GB | 691 → 691 MB | 118 → 69 MiB |
| Pre-rename, NVMe ext4 | 0.976 → 0.006 s | 1.81 GB → 11.8 kB | 105.52 MB → 0.93 kB | 119 → 53 MiB |
| Pre-rename, rotational ZFS | 1.249 → 0.034 s | 1.81 GB → 11.6 kB | 105.52 MB → 0.93 kB | 117 → 53 MiB |

The partial retry still verifies all committed view bytes. It saves
178.12 MB of stage rereads and 184.19 MB of repeated report reads. The
pre-rename retry uses the signed ready receipt. Its remaining reads and
writes come from metadata, proof, and progress bookkeeping. Filesystem
caches served nearly all reads in these paired trials.

With only the staged file pages evicted on NVMe, pre-rename retry fell from
1.628 to 0.006 s and device reads fell from 1.210 GB to zero. This was a
receipt-backed retry with cold file pages. The explicit cold verification
option still verifies contents.

Across the uninterrupted builds and stops at rename, the 80,000-document
fixture took 6.80–7.06 s before and 6.76–7.16 s after on NVMe, and
8.25–8.66 s before and 8.45–8.58 s after on ZFS. Fresh logical reads fell
from 645.41 to 461.22 MB. A 4,000-document NVMe control produced a
23.88 MB build in 0.259 → 0.264 s. These were individual paired observations.
Full production and media-cold ZFS results remain unmeasured.

#### Completed-preparation input reuse measurements

A synthetic NVMe fixture used one reviewed source with 150,000 rows,
147 MB of source data and a 20 MB admission manifest. The first run
materialized admission and rendered the source in 16.273 s, reading
168 MB and writing 465 MB at the device. A second checkout changed
the downstream build module's digest. It reused both authenticated
input phases in 0.029 s and reported zero source bytes rendered and
zero device bytes read or written in those phases. The stage identity,
decisions and all prepared output digests matched.

Each elapsed measurement is a single run. The timing excludes acquisition,
split work, final build processing and publication. Production-scale and
slower-storage evidence is still open.

#### Completed-preparation row phase measurements

One cold NVMe run per case used 150,000 distinct documents and 401 MB of
prepared input, with an external assignment file and frozen family records.
Timing includes the six row phases and signed links into the build journal.
Admission, source rendering, view emission and final publication are outside
the measured phase. The changed digests simulate edits to the view producer
or duplicate resolver.

| Run | Elapsed | Device reads | Device writes |
| --- | ---: | ---: | ---: |
| Fresh with build-wide keys | 8.179 s | 458 MB | 421 MB |
| Fresh with scoped row phases | 8.125 s | 458 MB | 421 MB |
| Changed view producer with build-wide keys | 9.629 s | 458 MB | 421 MB |
| Changed view producer with scoped row phases | 0.528 s | 0 MB | 139 kB |
| Changed resolver with scoped row phases | 2.384 s | 128 MB | 44 MB |

The view edit reused all six phases. The resolver edit reused four and
rebuilt the decisions and final family inventory. Reference, duplicate-key,
decision and family inventory digests matched. This fixture had no duplicate
groups. Dense duplicate workloads, production memory and slower storage
remain unmeasured for this reuse comparison.

#### Completed-preparation view recovery measurements

An 80,000-document NVMe fixture emitted 657 MB of inventory files. Three
fresh and three interrupted runs per implementation measured the renderer
through publication from prebuilt references. The injected SIGKILL followed
25,000 rendered documents. It followed a committed boundary with the new
writer. All manifest bytes matched with the fixture build identity held fixed.
These timings exclude source rendering, sorting, deduplication, and copying
reviewed control inputs.

| Run | Median wall time | Documents rendered | Logical reads | Device reads | Device writes | Median peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior, fresh | 4.505 s | 80,000 | 902 MB | 248 MB | 658 MB | 78 MiB |
| Prefix checkpoints, fresh | 4.582 s | 80,000 | 245 MB | 248 MB | 658 MB | 78 MiB |
| Prior, retry | 4.440 s | 80,000 | 902 MB | 248 MB | 658 MB | 78 MiB |
| Prefix checkpoints, retry | 3.371 s | 55,000 | 426 MB | 376 MB | 448 MB | 76 MiB |

The retry reads the written prefix from storage and writes 209 MB less.
An earlier checkpoint prototype hashed each byte twice and took 4.940 s
fresh. The retained checkpoint checksum now doubles as the manifest checksum
at the final boundary. On a separate stop immediately after rename,
the retry recorded completion in 76 ms, read 8 KiB from storage, and rendered
zero documents. Production and slower-storage timings remain open.

#### Completed-preparation control copy recovery

The trials combine the retained 4.88 GB Workshop family inventory with
synthetic admission and assignment files for 4.926 GB of controls in all.
They time control staging, append checkpoint recovery, manifest writing and
publication with a short fixture view. Acquisition, review, source renders
and the row phases are outside the timed interval. The hard stop followed
all three control copies and the first 2,000 view rows. The manifest bytes
and all expected control digests matched across trials.

| Retry with intact controls | Wall time, prior → current | Logical reads | Logical writes |
| --- | ---: | ---: | ---: |
| NVMe ext4 | 4.049 → 0.050 s | 9.896 GB → 1.12 MB | 4.906 GB → 0.28 MB |
| Rotational ZFS | 9.360 → 0.217 s | 9.896 GB → 1.12 MB | 4.906 GB → 0.28 MB |

That revision transferred zero control bytes on a retry at this boundary.
A separate NVMe retry after a same-size edit replaced only the 22.29 MB
admission copy. It took
0.080 s, read 45.93 MB and wrote 22.58 MB, including view recovery. Fresh
ext4 used kernel copies. The paired 4.926 GB build took 3.987 → 3.808 s
and read 9.916 → 9.852 GB. A 1.96 MB control fixture on ext4 took
0.075 → 0.074 s from staging through publication.

A second NVMe hard stop interrupted the family copy at 2 GiB. The retry
in that revision reused admission, removed the private transfer, and
copied the 4.88 GB family file from the beginning. It also staged the
assignments for the first time. That retry took 4.018 s and matched the
same manifest digest.

The current ZFS path used reflinks. In two alternating fresh pairs with the
same pinned source pre-read, elapsed time was 4.06–4.46 s before and
3.76–4.12 s after.
Logical reads fell from 9.916 to 4.927 GB, and neither arm recorded device
reads. A separate fresh pair with unequal cache residency took
5.212 → 9.258 s and read 0.263 → 1.862 GB from storage. Retry peak RSS
was about 68–69 MiB before and 80 MiB after on these fixtures. End-to-end
production and matched cold-media trials remain open.

##### Interrupted large control transfers

On the same filesystem, controls larger than 512 MiB first try a private
copy-on-write clone. When cloning is unavailable, the shared inventory
writer copies and hashes 512 MiB windows in place. It reuses the exact
signed prefix on retry and verifies changed committed bytes before
resuming. A complete private transfer can supply the staged control
without copying it again. Recovery of the private hardlink also removes
the staging alias before the control is added to the manifest.

The paired retries used the same 4.926 GB control fixture, with a hard
stop at 2 GiB of the family transfer. The new stop followed a durable
signed window. The prior stop interrupted the copy before its final
sync. Both retries reused the admission file and staged
the assignments. All completed builds had identical manifests and
control digests. Timings include control staging and publication of the
fixture view.

| Destination | Retry wall time, prior → resumable | Logical reads | Logical writes |
| --- | ---: | ---: | ---: |
| NVMe ext4 | 4.860 → 3.196 s | 9.808 → 2.778 GB | 4.904 → 2.756 GB |

Including time before the stop, the NVMe pair took 5.335 → 5.494 s. Most
reads in these trials used host caches. Two fresh NVMe pairs took
3.923–4.973 → 3.697–5.293 s. The checkpointed copy read 4.97 GB instead
of 9.85 GB by hashing each window while writing.

The cross-filesystem prototype moved the same NVMe source to rotational
ZFS. A 2 GiB stop cut retry reads from 9.788 to 2.759 GB and retry time
from 17.024 to 11.888 s. Including time before the stop, the pair took
17.561 → 20.789 s. Fresh copies were 15.401 → 20.567 s with 512 MiB
windows and 18.518 → 22.496 s with 2 GiB windows. The final path keeps the
ordinary copier for cross-filesystem transfers. Its fresh repeat took
18.947 s and matched the prior logical reads and writes. The same-filesystem
ZFS control still cloned all three files and read 4.927 GB logically in
both revisions. Its source-pre-read pair took 4.074 → 8.334 s with
0 → 1.773 GB read from storage. Matched media-cold and end-to-end
production build trials remain open.

#### Native dedup recovery measurements

Three single-process cold trials per case on NVMe used 400,000 documents
and a 221 MB index per fixture. Both fixtures used the chain resolver and
two duplicate methods, with 8,000 groups in the sparse fixture and 320,000
in the dense fixture. An early SIGKILL followed two committed windows.
The late dense SIGKILL followed all nine windows and preceded
representative compression. The timings include opening the decisions
database and running dedup. They exclude input-index and final stage receipt
verification. All group report and ordered decision digests matched within
each fixture.

| Run | Median wall time | Logical reads | Device reads | Device writes |
| --- | ---: | ---: | ---: | ---: |
| Sparse, prior full pass | 0.846 s | 419 MB | 153 MB | 119 MB |
| Sparse, fresh with checkpoints | 0.929 s | 471 MB | 153 MB | 119 MB |
| Sparse, early retry | 0.836 s | 439 MB | 137 MB | 119 MB |
| Dense, prior full pass | 4.189 s | 579 MB | 153 MB | 227 MB |
| Dense, fresh with checkpoints | 4.512 s | 634 MB | 153 MB | 232 MB |
| Dense, early retry | 4.051 s | 658 MB | 165 MB | 204 MB |
| Dense, late retry | 2.518 s | 727 MB | 199 MB | 116 MB |

The dense link journal used 5.12 MB beyond the report that becomes the final
audit input. Median peak RSS in the dense runs stayed near 196 MiB. The
logical read overhead includes bounded index look-ahead and prefix
verification. The late retry still replays links and recomputes final
decisions. Production-scale, slower-storage and ranked resolver performance
remain unmeasured.

#### Native chain decision recovery measurements

Three cold trials per case reused the 400,000-document NVMe fixtures above.
In the dense fixture, one stop followed two decision windows covering
200,000 documents, and another followed the last decision receipt.
The comparison phase excludes the final stage receipt and view emission.
All group and ordered decision digests matched.

| Dense fixture | Median wall time | Logical reads | Device reads | Device writes | Median peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh with group checkpoints | 4.522 s | 634 MB | 153 MB | 232 MB | 196 MiB |
| Fresh with chain decision checkpoints | 4.539 s | 620 MB | 153 MB | 234 MB | 125 MiB |
| Retry from the last group checkpoint | 2.456 s | 727 MB | 199 MB | 116 MB | 196 MiB |
| Retry from two decision windows | 2.366 s | 703 MB | 200 MB | 117 MB | 125 MiB |
| Retry from the complete decision log | 0.779 s | 265 MB | 195 MB | 116 MB | 121 MiB |

The dense decision log held 1.44 MB for 160,000 changed decisions. The
fresh sparse median went from 0.918 s to 0.849 s, and its log held 36 kB.
The reason pass streams its query rows and holds only the updates and
checkpoint records for the current window. A complete log skips group-link
replay and representative compression on retry.

#### Native chain compression measurements

The 400,000-document NVMe comparison used the sparse and dense pair
fixtures above and a third fixture with 6,250 chains of 64 documents.
Its descending insertion order made SQL pointer jumping take six
update passes plus a final detection scan. Each measurement is from
one cold run of the native dedup phase, including the disposable
decisions database. Final stage receipt verification is outside the
timing. The ordered decisions and group report matched in each fixture.

| Run | Elapsed | Logical reads | Device reads | Device writes |
| --- | ---: | ---: | ---: | ---: |
| Sparse pairs, prior fresh | 1.055 s | 388 MB | 153 MB | 119 MB |
| Sparse pairs, checkpointed fresh | 1.064 s | 388 MB | 153 MB | 119 MB |
| Dense pairs, prior fresh | 4.900 s | 620 MB | 153 MB | 234 MB |
| Dense pairs, checkpointed fresh | 4.901 s | 620 MB | 153 MB | 234 MB |
| Deep chains, prior fresh | 7.871 s | 1.64 GB | 153 MB | 266 MB |
| Deep chains, checkpointed fresh | 5.845 s | 683 MB | 153 MB | 269 MB |
| Deep chains, prior retry after compression | 5.262 s | 1.78 GB | 226 MB | 123 MB |
| Deep chains, retry after 100,000 committed ordinals | 3.185 s | 806 MB | 226 MB | 125 MB |
| Deep chains, checkpointed retry after compression | 2.760 s | 693 MB | 229 MB | 120 MB |

The deep-chain run recorded 387,500 changed final representatives in
3.10 MB. A stop after the first committed window left three windows
to resolve. A stop after the final compression receipt skipped root
resolution on retry. Group link replay and initial construction of the
disposable database still ran. Peak RSS on the fresh deep-chain runs
rounded to 134 MiB for both implementations. Production scale and slower
storage remain open.

#### Native ranked reduction measurements

One cold NVMe run per case reused the three 400,000-document fixtures
above with the ranked resolver. The timings include opening the temporary
decision database and deduplication. Final stage hashing and view emission
are outside the interval. Ordered decision and group report digests matched.

| Run | Elapsed | Logical reads | Peak RSS |
| --- | ---: | ---: | ---: |
| Sparse pairs, prior fresh | 1.934 s | 258 MB | 322 MiB |
| Sparse pairs, checkpointed fresh | 1.382 s | 284 MB | 124 MiB |
| Dense pairs, prior fresh | 4.452 s | 253 MB | 235 MiB |
| Dense pairs, checkpointed fresh | 4.256 s | 283 MB | 146 MiB |
| Deep chains, prior fresh | 4.790 s | 263 MB | 128 MiB |
| Deep chains, checkpointed fresh | 4.652 s | 279 MB | 128 MiB |
| Dense pairs, prior retry after group scan | 1.794 s | 350 MB | 235 MiB |
| Dense pairs, checkpointed retry after group scan | 1.607 s | 376 MB | 147 MiB |
| Dense pairs, retry after 200,000 reduction rows | 1.367 s | 375 MB | 146 MiB |
| Dense pairs, retry after final decisions | 0.834 s | 265 MB | 122 MiB |

The dense fixture wrote 1.44 MB each for the component and decision
journals. Fresh device reads stayed near 153 MB, and writes rose from
232 MB to 238 MB. The final retry read 195 MB from storage and applied
the finished decisions directly. Stops before the final decision receipt
still replay group links. Production and slower-storage measurements
remain open.

#### Native large duplicate group measurements

Cold NVMe trials covered 400,000 synthetic documents in three layouts.
The single-group fixture put one validation document and 399,999 training
copies in the same raw group. The dense and sparse fixtures had 320,000
and 8,000 groups across the raw and normalized passes. The timed interval
included opening the decisions database and resolving duplicates. Retry
followed SIGKILL after the last group receipt and before any later pass.
Group reports and ordered decisions had identical digests.

| Layout and resolver | Phase | Elapsed, prior → streamed | CPU, prior → streamed | Peak RSS, prior → streamed | Logical reads, prior → streamed |
| --- | --- | ---: | ---: | ---: | ---: |
| Single group, chain | Fresh | 2.814 → 2.787 s | 2.298 → 2.332 s | 342 → 176 MiB | 478 → 425 MB |
| Single group, chain | Retry | 2.288 → 2.055 s | 1.708 → 1.636 s | 236 → 134 MiB | 360 → 330 MB |
| Single group, ranked | Fresh | 2.775 → 5.323 s | 2.331 → 2.286 s | 344 → 177 MiB | 307 → 308 MB |
| Single group, ranked | Retry | 2.002 → 2.131 s | 1.593 → 1.642 s | 175 → 125 MiB | 216 → 189 MB |
| Dense pairs, chain | Retry | 2.785 → 3.431 s | 2.557 → 2.625 s | 125 → 125 MiB | 712 → 604 MB |
| Dense pairs, ranked | Retry | 1.870 → 1.805 s | 1.663 → 1.705 s | 146 → 145 MiB | 376 → 268 MB |
| Sparse pairs, chain | Retry | 0.833 → 0.780 s | 0.808 → 0.757 s | 119 → 120 MiB | 254 → 252 MB |

The single large group used 1.6 MB of ordinal spool. The dense journal
grew from 5.12 MB to 6.40 MB to store representative ordinals. Fresh
device reads remained near 167 MB for the single-group fixture and
153 MB for the dense one. Dense retries still read about 199–200 MB
from storage. Removing the second report scan primarily saved logical
reads on these fixtures. Chain replay also looks up the representative
ordinal in SQLite. Fresh ranked elapsed time varied with similar CPU
times and device reads. In a reversed-order pair the single group took
2.860 → 5.028 s and dense pairs took 10.960 → 4.838 s. A third single-group
pair with phase timing took 3.317 → 2.637 s and recorded a 567 ms report
sync in the prior run. Treat the elapsed results as local observations.
These fault trials stopped after a completed group.

#### Recovery within a duplicate group

The retained Workshop build `9517ce232aa5` recorded 13,921 duplicate groups.
The largest had 938 members. The audit file matched its build manifest's
SHA-256. A separate synthetic fixture stressed the oversized-group path
with 400,000 members, including one held-out member. Both the baseline
and checkpointed implementation stopped after 307,200 members. The
baseline restarted the group. The checkpointed version restored the
report and links through that member and encoded the remaining 92,800.

| Resolver and scratch | Retry wall time, prior → checkpointed | Logical reads | Logical writes | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Chain, NVMe ext4 | 2.567 → 2.322 s | 311.82 → 334.35 MB | 349.50 → 326.18 MB | 178 → 139 MiB |
| Ranked, rotational ZFS | 2.681 → 2.346 s | 186.94 → 209.47 MB | 322.62 → 299.30 MB | 179 → 140 MiB |

The report and ordered decision digests matched in uninterrupted and
resumed runs. Retry read about 22.5 MB more to authenticate the saved
prefix and wrote 23.3 MB less. The large-group links grew from 1.6 to
2.0 MB to record each member's split flag. The source index can still
visit prefix entries to filter and sort the remaining members. A stop
after the complete group receipt and before applying links resumed in
2.044 s on NVMe and 2.128 s on ZFS.

These samples include creating the disposable decisions database and
running all deduplication passes. They exclude source authentication and
final stage sealing. Combining the time before the stop with retry gives
3.51 → 3.52 s on NVMe and 3.50 → 3.75 s on ZFS. Across two alternating
fresh pairs, NVMe ranged from 2.53–2.54 s before and 2.24–2.69 s after.
ZFS ranged from 2.59–2.81 s before and 2.85–2.91 s after. Report and link
syncs occur at each new checkpoint. An NVMe chain control with 400,000
two-member groups across two key methods took 5.97–6.19 s before and
5.98–6.17 s after. It read 618.38 MB and wrote 515.85 MB in both arms
with matching report and decision digests. Filesystem caches served
nearly all fixture reads. Cold-media and production-scale performance
remain unmeasured.

#### Native normalization reuse measurements

One cold NVMe run per case used a 200,000-row, 399 MB synthetic JSONL
source. Each implementation first normalized the source, then ran the
same phase with a changed digest for `large_build.py`. The old key caused
re-normalization in 7.539 s with 399 MB of device reads and 591 MB of
writes. The new key reused the shard in 0.441 s with 591 MB of reads to
verify all prepared files and zero device writes. Fresh times were
7.736 s and 7.567 s respectively. The three prepared output digests
matched across all runs. These timings exclude acquisition verification
and downstream work. Production and slower-storage results remain open.

#### Native index range recovery measurements

Three cold NVMe trials per case indexed one prepared file pair with
400,000 rows and 843 MB of input. The fixture also exercised reviewed
row admission metadata. Each SIGKILL followed seven committed ranges,
covering 223,034 rows and 470 MB of paired input. All ordered table
digests matched, including document and span offsets, origin keys,
decisions inputs and admitted source row numbers.

| Large file run | Median wall time | Logical reads | Device reads | Device writes | Median peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior direct writer | 8.398 s | 2.98 GB | 843 MB | 457 MB | 86 MiB |
| Fresh with range checkpoints and bulk indexes | 7.819 s | 1.65 GB | 843 MB | 710 MB | 100 MiB |
| Retry after seven committed ranges | 4.210 s | 1.18 GB | 486 MB | 597 MB | 95 MiB |

The completed parts held 202 MB of compact index data before cleanup.
The final index was 364 MB, compared with 371 MB in the prior writer.
The 38 MB, 18,000-row control kept the direct path and ran in 0.333 s
before and 0.329 s after. Timings cover indexing through final SQL index
creation. Verification of the prepared shards and the final stage receipt
are outside the timing. This range-only implementation rebuilt compact
assembly and SQL indexes from the saved parts on retry.

#### Native index and dedup reuse measurements

One cold NVMe run per case used the 843 MB prepared input above, with
400,000 documents and 32,101 duplicate groups. After building each baseline,
the run changed only the recorded view or resolver source digest. Timings
include index and dedup receipt verification and any work triggered by the
changed key. Acquisition, prepared-shard verification and view emission are
outside the timed phase.

| Stage inputs | Elapsed before / after | Device reads before / after | Device writes before / after |
| --- | ---: | ---: | ---: |
| Fresh | 10.974 / 10.440 s | 843 / 843 MB | 870 / 870 MB |
| Changed view producer | 10.784 / 0.410 s | 843 / 486 MB | 870 / 0 MB |
| Changed duplicate resolver | 10.830 / 2.735 s | 843 / 364 MB | 870 / 158 MB |

The view change reused both retained stages. The resolver change reused the
index and rebuilt the duplicate decisions. Ordered index rows, the decision
database and the duplicate-group report matched across runs. Cold
verification still reads retained stage files. Production and slower-storage
wall time and I/O remain unmeasured.

#### Indexed duplicate group measurements

Three single-worker NVMe trials used warm SQLite inputs with 1 million
synthetic documents and 10,000 duplicate keys, and a denser fixture with
400,000 documents and 32,000 duplicate keys. The native index stores exact
digests as 32-byte values. It scans for repeated keys in covering-index
order and reads their metadata in document ordinal order. The benchmark
times final SQL index construction and then key discovery on a reopened
connection. The intervals exclude loading the source rows, receipt hashing,
and applying the duplicate policy to members.

| Fixture | Finalize index | Discover groups | Logical reads across both phases | Sealed index bytes |
| --- | ---: | ---: | ---: | ---: |
| 1M documents | 1.27 → 1.33 s | 206 → 2.0 ms | 618 → 438 MB | 749 → 613 MB |
| 400k documents | 0.49 → 0.55 s | 93 → 6.2 ms | 244 → 218 MB | 299 → 247 MB |

Ordered group key digests matched. A signed warm 32-group page against the
613 MB index took a median 0.44 ms and read 36 KB across nine calls.

#### Native compact assembly recovery measurements

The same 843 MB, 400,000-document synthetic NVMe fixture evaluated
transactional assembly. Each row below is a median of three runs unless
specified otherwise. The runs requested eviction of the input and
checkpoint files from the page cache. The timed phase covers indexing
through SQL index creation and excludes the outer prepared-file checks
and final stage hashing and publication. All ordered table digests matched.

| Checkpoint path | Elapsed | CPU time | Device reads | Device writes |
| --- | ---: | ---: | ---: | ---: |
| Range-only fresh | 7.914 s | 7.66 s | 843 MB | 710 MB |
| Durable fresh, cold verification | 8.128 s | 7.64 s | 843 MB | 712 MB |
| Durable fresh, with local receipts | 8.833 s | 7.52 s | 843 MB | 712 MB |
| Range-only retry after seven parts | 4.277 s | 4.14 s | 486 MB | 597 MB |
| Durable cold retry after seven parts | 5.647 s | 4.10 s | 599 MB | 485 MB |
| Durable receipt-backed retry after seven parts | 4.369 s | 3.92 s | 598 MB | 485 MB |
| Range-only retry after stop inside SQL index creation | 1.479 s | 1.38 s | 202 MB | 508 MB |
| Durable cold retry after stop inside SQL index creation | 2.747 s | 1.37 s | 406 MB | 304 MB |
| Durable receipt-backed retry after SQL index commit (one run) | 0.185 s | 0.10 s | 202 MB | 0 MB |

After seven parts, the durable retry retains the compact rows for 223,034
documents. The SQL indexes still read the retained database pages when
they are built. A cold retry also compares the retained rows with the
parts. The cold retry inside SQL index creation rolls back the interrupted
transaction and redoes indexing over the complete merged rows. After the
signed SQL index commit, a retry verifies all 13 parts and reuses the
completed database. The receipt-backed halfway trials ranged from
4.288 s to 5.469 s. These trials used the synthetic NVMe fixture.

#### Retained native SQL index recovery

The component replay used two verified FineMath normalized partitions
from Workshop, with 209,360 documents and 1.92 GB of document and span
files. It assigned the sample to one split to isolate native indexing.
Each fault was a SIGKILL during SQLite's origin-index sort, after the
two uniqueness indexes ran. The baseline at `0235c865` rolled them back
with the interrupted index. The checkpointed retry kept both completed
indexes and skipped every verified compact part.

| Filesystem | Fresh time, baseline / checkpointed | Retry time | Logical retry reads | Logical retry writes |
| --- | ---: | ---: | ---: | ---: |
| NVMe ext4 | 10.74 / 10.45 s | 1.12 / 0.59 s | 396.69 / 93.47 MB | 109.13 / 47.82 MB |
| Rotational ZFS | 12.76 / 13.22 s | 2.18 / 0.58 s | 396.68 / 93.47 MB | 109.13 / 47.82 MB |

All ordered table digests matched, including the duplicate-group
summary. Independent SQLite integrity checks passed. The timed phase
excludes input authentication and the final stage receipt and rename.
Each row represents one pair with filesystem caches left in place.

In a separate trial, changing SQLite's `user_version` made the signed
generation stale after SQL finalization. The retry verified the compact rows
and all four indexes and regenerated the duplicate summary. Logical writes
fell from about 190 MB to 45 kB on both filesystems. Logical reads rose
from 320 MB to 1.04 GB during the exact row and index checks. Retry time
fell from 2.77 to 1.26 s on NVMe and from 3.66 to 1.73 s on ZFS. This
measures verification with cached pages. Media-cold I/O and full-scale
duplicates remain open.

### Select families, screen duplicates, and build a schedule

| Step | Committed unit | Work repeated after a stop | Measured evidence |
| --- | --- | --- | --- |
| Source split inventory | Receipted append windows at verified source-file boundaries, then the native completion evidence. | Verify committed inventory bytes. Resume at the next file in the ordered snapshot inventory. An unfinished window can include up to 64 MiB or 128 files, plus the file that crosses the byte bound. | The connected preparation fixture interrupts after one committed file and matches the clean inventory while skipping that file on retry. |
| `freeze-splits` | Verified final split bundle. Completed preparation also commits external-sort and join phases plus export chunks. | The ordinary path repeats unfinished assignment work. The completed-preparation route resumes at the last authenticated phase and reuses intact export chunks. | Production restart cost unmeasured. |
| `derive-family-inventory` | Verified file-backed range segments and an ordered assembly receipt per appended range. | Verify the assembled prefix and continue at the next range. Validate cached segments for the unfinished suffix, and regenerate missing or damaged segments. | See [declared family assembly measurements](#declared-family-assembly-measurements). |
| `finalize-family-inventory` | Receipted native merge windows at 64 MiB of combined input, 512 MiB retained copy windows, and a signed ready receipt before linking. | Resume the ordered merge or retained copy from the verified output boundary. An intact ready receipt can publish without rereading the prefix. An interrupted link can recover after one inventory hash. | See [native family finalization measurements](#native-family-finalization-measurements) and [family inventory publication recovery](#family-inventory-publication-recovery). |
| Near-duplicate screen | Verified held-out and sample shingle evidence per range, plus training offsets and accumulators every 200,000 training records by default. | Reuse evidence and rebuild the in-memory tables. Read source ranges with missing or damaged evidence and screen the uncommitted training suffixes. | See [near-duplicate evidence measurements](#near-duplicate-evidence-measurements). The historical 6.7M-document Workshop screen took 1–2 h on one core. [#491](https://github.com/supernovae/model-lab/pull/491) |
| Seeded tokenizer sample and verification | TRAIN lineage, rank histogram, and candidate range receipts with `--scratch-dir` on `tokenizer train` and `tokenizer verify`. | Reuse completed ranges and scan missing or damaged ranges. Reassemble the sample and read its selected payloads. A run without scratch does its own selection scans. | 13 s at 12 workers on a warm-page-cache synthetic 11.9 GB, 2M-document release with a 32 MiB fit quota. This measures selection. [#499](https://github.com/supernovae/model-lab/pull/499) |
| Tokenizer fit and bakeoff | Signed fitted tokenizer, then the complete audited artifact pair, or completed bakeoff artifacts. | Repeat an unfinished native fit or audit. A receipt-backed retry reuses an unchanged fitted tokenizer, then publishes the audited pair. Concurrent fits coordinate on the destination and publication preserves an existing destination. | A 16 MiB synthetic fit took 1.04 s, and its retry after a stop inside BPE spent 1.03 s in the trainer call. See [the fitting measurements](#tokenizer-fit-timings). |
| `materialize-mixture` | Authenticated output prefixes, index event segments, finished output generations, a completion proof before rename and a reusable content token cache. Default commit thresholds are 4,096 candidates, 64 MiB or 30 s. | During emission, verify committed bytes in place, trim the tail, restore index state and continue writing the same files. After emission, reuse unchanged output digests and skip index replay. Reuse the completion proof on either side of rename. | 24.2 s cold and 12.9 s with warm token cache on a synthetic 210M-token mixture. [Build and checkpoint measurements](token-store.md#mixture-speed) |
| `verify-mixture`, `--reseal`, and `--audit` | Signed completion binds the exact token and record generations. Referenced schedules also verify their segment closure. | Routine verification reuses the signed output check. `--cold` and `--reseal` check output bytes. Reference reseal verifies the record digest and schedule counts in one pass. `--audit` reruns an independent schedule in fresh scratch with token reuse disabled. | See [mixture handoff measurements](#mixture-handoff-measurements) and [reference verification passes](token-store.md#reference-verification-passes). A historical full audit took 94 min. [#521](https://github.com/supernovae/model-lab/pull/521) |

Retry `split-inventory`, `derive-family-inventory` or native
`finalize-family-inventory` with the same output path to resume a private
checkpoint beside it. The ordered source scan commits at file boundaries
to keep snapshot validation and document IDs intact. Derivation appends
verified worker ranges in input order and commits each range. By default
it removes the disposable worker segment after the append commits.
An explicit `--scratch-dir` retains worker segments for reuse in other
attempts. The native finalizer joins the release rows and frozen candidates
in document-ID order and checks each pair's split, content digest and
stratum, including dropped documents. The join runs in one ordered pass
and keeps one input pair in memory. These operations bind receipts to the
input generations and producer code. Each completed inventory is linked
into place atomically. With a trusted host-local proof store, the writer
signs the ready inventory before linking. An unchanged staged generation
can publish directly on retry. If a stop left both the public and private
links, retry checks the exact shared inode and hashes the inventory once
because linking changes its generation. It can then finish publication.
An unrelated output or a changed linked payload is refused. Successful
publication removes the staging directory and ready receipt.

A finalizer using an authenticated completed-preparation inventory copies
it in 512 MiB windows. Its final digest must match the retained inventory.
When verified reuse is enabled and a supported OpenSSL SHA-256 backend is
available, the shared writer signs its hash state after each durable
append checkpoint. A retry of the exact staged file generation reads the
last checkpoint record and continues without reading the committed output
bytes. This also applies to native split inventories and family assembly.
If the file changed, including when a crash left an uncommitted tail, the
writer verifies committed ranges from their bytes and discards any
unverified tail. Cold verification and runs without a signed checkpoint
use the same byte-verification path.

#### Native family finalization measurements

One cold NVMe trial per case used 200,000 synthetic rows with 514 MB of
document JSONL and 46 MB of frozen candidates. Each trial included real
frozen bundle validation and excluded release verification. The streamed
retry followed SIGKILL after 71,925 pairs, with 185 MB of document bytes
and 16 MB of output already committed. All three inventories had the
same digest and 44 MB of output.

| Run | Wall time | CPU time | Peak RSS | Logical reads | Device reads | Device writes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Row-store join, fresh | 7.208 s | 6.721 s | 67 MiB | 3.21 GB | 560 MB | 1.68 GB |
| Ordered merge, fresh | 1.888 s | 1.461 s | 59 MiB | 626 MB | 560 MB | 44 MB |
| Ordered merge, retry | 1.076 s | 0.942 s | 60 MiB | 441 MB | 391 MB | 28 MB |

The retry still hashed the frozen candidates and verified the output
prefix.

An isolated ordered merge on rotational ZFS used one million synthetic
document rows with 2.32 GB of document bytes and 184 MB of frozen candidates.
The candidate file had a signed digest from its writer. A hard stop followed
the commit of 509,977 pairs covering 1.28 GB of combined input. The retry
resumed at those offsets and checked the 92.91 MB output prefix. It took
5.04 s and 1.37 GB of logical reads, against 9.97 s and 2.55 GB uninterrupted.
Both inventories matched the fixture digest for 990,000 kept rows. The
fixture assigned each family to one split, including held-out families.
These timings isolate the finalizer from release verification and use the
host cache as observed.

#### Family inventory publication recovery

The retained-copy trials used the 4.883 GB Workshop family inventory with
its published digest. They isolate copying and publication after release
verification. A separate reviewed finalizer trial used the million-row
fixture above. Fault injection stopped the producing process before link,
after link, or after copying 2 GiB. All completed inventories matched
their expected digests.

| Retained copy retry | Wall time, prior → current | Logical reads | Logical writes |
| --- | ---: | ---: | ---: |
| Before link, NVMe ext4 | 3.015 → 0.101 s | 4.88 GB → 185 kB | 4.883 GB → 534 bytes |
| Before link, rotational ZFS | 17.929 → 0.141 s | 4.88 GB → 185 kB | 4.883 GB → 521 bytes |
| Inside copy, NVMe ext4 with warm inputs and prefix | 4.420 → 4.143 s | 4.88 GB in both arms | 4.883 → 2.736 GB |
| Inside copy, rotational ZFS | 19.053 → 16.997 s | 4.88 GB in both arms | 4.883 → 2.736 GB |

The mid-copy retries saved 2 GiB of writes. Prefix verification still reads
those bytes in this earlier checkpoint implementation. In a separate NVMe
pair the prefix was colder and retry took 3.327 → 4.648 s. The checkpointed
retry read 2.136 GB from storage. The warm
NVMe pair had under 1 MB of device reads in either arm. The current
post-link retries took 2.655 s on NVMe and 3.736 s on ZFS, read 4.884 GB
to authenticate the linked file, and performed only metadata writes.

Two alternating fresh copy pairs took 4.24–5.40 s before and 4.04–4.56 s
after on NVMe, and 18.17–23.40 s before and 21.72–24.61 s after on ZFS.
Including time before the mid-copy stop, the warm NVMe pair took
5.71 → 6.79 s and the ZFS pair took 20.70 → 25.09 s. The new copy syncs
each committed window. These are local measurements with varying device
reads and filesystem writeback.

The million-row reviewed finalizer on ZFS wrote 990,000 kept rows and a
182.49 MB inventory. After a stop before link, retry dropped from
182.91 MB to 0.42 MB of logical reads and from 0.207 to 0.061 s. Both
retries returned the same output digest. The trial excludes release
verification.

The shared writer change advances pending inventory checkpoint generations.
The standalone snapshot, file, inventory hash and prepared-data authorities
match the prior revision. Corpus semantic authorities that use the family
writer refresh on first use.

#### Signed append checkpoint measurements

Paired retained-copy trials used the same 4.883 GB inventory and stopped
after a durable 2 GiB checkpoint. The prior writer verified the staged
prefix from its bytes. The signed retry restored the SHA-256 state and
copied the remaining source bytes. Both produced the published digest
and wrote 2.736 GB of payload on retry. These timings isolate finalization
from release verification. Eviction was requested for the private staged
file only. The ZFS results reflect the observed host cache.

| Retry medium | Wall time, prior → signed | CPU time | Logical reads | Device reads | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVMe ext4 | 4.125 → 3.454 s | 2.92 → 2.14 s | 4.884 → 2.738 GB | 2.147 GB → 90 kB | 73 → 89 MiB |
| Rotational ZFS | 15.194 → 12.642 s | 6.00 → 3.31 s | 4.884 → 2.738 GB | 72.1 MB → 0 | 73 → 88 MiB |

Including work before the stop, the NVMe pair took 5.79 → 6.21 s and the
ZFS pair took 23.22 → 21.13 s. The checkpoint adds a small durable receipt
to each committed window. These trials measure recovery from the exact
checkpoint generation. A staged file with an uncommitted tail still
requires byte verification.

Two alternating fresh copy pairs took 5.15–7.26 → 4.18–4.77 s on NVMe
and 19.59–21.48 → 20.71–20.90 s on ZFS with warm source bytes. Extra
logical writes on fresh copies were under 8 kB. On the one-million-row
reviewed ZFS control, a fresh finalization took 10.60 → 10.80 s
and 6.97 → 7.85 CPU s. Both versions produced the same 990,000 kept
rows and inventory digest.

On upgrade, an in-progress inventory uses the new writer identity, so
its old cursor is rebuilt. Existing published inventory bytes and their
SHA-256 values are unchanged. The compared standalone file, inventory
hash, source snapshot and prepared-data authorities stayed stable, as
did native shard, index and dedup producer keys. Build, release, export,
mixture, stage bundle and tokenizer semantic receipts refresh when their
verifier authority changes.

#### Declared family assembly measurements

Two cold fresh pairs, a cold retry pair and a warm cached-segment pair
used 400,000 synthetic documents and 1.08 GB of JSONL on NVMe. The cold
trials used two workers and excluded release verification. Both retry
attempts followed a SIGKILL after six assembled ranges. The prior path
retained worker segments through `--scratch-dir`. The new path also
retained the assembled output prefix. Every run produced the same digest
for 378,947 kept documents and 88 MB of output.

| Run | Wall time, prior → checkpointed | Logical reads, prior → checkpointed | Device writes, prior → checkpointed |
| --- | ---: | ---: | ---: |
| Fresh cold | 5.49–5.79 → 5.20–5.68 s | 1.50 → 1.32 GB | 264 → 176 MB |
| Cold retry | 4.303 → 4.154 s | 1.09 → 0.88 GB | 231 → 111 MB |
| Warm segments, new output | 1.111 → 1.013 s | 354 → 178 MB | 176 → 88 MB |

Cold device reads stayed near 1.08 GB fresh and 709 MB on retry. The
writer hashes bytes during append and links the completed file into place.
It verifies the committed prefix on retry and takes the remaining segment
inputs from the existing runner. Producer identity changes start a new
assembly generation. Published inventories keep their existing format.

##### Family inventory byte evidence

Declared and reviewed family inventory publishers record the SHA-256 of
the bytes they wrote for eligible files in the selected work root.
Frozen split publication similarly verifies candidate bytes as it copies
them. Split finalization, protected lineage, release review, token
measurement and mixture selection can reuse that byte evidence for an
exact generation. Changed files, an unavailable proof, or a cold check
read the bytes. Mixture selection still checks inventory coverage, split
and content agreement, and family and exact-content isolation.

On the retained Workshop release, eight workers derived 20,850,709
kept rows from the 188.23 GB document inventory in 133.48 s on NVMe.
The 4.88 GB output matched the originally published inventory's
SHA-256. In separate processes, an independent hash of the new file
took 5.32 s and returned 4.88 GB of logical reads. Using the writer's
signed digest took 0.027 s, returned 115 KB, and reported zero storage
reads. The derivation trial excluded release verification.

The same retained release supplied a hard-stop trial after 1,024 of 2,803
assembled ranges, covering 68.79 GB of source bytes and 1.78 GB of output.
The trial checked the pinned release manifest and reused the signed document
inventory byte check. Full release verification ran separately.

Changing one byte near the end of the assembled prefix invalidated the last
commit. Retry kept 1,023 assembled ranges and reused the saved worker
segment for the damaged range. It finished in 181.82 s with 128.41 GB of
logical reads and 117.56 GB of storage reads. The largest planned input
range was 87.79 MB. The retained worker segments and 4.88 GB inventory
occupied 9.78 GB together after publication. The retry matched the pinned
inventory digest and all 20,850,709 kept rows. A separate receipt-backed
reader retrieved its digest without opening the payload.

#### Near-duplicate evidence measurements

Two cold NVMe pairs used 400,000 synthetic documents, including 8,000
held-out documents, across 478 MB of JSONL. Setup covered the evidence
scan, template tables when enabled, held-out comparisons and LSH
construction. Each trial used one worker, 32 MiB shards and a 22-bit
template sketch. Release verification and the training pass were outside
the interval. A SIGKILL immediately after setup left all evidence ranges
available for the retry.

| Setup | Elapsed, prior → checkpointed | Device reads, prior → checkpointed |
| --- | ---: | ---: |
| Lexical, fresh | 1.95–2.10 → 2.16–2.25 s | 478 → 478 MB |
| Lexical, retry | 1.86–2.01 → 0.32–0.33 s | 478 → 11.5 MB |
| Template-aware, fresh | 2.69–2.71 → 3.13–3.26 s | 478 → 478 MB |
| Template-aware, retry | 2.62–2.87 → 0.90–0.91 s | 478 → 12.5 MB |

The lexical and template-aware runs retained 6.8 MB and 7.8 MB of
evidence respectively. The template-aware setup peaked at about
98–99 MiB before and 102–104 MiB with the checkpoints. Restored evidence
still goes through the held-out caps, in-memory template reduction and
LSH construction. The existing outcome test checks report parity and
rebuilds one corrupted evidence range after an interrupted screen.
A separate cold end-to-end template-aware pair used two workers and the
same inputs. The full screen took 30.340 s before and 31.548 s with
checkpointing, including the training comparison pass. Both processes
read 478 MB from storage and produced identical report digests.

A separate retention benchmark used 400,000 synthetic documents, including
8,000 held-out documents, in 479 MB of JSONL on NVMe with a mostly warm OS
cache. The runs used one worker, 32 MiB shards and a 22-bit template sketch.
After changing the sample frequency threshold, median setup fell from 2.65 s
to 0.80 s across three pairs and logical reads fell from 500 MB to 19.6 MB.
The retained shingle files took 8.83 MB. In one full pair, changing the
threshold with reuse reduced logical reads from 980 MB to 500 MB and elapsed
time from 65.69 s to 63.14 s. Peak process RSS was about 261 MiB in both runs
and the resulting report digests matched. These timings exclude release
verification and include rebuilding the in-memory index. The full runs still
streamed the training split and scored it under the changed threshold.

With referenced normalized text, setup selects held-out and sampled training
rows from the release metadata before retrieving text. The comparison pass
retrieves training text. In a single paired 100,000-document NVMe fixture,
setup read 0.77 MB of normalized text rather than 135.80 MB. Both passes
together read 136.30 MB, down from 271.60 MB, and retained the same report
digest and 196 candidates. Observed wall times were 18.07 s before and
18.40 s after. These runs measure logical backing reads with the host cache
in place.

#### Retained release held-out setup and repair

The [audited Workshop release](#retained-release-audit-and-receipt-reuse)
supplied 20,869,920 records for a template-aware setup trial on
`93ec16b5`. The trial used eight worker slots, 512 MiB source ranges
and retained shingle evidence in private ZFS scratch. The release receipt
authenticated the inputs before setup. The timed workload stops at the
training comparison boundary, after indexing all 21,073 held-out documents
and extracting vocabulary evidence from 81,553 sampled training documents.

| Setup attempt | Evidence shards reused | Wall time | Logical reads | Device reads |
| --- | ---: | ---: | ---: | ---: |
| Empty evidence store | 0 / 351 | 94.92 s | 189.07 GB | 182.44 GB |
| Intact evidence store | 351 / 351 | 6.40 s | 737.60 MB | 28.35 MB |
| One damaged evidence file | 350 / 351 | 8.44 s | 1.29 GB | 535.46 MB |

The corrupted file failed verification and replayed one 536.86 MB source
range. All attempts produced the same digest of the ordered held-out rows,
8,144,923 shingles and template evidence. The retained scratch files
occupied 341.37 MB logically. Peak coordinator RSS was 526 MB and the
largest worker peaked at 394 MB. These are per-process peaks. The trials
measure setup and its bounded repair. A production training-side scan and a
fault during its comparisons are separate acceptance workloads.
[#485](https://github.com/supernovae/model-lab/issues/485)

#### Retained release training comparison recovery

The same release ran a complete template-aware screen on `6fd154f4`.
It covered 20,848,847 training and 21,073 held-out documents, scored
889,970 proposed pairs and reported 3,183 candidates. Each attempt reused
all 351 first-pass evidence shards. The trial used NVMe inputs, ZFS scratch,
16 comparison workers and a checkpoint interval of 16,384 training records.

The fault trial restored 350 comparison checkpoints from the completed
baseline and started one 536.85 MB range again. SIGKILL stopped that
range after 32,767 records, with 16,384 committed. The retry replayed
16,383 records covering 143.27 MB and then finished the rest of the range.
The separate corruption trial damaged one completed checkpoint. It
reprocessed that entire range and reused every other comparison checkpoint.

| Comparison attempt | Complete comparison checkpoints reused | Wall time | Logical reads | Device reads |
| --- | ---: | ---: | ---: | ---: |
| Full comparison with retained first-pass evidence | 0 / 351 | 449.40 s | 189.02 GB | 186.88 GB |
| Retry after SIGKILL | 350 / 351 | 22.16 s | 1.15 GB | 204.84 MB |
| Retry with one corrupted checkpoint | 350 / 351 | 24.83 s | 1.29 GB | 17.84 MB |

The logical read totals include verification and reconstruction of the
held-out index. The retries used the existing host cache. The saved comparison
checkpoints occupied 5.95 MB in addition to the first-pass evidence. The
coordinator peaked at 558 MB RSS and the largest worker peaked at 971 MB.
All three complete
reports were byte-identical with SHA-256
`64eb98ca0c6d944904f0eec8c3f23727eda50ecb6e7fd0791acdd527ee4a15f2`.
The production fault trial measured the shipped comparison path. The
range-binding update adds a connected regression that replaces a checkpoint
with a valid one from another range and confirms full report parity.
[#485](https://github.com/supernovae/model-lab/issues/485)

### Prepare data, train, and score

| Step | Committed unit | Work repeated after a stop | Measured evidence |
| --- | --- | --- | --- |
| Streaming `data prepare` | Sealed encoding chunks, signed assembly windows and a cleanup ledger committed before publication. | Recheck pre-assembly chunks and replay in-flight records. A trusted retry reuses matching final arrays and cleanup members and checks changed generations before deleting scratch. | See [interrupted preparation](runtime.md#interrupted-preparation) and [recovery after publication](runtime.md#recovery-after-publication). |
| Token-store and mixture packing paths | Verified encodings, signed mixture training blocks and validation document boundaries, completed splits, and the prepared bundle. | Resume training packing at its signed cursor and eligible validation packing at its signed source offset. Verify the committed prefix of any spool changed by a later write. Receipt-backed retries can publish a sealed mixture bundle or reopen it from the writer's evidence. | See [training-mixture packing recovery](runtime.md#training-mixture-packing-recovery), [validation-mixture packing recovery](runtime.md#validation-mixture-packing-recovery), [mixture split recovery](runtime.md#mixture-split-recovery), and [mixture speed](token-store.md#mixture-speed). |
| Stage validation and warmup | Complete verified stage bundle. Prepared inputs can be reused separately. | Restart the interrupted disposable pilot using the same declared inputs. | Runtime-specific interruption cost unmeasured. |
| Training and post-training objectives | Full-state checkpoint at a committed optimizer update, including data cursor and random state. | Resume from the newest valid checkpoint and repeat updates since that checkpoint. Supported device-layout changes require explicit runtime options and record numerical drift. | Measure manual resume costs in [#987](https://github.com/supernovae/model-lab/issues/987). See [Checkpoints](checkpointing.md#resume) and [Post-training](post-training.md). |
| Evaluation and fixed panels | Complete result for one checkpoint and panel. A panel can retain incomplete accounting. | Repeat the interrupted pass over the same panel and checkpoint. | Per-panel recovery cost unmeasured. |
| Probe battery | Sealed result per invocation, including evidence from a graceful interruption when available. | Replay the interrupted battery on the same authorized split, subject to the final-split rules. | Current tier-specific recovery cost unmeasured. See [Probes](probes.md). |
| Post-training weight export and quantization | Completed exported artifact or quantization result. | Restart the interrupted export, or repeat conversion and its evaluation from the source checkpoint. | Large-checkpoint replay cost unmeasured. |

The [recovery matrix](#recovery-acceptance-batches) tracks phase and scale gaps.
Preparation can reuse exact local file hashes and completed split audits across
retries. [Local source hashes and split audits](runtime.md#local-source-hashes-and-split-audits)

Related work covers release verification [#450](https://github.com/supernovae/model-lab/issues/450),
reference releases [#567](https://github.com/supernovae/model-lab/issues/567),
token schedules [#569](https://github.com/supernovae/model-lab/issues/569),
and supervised recovery [#988](https://github.com/supernovae/model-lab/issues/988).

## Guard held-out data across releases

When a new release replaces one whose validation or test documents back a
fixed evaluation, check that none of those documents, their families or their
exact text moved into training:

```sh
klab corpus finalize-family-inventory RELEASE --splits splits.yaml --output family-inventory.jsonl
klab corpus audit-protected-lineage --prior-release PRIOR --candidate-release RELEASE \
  --prior-inventory prior-family-inventory.jsonl --candidate-inventory family-inventory.jsonl \
  --profile profile.json --suite suite.json --output lineage.json
```

- **`finalize-family-inventory`** writes one row per kept document of a
  verified release (`document_id`, `family_id`, `split`, `stratum`,
  `content_sha256`) from the reviewed, frozen splits it was built with. For a
  release built with declared splits use `derive-family-inventory` (see
  [Materialize a mixture](#materialize-a-mixture)). Finalization resolves its
  inputs through the verified release and checks their generation before
  publishing. It reuses the family inventory from an authenticated completed
  build and refuses mismatched split evidence or an existing output.
  Use `--cold` for independent release and candidate-byte checks.
  Upgrading across a split producer change restarts unfinished merge
  checkpoints. Completed-preparation releases that require the current
  producer must be rebuilt. The retained-release route can authenticate
  unchanged historical execution through its existing evidence.
- **`audit-protected-lineage`** verifies both releases and both inventories.
  The profile (`loss_slices`) and suite (`items`, `chunks`) name the protected
  validation and test documents and must be bound to the prior release and
  inventory. The receipt lists protected families or content now in the
  candidate's training split, and protected documents whose family, split or
  stratum changed. Any of these makes it `BLOCKED` and the command fails;
  otherwise `PASS`.
  Inventories in release order stream alongside the documents, with only
  protected IDs, families and content assignments held for comparison.
  Reordered rows use a disposable disk index for the unmatched suffix. Use
  `--scratch-dir` for cold verification and the index, and `--cold` to
  refresh release verification receipts from the bytes.
- **Acceptance.** A `klab-release-review-v1` record (decision `ACCEPTED`, the
  reviewer, the release, its family inventory and its lineage receipt, each
  with its SHA-256) is what an [attempt](#run-it-as-phases) binds as its
  `release_acceptance` artifact. It is refused unless the lineage receipt is
  `PASS` for this exact release and inventory.

### Publication and protected-lineage measurements

Single-process synthetic measurements on Linux tmpfs compare processing
after release verification with #651. The publication fixture used one
snapshot with 750,000 selected rows in a 117.64 MB manifest. The lineage
fixture used 100,000 documents per release with roughly 1 KiB of text per
document and one protected document moved to training. The reordered case
reversed the candidate inventory. Median of three processes per case.

| Operation | Elapsed before → after | Logical reads before → after | Peak RSS before → after |
| --- | ---: | ---: | ---: |
| Publication metadata | 402 ms → <1 ms | 117.66 MB → 0.02 MB | 497 MiB → 44 MiB |
| Lineage audit, ordered | 1.169 s → 0.738 s | 331.12 MB → 313.22 MB | 426 MiB → 46 MiB |
| Lineage audit, reordered | 1.268 s → 1.488 s | 331.12 MB → 352.95 MB | 426 MiB → 49 MiB |

The output digests matched in all cases. The slower reordered path trades
local index I/O for bounded memory. Cold release verification and the cost
of reordered inventories on slower devices were outside this benchmark.

## Export and tokenize

```sh
klab --work-dir WORK corpus export RELEASE --view lm --base-run-config base.yaml --vocab-size 32768
klab corpus verify-export RUN.yaml
```

An export writes a tokenizer config and a run config whose `dataset` binds the
release, view, base config and vocabulary. Consumers must keep that `dataset`
section exactly; `verify-export` checks it.

When a host-local proof store is available, export creation records a signed
verification receipt for `export.json`, both configs, the release and its
pinned inputs. The first consumer can reuse the export's verified counts and
license labels. Tokenizer output under `tokenizer/` and prepared data under
`prepared/` have their own verification and can be added without invalidating
the export receipt. Use `klab corpus verify-export RUN.yaml --cold` to replay
the release and export checks from bytes.

Export creation and cold verification resolve split and evidence files through
the verified release reader. Repeating the same export with a valid receipt
reuses the exact counts and license labels. It derives both configs from the
requested base again, compares their bytes and checks the export generation
before returning. Each split's counts and the document license union also
have signed measurement receipts that bind their input file generations
and verifier. They apply across base config and tokenizer changes and can
be recovered before the final export exists. A changed file requires a new
measurement of the inputs that use it. `--cold` bypasses these receipts.

Export combines declared source licenses with the exact license labels on
normalized documents. When document-level labels are present, the scan uses
line-aligned ranges under the Corpus worker limit. Pass the same
`--scratch-dir` on local storage you control to resume completed license
ranges and LM or chat split counts. Chat range results bind the renderer and
report errors at the original file's line numbers. Release verification checks
the artifact and its provenance before these results are used.

### Retained Workshop export recovery

The [retained release freeze trial](#retained-workshop-freeze-recovery)
continued through LM export with the same rotational ZFS payloads and NVMe
scratch. An injected stop followed both split measurements and 256 of
2,803 document license ranges. The attempt took 308.74 s and read
98.21 GB logically. The retry reused the 79.56 GB train and validation
split measurements and those 256 license ranges. It completed in
454.11 s and read 171.94 GB logically.

A different vocabulary then produced and verified a new export in
5.57 s with 37.6 MB of logical reads. It reused the signed measurements
without a scratch directory or a split or license scan. Both exports
matched the retained counts and rendered-byte totals for 20,829,636
train and 21,073 validation records, as well as the original license
labels. These single trials include release receipt lookup, export
publication and, for successful exports, verification of the generated
dataset binding.

### Export verification measurements

A synthetic NVMe fixture had 896 documents. The documents and the train
and validation views totaled 224 MB. A release verification receipt was
already present. The table reports medians of three trials, with page-cache
eviction requested before each timed operation. The last row adds files at
the paths used for tokenizer output and prepared data before verification.

| Operation | Previous time | Export receipt at publication | Storage reads before and after |
| --- | ---: | ---: | ---: |
| Export creation | 0.500 s | 0.508 s | 224 MB in both |
| First export verification | 0.476 s | 0.228 s | 224 MB to 0 MB |
| Export verification after adding derived outputs | 0.474 s | 0.229 s | 224 MB to 0 MB |

Process reads for verification fell from 229 MB to 1.4 MB. These runs
measure export creation and verification. Production-scale and slower
storage measurements remain open.
[#450](https://github.com/supernovae/model-lab/issues/450)

#### Receipt reuse after a model-only edit

Two local NVMe fixtures published a release and an LM export. A separate
process opened each release and checked the exported dataset. Then a Lab
source edit added an upper bound to the AdamW peak learning-rate validator.
The fixture's run config passed both versions. The old and new verifier
ran on the same inputs with warm filesystem caches. Each cell is one trial.

| Declared release bytes | Before scoping, after the edit | One-time refresh on upgrade | After scoping, after the edit |
| ---: | ---: | ---: | ---: |
| 153 MB | 2.49 s, 730 MB read | 2.48 s, 730 MB read | 0.33 s, 5.81 MB read |
| 611 MB | 6.54 s, 2.56 GB read | 7.08 s, 2.94 GB read | 0.41 s, 6.59 MB read |

Counts are process logical reads. All trials reported zero device reads.
Release IDs and export bindings matched. After scoping, both verifier keys
survived the optimizer edit. In a separate check a dataset-schema change
refreshed the export receipt and reused the release receipt. The
completed-preparation producer key matched the baseline across this change.

For repeated export creation, the following local measurements used built
and frozen synthetic LM corpora, one worker and warm signed receipts.
Wall times and process reads are medians of three repeats per size. The
payload sizes include documents and the train and validation views.

| Documents | Payload | Wall time before / after | Logical reads before / after |
| --- | ---: | ---: | ---: |
| 128 | 12.97 MB | 19.9 / 10.9 ms | 13.30 / 0.19 MB |
| 512 | 51.89 MB | 57.4 / 20.6 ms | 52.95 / 0.58 MB |

### Export license scan measurements

The scan below used 1 million synthetic documents (775 MB) and three distinct
license labels on NVMe. Times for uninterrupted scans are medians of three
runs with Python 3.14. The cold runs requested page-cache eviction of the
fixture. These measurements cover the license scan.

| Operation | Workers | Warm | Cold |
| --- | ---: | ---: | ---: |
| Serial baseline | 1 | 1.184 s | 1.631 s |
| Range scan | 1 | 1.200 s | |
| Range scan | 4 | 0.470 s | 0.519 s |

Linux reported 775 MB fetched from storage for both cold scans. Process
reads were 775 MB for the serial baseline and 800 MB for the four-worker
scan, including worker startup.

A SIGKILL after four of twelve commits let one retry reuse those four
ranges. The retry took 0.434 s and read 531 MB at the process boundary,
compared with 800 MB for a fresh four-worker pass. With all ranges
complete, a warm scan took 1.2 ms and logical reads fell to 1.5 MB,
including range-boundary probes. Twelve receipts occupied 1,428 bytes of
file contents. Every run produced the same labels. [#485](https://github.com/supernovae/model-lab/issues/485)

### Chat export split measurements

A synthetic 821 MB split contained 600,000 v2 chat records with non-ASCII
text. Three runs per condition on NVMe produced the same 742,628,890
rendered UTF-8 bytes. Cold runs requested eviction of the fixture from
the page cache.

| Chat split counting | Workers | Warm | Cold |
| --- | ---: | ---: | ---: |
| Serial baseline | 1 | 3.962 s | 4.011 s |
| Range scan | 1 | 3.754 s | |
| Range scan | 4 | 1.167 s | 1.185 s |

Both cold scans fetched about 821 MB from storage. After SIGKILL at the
fourth of thirteen commits, the four-worker retry reused four ranges and
took 0.921 s. A warm pass with all receipts took 1.5 ms and read 1.6 MB,
including the range-boundary probes. The thirteen receipts contained
1,404 bytes. These timings cover split counting. Release verification,
total export time and slower storage remain separate measurements.

### Fitting a tokenizer on a byte sample

To fit on a weighted sample of strata, add `sampling` to the exported tokenizer
config:

```yaml
vocab_size: 32768
sampling:
  source_strata: {web_shard_000: real_english, synthetic_shard_000: synthetic, code_shard_000: code}
  byte_weights: {real_english: 60, synthetic: 20, code: 20}
  max_fit_bytes: 536870912
  seed: 20260101
  audit_documents_per_stratum: 1000
  max_audit_bytes: 67108864
```

`klab tokenizer train` orders each stratum's training documents by a hash of
`sampling.seed` and the document's content digest, and takes whole documents in
that order until the stratum's byte quota is full (it stops at the first document
that no longer fits). The fit is a uniform random subset of each stratum: it does
not depend on where a document sits in `documents.jsonl`, so no source or region
of the release is favoured, and a smaller quota selects a prefix of a larger
quota's sample. Repeated content counts once within a stratum. The seed and the
order are recorded in the sampling block of the tokenizer manifest and in its
selection identity, so `klab tokenizer verify` binds them; a different seed
or release is a different tokenizer. There is no release-order option: a prefix
of the release is biased toward whatever comes first, so a tokenizer fitted that
way must be fitted again (the manifest of an older one has no `seed` and does not
verify).

The scan runs on `--workers` processes over line-aligned byte ranges in bounded
memory. A histogram pass sums bytes per stratum and hash bucket; a candidate
pass keeps only each stratum's documents in the lowest buckets, about twice its
quota; the coordinator orders them, drops repeated content and fills the quota.
This equals sorting every document and filling the quota whenever the walk stops
inside the candidates, because every document ranked before that point is among
them; when it does not (repeated content made the cut too tight) the stratum's
cut doubles and the candidate pass runs again. The selected documents and the
sampling digest therefore do not depend on the worker count. Give both commands
the same `--scratch-dir` on storage you control to reuse completed ranges
within a fit, across retries, and during verification.

```sh
klab tokenizer train TOKENIZER.yaml --scratch-dir SCRATCH
klab tokenizer train TOKENIZER.yaml --cold --scratch-dir SCRATCH
klab tokenizer verify RUN.yaml --scratch-dir SCRATCH
```

Training reuses a valid host-local Corpus export receipt. Use `--cold` to
verify the export and release from bytes before fitting. For seeded sampling,
the authenticated export supplies the declared document, TRAIN lineage and
source rights paths. The sampler checks that generation when it finishes
selection and retains the resolved document path and input identities for
both the fit and audit.

Receipts bind the input files, range options and sampling implementation. An
interrupted run skips intact ranges and rebuilds missing ones. The scratch
directory holds disposable sampling and LM export counting work. Within
each attempt, the byte check, fit and sample audit share one selection of
document offsets. Lab checks the input file identities when using that
selection. The native BPE fit restarts if interrupted.
For verification with independent range scans, omit `--scratch-dir`.

The audit then takes the documents that follow the fit in the same order,
different from the fit, and checks round-trip failures, unknown tokens and bytes
per token; it refuses to publish on a failure. No validation or test document is
used.

The fit writes the tokenizer and manifest in a private sibling workspace and
publishes them together. Receipt-backed operation seals the fitted tokenizer
before the sample audit and seals the complete pair after the audit. The local
receipts bind the verified training contract, implementation and exact file
generations. A retry verifies its input contract and resumes at the next
unfinished step. When the audited pair matches its receipt, the retry can
publish or reopen it directly. For an unchanged authenticated Corpus export,
that path also skips sample selection and its payload reads. An interruption
inside the native BPE call still replays that call. On receipt misses, a
complete pair can pass independent digest and sample audit checks. Keep the
sibling workspace while retrying.
Fresh receipt-backed sampled fits on a verified Corpus export derive the
document and byte bounds from the selection. The BPE input stream records
the actual sample digest during its single payload pass. Existing artifacts
without a current fit receipt still pass independent checks before their
proofs can be reused.
The command preserves an occupied destination and refuses an unverifiable
published pair, including partial outputs left by older versions.

#### Tokenizer fit timings

The following CLI measurements cover startup, export verification, selection,
and selected input replay up to the BPE call. They use actual built and frozen
synthetic releases with their export receipts already present, one worker and
warm files. The table reports medians of three repeated runs per size. The fit
digests matched.

| Documents | Time before / after | Logical reads before / after |
| --- | ---: | ---: |
| 128 | 187.9 / 33.7 ms | 107.64 / 13.45 MB |
| 512 | 642.5 / 72.4 ms | 428.95 / 52.91 MB |

The fixture used 8,192 generated documents, a 16 MiB fit quota, a 2,048-token
vocabulary and Tokenizers 0.22.2 on CPU with one selection worker. It supplied
the export binding from the fixture so the timings isolate sampling, the
native fit and the audit. Each row is one local run on NVMe. The fit column
includes feeding the selected text into the trainer. Earlier runs include
repeated selection in the fit and audit columns. These runs preceded the
indexed-read change below.

| Operation | Selection calls | Native fit | Sample audit | Total |
| --- | ---: | ---: | ---: | ---: |
| Baseline `e35a2fce` | 3 | 1.158 s | 0.345 s | 1.656 s |
| One selection per attempt | 1 | 1.040 s | 0.130 s | 1.320 s |
| Retry after a stop inside the fit, with saved ranges | 1 | 1.035 s | 0.130 s | 1.217 s |

SIGKILL stopped the trainer after it consumed the input iterator's documents
and before it returned. The retry fed all 16,766,888 selected bytes again.
The sample and tokenizer digests matched across runs. Observed peak RSS was
379 MiB on the baseline and 376 MiB with one selection per attempt.
[#485](https://github.com/supernovae/model-lab/issues/485)

In a separate publication test on NVMe, SIGKILL stopped fits on an
8,192-document synthetic release with a 16 MiB quota and a 2,048-token
vocabulary. The fixture supplied the export binding and the retries reused
sampling receipts. The destination was absent after both stops. Each retry
published the same tokenizer and manifest bytes as an uninterrupted fit.

| Stop point | Staged artifact bytes | Retry time in BPE | Total retry time |
| --- | ---: | ---: | ---: |
| After writing the tokenizer, before its manifest | 120,508 | 1.787 s | 3.276 s |
| After syncing both files, before publishing | 124,141 | 0 s | 1.372 s |

##### Retained tokenizer fit and audit recovery

The [retained Workshop release](#retained-release-audit-and-receipt-reuse)
supplied 158,094 selected training documents and 536,669,666 fit bytes for
its pinned 32,768-token vocabulary. The fresh CLI run took 520.55 s on
CPU with NVMe input and scratch. It spent 130.2 s refreshing the export
receipt once, 277.59 s building and reading the first selection, and
93.87 s in the native BPE call. Peak RSS was 4.28 GB. Later attempts reused
the export receipt and the stage receipts in 1.7 GiB of sampling scratch.

| Stop point | Next attempt through its measured boundary | BPE time on that attempt |
| --- | ---: | ---: |
| Native BPE had consumed all fit input | 123.96 s through the first audit read | 82.85 s |
| Audit after the fitted tokenizer was sealed | 50.47 s through the audited staged pair | 0 s |
| Audited pair sealed before publication | 1.48 s inside the CLI through publication | 0 s |

The native stop left no fitted artifact. Its retry fed the full sample again.
The audit retry reused the fit and spent 9.12 s in the sample audit. Its
remaining time was chiefly selection and input checks. The final publication
read 5.24 MB logically and zero device bytes. It skipped selection, data
replay, BPE and audit. A separate complete CLI reopen took 2.02 s, compared
with 51.05 s on the prior implementation with warm sampling receipts.
The timings are single retained-workload runs under the observed host cache.
The uninterrupted and recovered tokenizer and manifest were byte-identical.
The tokenizer SHA-256 was
`2cfae2b54f7c03bacbba4b101f8bb00cb534791c061c8d8ae3e2b80dd93e95a4`.
[#485](https://github.com/supernovae/model-lab/issues/485)

#### Indexed reads and sequential scans

Tokenizer fit and audit replay the selected rows in seeded order. They keep
the document file open for each pass and read exactly the byte range of each
selected row. Where the OS accepts prefetch hints, the fit stream looks
ahead at up to 256 rows and 1 MiB of requested byte ranges at a time.
Release source replay, disk-backed build assembly, view lineage measurement,
and admission inspection also use exact byte ranges for indexed lookups.
Keep sequential scans buffered, including candidate selection and mixture
exposure replay.

On the retained Workshop tokenizer workload, a fresh authenticated fit
used the existing selection receipts for 158,094 documents and 536.67 MB
of UTF-8 fit text. The two CPU runs on NVMe used the host cache as
observed. Each indexed read returned exactly the requested bytes. The
indexed ranges include JSON escaping and metadata, so their total bytes
exceed the size of the extracted text.

| Fresh fit with the selection receipts available | Indexed bytes requested and returned for fit | Process logical reads | Wall time | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Pre-read and trainer replay on `e99947ce` | 2.626 GB | 5.456 GB | 142.77 s | 4.20 GB |
| Trainer pass collects provenance | 1.313 GB | 4.143 GB | 138.08 s | 4.21 GB |

The independent sample audit read another 96.71 MB of indexed data on
each run. Both produced byte-identical tokenizer and manifest files.
The read reduction measures logical bytes with no device reads in either
trial. A separate receipt-backed reopen spent 1.63 s inside the CLI and
issued zero indexed reads. [#485](https://github.com/supernovae/model-lab/issues/485)

On a 143 MiB synthetic JSONL file on NVMe, replaying an existing selection of
8,192 rows requested 17.8 MiB. Five runs per condition on Linux and Python
3.14.8 gave these medians. The cold runs requested eviction of the fixture
from the page cache before replay. All readers produced the same sample
digest.

| Tokenizer sample replay | Bytes returned to the process | Warm time | Cold time | Cold storage bytes |
| --- | ---: | ---: | ---: | ---: |
| Buffered open and seek per row | 1,023.4 MiB | 119 ms | 337 ms | 142.6 MiB |
| Exact positional reads | 17.8 MiB | 44 ms | 536 ms | 50.0 MiB |
| Exact positional reads with bounded prefetch | 17.8 MiB | 46 ms | 84 ms | 44.5 MiB |

On the same fixture, keeping one buffered file open for shuffled lookups
still returned 57× the requested bytes. A buffered scan of 8,192 consecutive
rows took 8.5 ms versus 9.7 ms for individual positional reads. Linux `rchar`
reports bytes returned by read calls, and `read_bytes` tracks bytes fetched
from storage by the process. Production stage throughput and slower storage
remain to be measured. [#485](https://github.com/supernovae/model-lab/issues/485)

### Tokenizer bakeoff

`klab corpus tokenizer-bakeoff DECLARATION --output DIR [--hidden-dim N | --model-config CONFIG]`
instead fits several vocabulary sizes on one training sample, scores them on
held-out families and selects the smallest within `near_best_ratio` of the best.

A declaration has no schema version. Its core fields are required and recorded
in the report's `identity.declaration`, so a selection states what produced it:
`groups` (the ordered measured groups; a group with both train and validation
documents may not be left out), `eval_split`, `max_fit_bytes`,
`eval_max_docs_per_group`, `near_best_ratio`, and `train_token_scope`
(`grouped_documents` counts train tokens only in the measured groups;
`all_selected_sources` counts every selected normalized source, including kinds
outside the nine groups). Optional architecture-forecast fields `hidden_dim`
and `trunk_active_parameters` (or CLI `--hidden-dim` / `--model-config`) let
bakeoff emit `tied_embedding_parameters`, `active_parameters`, and
`relative_compute_per_byte` per candidate under `identity.architecture_forecast`
(defaulting to `hidden_dim = 768` when omitted; selection remains compression-only).
The report also lists unmeasured groups and unclassified source kinds.

Bakeoff resolves train and validation members through the verified release
reader. Selection reads the document table once for both splits, and the
report binds the view digests from the release manifest. The reader checks
the release generation before publication. Text for grouped documents is
still retained while selecting and scoring the sample.

The table uses medians of three warm synthetic runs and measures selection
and binding after release verification. Linux `rchar` reports logical
process reads. The binding digests matched at both sizes.

| Documents | Wall time before / after | Logical reads before / after |
| --- | ---: | ---: |
| 128 | 11.7 / 4.4 ms | 18.49 / 6.17 MB |
| 512 | 49.5 / 16.2 ms | 73.97 / 24.70 MB |

### Measure source token supply

```sh
klab corpus measure-tokens RELEASE --tokenizer TOKENIZER --policy POLICY --output RECEIPT
```

The measurement counts distinct kept training content per requested domain
using the supplied tokenizer and the token floors in the policy. Use
`--tokenizer-origin-release` with `--family-inventory` when the tokenizer
comes from an earlier release. The inventory must cover every kept
document and respect family, content and measured-stratum isolation.

Counting hashes the verified release's document member in one pass. When an
inventory is supplied, the same pass verifies its rows and digest. Scratch
SQLite indexes store family, content and per-domain deduplication keys. If
the inventory is reordered, the join indexes its unmatched suffix. The
receipt is published only after the input generation checks pass. An
existing receipt checks the current input bindings with one document scan
and skips tokenization. Regenerate source-token receipts made with the
previous measurement implementation using a fresh output path.

The following medians compare three Linux tmpfs runs per version after
release and tokenizer authentication. The fixture had 100,000 ordered
documents of roughly 1 KiB each and a separate tokenizer origin of the same
size. Fresh runs used a single-threaded WordLevel tokenizer. Counts and
input digests matched. Cold verification, production storage and reordered
inventories were outside this comparison.

| Operation | Elapsed before → after | Logical reads before → after | Peak RSS before → after |
| --- | ---: | ---: | ---: |
| Fresh measurement | 12.732 s → 11.847 s | 693.59 MB → 156.72 MB | 269 MiB → 194 MiB |
| Existing receipt | 1.174 s → 0.668 s | 434.04 MB → 138.76 MB | 247 MiB → 176 MiB |

## Extract and compile typed relations

Use a JSON declaration with a pinned scope and one or more bounded source
shards. A pin declares the exact JSONL file's `path`, lowercase `sha256`,
and `max_rows`. Paths are relative to the declaration or absolute. The
optional `max_record_bytes` defaults to 1 MiB and can be raised to 4 MiB.
Every nonblank scope row declares an entity and its semantic family.

```json
{"id":"world:mars","family":"world:solar-system","split":"train"}
```

Assign splits before extraction. Each family belongs to exactly one of
`train`, `validation`, and `test`. Use the same family assignment across
representations of the same source information. Corpus checks the supplied
assignment and entity endpoints, including entity-valued qualifiers. It
reports absent and cross-split endpoints without admitting their assertions.
Designate held-out families when creating the scope. Source adapters do
not infer families or link aliases across namespaces.

A source pin also declares `id`, `format`, an upstream `uri`, a
`license` statement, and `origin` (`human`, `structured`, `procedural`,
`teacher`, `unknown`, or `mixed`). Keep each pinned file and its
declaration to resolve the physical line and JSON pointer in its evidence.
The declaration has two storage limits, `max_index_bytes` for SQLite and
`max_shard_output_bytes` for each extracted shard. Corpus checks free space
against those bounds before a cold build. Choose several reasonably sized
files to expose parallel work and keep recovery granular.

| Format | JSONL record |
| --- | --- |
| `records` | An explicit miniature world or domain assertion. Required fields are `subject`, `predicate`, and a typed `value`. Optional fields are `qualifiers`, `references`, `rank`, `source_id`, and `claim_class` (`explicit`, `derived`, or `candidate`). |
| `wikipedia` | One Action API `query.pages` object with `pageid`, `ns`, `title`, and optional `links` and `categories` arrays. Declare `site` on this source, for example `enwiki`. Flatten a bounded pinned capture to page rows and retain its provenance. [Links API](https://www.mediawiki.org/wiki/API:Links), [Categories API](https://www.mediawiki.org/wiki/API:Categories). |
| `wikidata` | One Wikidata item object with `id`, `type`, and `claims`. Use JSONL with one bounded item per physical line. Corpus handles value snaks for item/property IDs, strings, and time, including the item's calendar, precision, timezone and uncertainty bounds. It preserves statement GUIDs, ranks, qualifiers, and grouped reference snaks. A claim with any unsupported snak is left in the pinned source and reported at its statement locator. [Wikidata JSON format](https://www.wikidata.org/wiki/Wikidata:Data_formats/JSON). |
| `python-ast` | One module per row with `module` (dotted ASCII name), `path` (source path in the upstream revision), `is_package` (boolean), and `source` (Python text, at most 256 KiB in UTF-8). Use a pinned source revision and a scope of `python:`-prefixed module names. |

Explicit records use values such as `{"kind":"entity","id":"world:mars"}`
or `{"kind":"text","text":"Mars"}`. Time values have `kind: time`,
`time`, `calendar`, `precision`, `timezone`, `before`, and `after`.
A qualifier is a `{"predicate":...,"value":...}` pair. A reference group has
an optional `id` and a `snaks` list of the same typed pairs.
Wikipedia entity names are `wikipedia:` followed by the SHA-256 of the
canonical JSON array `[site, namespace, title]`, with title underscores
converted to spaces and Unicode normalized to NFC. Match the returned case.
Wikidata entity and predicate names use `wikidata:Q…` and `wikidata:P…`.

The Python adapter emits `python:import-source` edges for the modules named by
`import` and `from … import …`. It resolves relative prefixes from the declared
package and treats `from . import name` as naming the current package. Evidence
records the source path and a locator `/source@LINE:BYTE_COLUMN` inside the
JSONL row. Lines start at one and byte columns at zero. The parser sees imports
in conditional and nested code. The graph describes syntactic references.
Dynamic imports, import execution, and member-to-submodule resolution are
outside that contract. Invalid syntax and unresolvable relative prefixes are
reported against the pinned source. The interpreter version is part of the
index and Python shard keys. Source modules are parsed without loading them.

### Anchor reviewed claims to source text

`klab corpus relations anchor anchors.json --source-root CHECKOUT --output WORK/assertions.jsonl`
materializes explicit records from a reviewed mapping. The declaration contains
`documents`, each with a relative `path`, the file's SHA-256 `sha256`, and
`claims` containing an exact `quote` and a typed `assertion`. Each quote must
occur once in the pinned UTF-8 file (CRLF is normalized in both after digest
verification). The full quote is used to check uniqueness; the line span in
`source_id` excludes surrounding whitespace. The adapter prints the row count
and digest for a `records` source. Put the upstream
revision and rights in that source declaration, and use the ordinary relation
scope, index and compilers. An anchor proves the evidence is present; a human
reviews whether it supports the assertion. No source code is imported or run.

```bash
klab corpus relations extract relations.json --plan
klab corpus relations extract relations.json --workers 4
klab corpus relations inspect INDEX_KEY
klab corpus relations inspect INDEX_KEY --entity world:mars --limit 10
klab corpus relations inspect INDEX_KEY --assertion ASSERTION_ID
klab corpus relations inspect INDEX_KEY --unresolved
klab corpus relations compile INDEX_KEY compiler.json --plan
klab corpus relations compile INDEX_KEY compiler.json
```

Commands return JSON. Inspection pages return a `next` cursor for the same
query with `--after`. Each page has at most 1,000 records and about 8 MiB of
row payload. The index uses compact SQLite entity/predicate dictionaries,
assertion tables ordered by split, separate evidence, and directed
integer adjacency. Coverage includes families, entities, unique assertions,
edges, qualifiers, and per-source admitted and unresolved counts. Semantic
assertion IDs hash the subject, predicate, typed value and sorted qualifiers.
Multiple evidence rows can support the same assertion. Conflicting values
retain distinct assertion IDs.

The compiler declaration requires `target` (`triples`, `walks`,
`hierarchy`, or `factorized`),
`max_sequences` and `max_bytes`. For walks, give `seed`, `hops`, and
`walks_per_entity`. Each walk starts at an entity with a directed edge,
chooses a seeded outgoing edge, and ends at a dead end or the hop limit.
Walks may revisit entities. A serialized sequence has an 8 MiB size cap. Only entity edges are eligible. A triple contains
the subject, predicate, typed value and any qualifiers. An additional
`claim_classes` field distinguishes derived or candidate evidence.
`qualifiers: omit` drops qualifiers from the serialization and reports their
count. The compiler receipt reports other omitted evidence fields and binds
the verified index's computation ID and bytes.

Use `train.jsonl` and `validation.jsonl` from the compiler's output as the
`train_path` and `validation_path` of a [local text dataset](datasets.md).
Set `revision` to the compiled key and provide the training recipe's license
statement after reviewing the source rights. Use the same dataset declaration
when fitting the tokenizer and preparing data. Set each split’s document
budget to the number of distinct rows to prepare, within the compiled
split’s supply. The existing token store reuses encoded documents when
sequence length changes. The standard next-token loader keeps its existing
document boundary and masking behavior. Parallel
`*.lineage.jsonl` files connect prepared source rows to assertion IDs.
Keep `test.jsonl` for separate held-out evaluation.

Completed source shards resume independently through ShardRunner. A source
addition or scope edit reuses unaffected extracted shards and rebuilds the
scope-wide SQLite reduction. An interrupted reduction or compiler publication
restarts only that stage. Compilation options and tokenization do not change
the canonical index. Optional `--cold` verifies byte integrity without a
host-local proof hit. The source locators and qualified claims still need
semantic review for experiments that depend on factual correctness.

### Hierarchies, factorization, and fidelity

The structural targets share the same verified index as triples and walks.
Both require `group_size` (2–1,024 assertions) and `max_scratch_bytes`.
They build a narrow disposable SQLite index on the staging filesystem and
stream each split. A large group can emit multiple sequences to stay within
the size and row bounds.

- `hierarchy` requires `hierarchy_predicate` and `max_depth`. It interprets
  each entity assertion with that predicate as child → parent. A group emits
  `["hierarchy",depth,predicate,parent,children]`, with root depth zero and
  depth measured along the longest root-to-node path. It accepts multiple
  parents. A cycle or a path beyond the depth cap refuses publication. Literal
  values and other predicates are emitted as ordinary triples.
- `factorized` groups entity assertions that share a predicate and target
  and emits `["factorized",predicate,target,subjects]`. Singleton groups and
  literal assertions remain ordinary triples.

Members are either a subject string or an array starting with that subject
and followed by its qualifiers and claim-class metadata where applicable.
Expand each member with the shared predicate and entity value to recover the
original triple. The compiler checks each structural sequence against its
own expansion and verifies that every split emits the original assertion
count. Qualifier, reference and provenance data remain in the canonical
index. With `qualifiers: omit`, `omissions.jsonl` binds each omission to the
split, sequence number, canonical assertion ID, and qualifier count. The
assertion ID resolves the exact original qualifiers. The receipt distinguishes
a qualifier projection from an assertion round trip.

```bash
klab corpus relations compare TRIPLES_KEY HIERARCHY_KEY FACTORIZED_KEY --tokenizer tokenizer.json --max-bytes 1073741824
klab corpus relations comparisons --limit 20
klab corpus relations comparisons COMPARISON_KEY
```

The JSON comparison uses one tokenizer and one verified canonical index for
all representations. It reports split-level sequence and assertion-visit
counts, text and lineage bytes, scratch high-water size, fidelity, and token
deltas from the first arm. Token counts use the data preparation encoder,
with one EOS per serialized row, before deduplication, document selection,
or packing. The byte cap covers text inputs to tokenization. Cold receipt
verification also reads lineage and other stage files. Use the
[shared tokenizer setup](datasets.md#several-runs-one-tokenizer) when preparing
paired runs. Record token, source-information and compute budgets separately
for [the Workshop study](https://github.com/supernovae/kybern-workshop/issues/118).

The comparison publishes a compact immutable report in the Corpus relations
store. It binds the ordered inputs, payload digests, one tokenizer and encoder
implementation. Repeating an exact comparison reuses that report after
verifying the inputs. An over-budget text selection is refused before cold
stage verification. The list supports `--after` with its `next_after` cursor.
Opening a saved key checks the report's bytes and reads no compiled streams.
Use the [Corpus dashboard](dashboard.md#representation-comparisons) to inspect
one report across splits without creating a new measurement.

On two synthetic NVMe graphs with warm input proofs, the first comparison
encoded triples and factorized views with two workers. The table gives one
first comparison and the medians of seven repeated comparisons and saved
report inspections. Bytes are process logical reads. Factorization emitted
ordinary triples on this graph because each predicate and target had only
one subject. Repeated measurements and saved reads matched the original counts.

| Assertions | First comparison | Exact reuse | Saved report |
| ---: | ---: | ---: | ---: |
| 25,600 | 628 ms · 26.03 MB | 1.09 ms · 111 KB | 0.35 ms · 18 KB |
| 256,000 | 5.68 s · 197.62 MB | 1.28 ms · 112 KB | 0.42 ms · 18 KB |

Existing relation indexes and published sequence files remain usable.
Re-running a prior compiler declaration may produce a new computation key
because the compiler implementation changed.

### Relational compilation measurements

One local NVMe workstation run used cold artifact stores for the first build
and warm OS caches. The inputs were four pinned JSONL shards of synthetic
directed edges, with five outgoing predicates per entity and no cross-family
edges. The 100k-edge graph had 20k entities, ten families across three splits,
and 12.53 MB of source and scope files. The exact same SQLite digest was
produced by the one-worker, two-worker, and resumed builds.

| Operation | Wall time | User + system CPU | Peak process RSS |
| --- | ---: | ---: | ---: |
| Cold 10k edges, one worker | 0.64 s | 0.61 s | 88 MiB |
| Cold 100k edges, one worker | 3.37 s | 3.31 s | 95 MiB |
| Cold 100k edges, two workers | 2.62 s | 3.58 s | 94 MiB |
| Resume 100k edges, one of four shards reused, one worker | 3.10 s | 3.04 s | 95 MiB |
| Warm verified index, 100k edges | 0.59 s | 0.59 s | 100 MiB |
| Add a 25k-row evidence shard, four of five shards reused | 2.64 s | 3.01 s | 95 MiB |
| Compile 100k triples | 1.33 s | 1.30 s | 98 MiB |
| Compile 20k walks of four hops | 1.39 s | 1.36 s | 99 MiB |

CLI startup is included. RSS is the largest process as reported by GNU time.
The 100k-edge build retained 25.24 MB of shard outputs and a 21.00 MB
SQLite index. Compilation wrote 18.89 MB for triples or 13.47 MB for walks,
including lineage. The result establishes bounded-fixture performance and
resume parity. Full-dump behavior, slow storage, and model learning effects
remain to be measured.

A separate bounded [Mercury Wikipedia page query](https://en.wikipedia.org/w/api.php?action=query&prop=links%7Ccategories&format=json&formatversion=2&titles=Mercury%20%28planet%29&pllimit=10&cllimit=10)
and [Wikidata item Q308](https://www.wikidata.org/wiki/Q308) at revision
`2574509839` compiled 149 triples, including 25 qualified assertions.
The adapters admitted all 20 captured page links and categories and 129
Wikidata statements. They reported 51 unsupported statements with locators
in the pinned entity row.

### Structural representation measurements

A synthetic NVMe fixture used ten disjoint worlds across three splits. Each
world had an eight-way parent tree and an explicit shared category per entity.
The larger fixture had 50,000 entities and 99,990 assertions. All three arms
emitted every assertion, with qualifiers included. The comparison used the
same 512-entry smoke tokenizer, counting one EOS per emitted sequence.

| 99,990 assertions | Sequences | Serialized tokens | Text + lineage | Scratch | Compile wall / CPU | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Triples | 99,990 | 7,049,300 | 19.20 MB | 0 | 1.38 / 1.35 s | 98 MiB |
| Shared relationships | 6,650 | 2,106,120 | 9.69 MB | 1.11 MB | 1.24 / 1.22 s | 100 MiB |
| Hierarchy | 56,250 | 4,749,820 | 14.76 MB | 1.52 MB | 1.77 / 1.58 s | 99 MiB |

CLI startup is included. The two-worker token comparison took 3.16 s wall,
4.97 s CPU and 199 MiB peak process RSS. The warm hierarchy stage reopened
in 0.59 s. On the 9,990-assertion fixture, the three compiles took 0.68 s,
0.66 s and 0.70 s respectively, and the comparison took 1.23 s. The savings
depend on shared structure, identifier choice and the tokenizer. These
measurements cover preparation and encoding. Learning remains a separate
experiment.

## Inspect pinned Corpus study results

A study declaration links a repository revision and recipe to one or more
development result files. The result files stay with the recipe. Lab checks the
local file digests, opens a page of the original saved evaluations, and links
to their runs. This reads metadata and scores without running inference.

```bash
klab corpus study STUDY.json --lab-dir LAB --result RESULT_ID
klab corpus study STUDY.json --lab-dir LAB --result RESULT_ID --budget 8 --offset 20
klab dashboard --lab-dir LAB --study STUDY.json
```

The JSON declaration has `schema_version: 1`, a `name`, an HTTPS `repository`,
its full Git `revision` and repo-relative `directory`, a `recipe` pin, and
`results`. Each pin has `path` relative to the declaration and `sha256`. A
result also has an `id`, `title`, `evaluation` of `ranking` or `answers`,
`split: development`, and a `store` of `lab` or `runs`. The `lab` store
resolves under `LAB/runs`. The `runs` store uses the selected run store.

Each published result names `tokenizer_sha256` and a `runs` array. A row pins
`arm`, `seed`, `run_id`, and `checkpoint_sha256`, with an optional `try_id`.
Ranking rows pin `ranking_result_sha256` and share the report's
`score_panel_sha256`. Generated answer rows pin `result_sha256`, name
`max_new_tokens`, and use the panel digest at `budgets[cap].sha256`.
An exact evaluation receipt and any declared Lab try must agree on the run and
checkpoint. Evaluation receipts must also agree on the tokenizer and panel.

Pages are capped at 20 observations, and each metadata file at 4 MiB. A missing
receipt is unavailable and a mismatched receipt is rejected. Both statuses
withhold scores. Each file needs a pin. The repository URLs point to the
declared revision, and inspection reads only the configured local files.

The retained paired-seed Workshop pilot verified all 21 ranking receipts and
42 answer receipts. Seven warm in-process reads of the first 20 observations
per result took median times of 5.24 ms and 8.01 ms, with 0.76 MB and 1.75 MB
of logical reads respectively. Rendering and physical media reads were outside
this measurement.

## Inspect and retain typed Corpus artifacts

The typed inventory covers published relation indexes and sequences,
procedural worlds and sequences, mechanism memberships, and command
outputs. It also reports the intermediate relation and procedural source
shards in those stores.

```bash
klab corpus artifacts --kind typed --limit 25 --json
klab corpus artifacts --kind typed --artifact-kind relation-index --json
klab corpus artifacts --kind typed --detail relation-index/KEY --limit 20 --json
klab corpus artifacts --kind typed --unreferenced --json
klab corpus release-prune --kind typed --artifact-id procedural-source-shard/KEY --json
klab corpus release-prune --kind typed --artifact-id procedural-source-shard/KEY --apply --json
```

Inventory returns one page of stable `KIND/KEY` IDs with byte counts,
dependency counts and up to 20 direct dependencies per row. Continue with
`--after` and the returned `next_after`. This is a metadata scan of receipts
and file generations. Use the individual artifact verifier for byte
integrity or replay checks.

Use `--artifact-kind` to filter inventory rows while keeping the store-wide
storage totals. `--detail KIND/KEY` reads one receipt and checks the file
inventory and sizes. It returns compiler targets, recorded coverage or
sequence counts when available, and a page of source pins and direct
dependencies. Set `--offset` to its `next_offset` to continue. The
[Corpus dashboard](dashboard.md#corpus) uses these same readers for metadata
and the verified relation reader for assertion and evidence pages.

Published typed outputs are durable retention roots. That preserves the
outputs used by releases, preparations, runs and external recipes without
needing to search each possible consumer location. Sealed staging receipts
also protect their dependencies. The scanner follows typed keys, file pins
from command inputs, and exact source digests when a catalog omits a local
path. Compiled procedural worlds keep their referenced simulation shards.
Intermediate relation extraction shards can be rebuilt from their pinned
sources.

Only explicitly selected unreferenced source shards are eligible for
removal. A preview reports eligibility and logical bytes. Apply takes the
existing Corpus retention lease and the selected writer locks, rescans the
references, and retires a shard with a no-replace rename before removing
its files. Retry an interrupted removal with the same ID. A published or
sealed staged dependency, an incomplete metadata scan, or an active
publisher blocks removal where it is unsafe. An interrupted unsealed
producer can reuse its completed worker shards when they are still present.
Pruning such detached shards trades the saved disk space for recomputation.

On a local warm-filesystem synthetic store, the CLI took 0.38 s and 90 MiB
peak RSS for 1,000 source shards, and 1.13 s and 157 MiB for 10,000 source
shards. Both commands requested the first 25 eligible entries. At 10,000
shards, the scan accounted for 663 MB of published artifacts, including
332 MB protected and 331 MB eligible to prune. The synthetic payloads
were sparse files and the scan did not read their bodies. These timings
include CLI startup and cover inventory only.

## Reference normalized document text

Ordinary native disk LM builds can keep release document metadata and decisions
in an overlay and reuse the text in verified normalized partitions. The build
option also references normalized evidence spans, so both streams retain the
same set of partitions. Normalization, exact group evidence and duplicate
decisions stay independent of the placement choice.

```bash
klab corpus plan PROJECT --reference-normalized-documents --inspect-storage --json
klab corpus build PROJECT --offline --reference-normalized-documents
klab corpus plan --build BUILD --json
klab corpus freeze BUILD
```

The physical `documents.jsonl` member contains review metadata and normalized
row locators. `documents.refs.json` binds the ordered catalog to the same
partition receipts as the evidence spans. The verified release reader resolves
the original text, checks row alignment, and presents the same document rows
as an inline release. Metadata consumers can use the narrow member directly.
A tool that reads the physical JSONL and needs a `text` field should use the
verified release reader for this placement.

Freeze publishes the overlay without rewriting the normalized text. Referenced
normalized partitions are protected by the existing publication and prune
leases. A cold verification authenticates the document overlay, normalized
payloads, and their exact alignment. Warm verification binds every referenced
file generation. A damaged or missing normalized parent invalidates the
release. Text scans group reads in bounded batches. Mixture encoding budgets
the referenced row bytes and can read adjacent backing rows together, up to
256 KiB per read. Unselected gaps are skipped and the original output order
is preserved. The LM views and their normal export and preparation interfaces
retain their existing layout.

This option is available for ordinary native disk LM builds. It changes the
build and release identities. Existing inline releases remain readable, and
verified normalized source partitions can be reused by the new build. Keep
the overlay and its backing normalized store together when moving the release.

### Document overlay measurements

An NVMe fixture added 16,000 distinct text rows of about 4 KiB each to the
recipe-shaped release. The inline and overlay audits used the same inputs
and warm OS page caches. Both kept the existing LM views.

| Measurement | Inline | Document overlay |
| --- | ---: | ---: |
| Per-release document member | 98.92 MB | 33.61 MB |
| Total files in the release directory | 264.39 MB | 190.41 MB |
| Freeze with cold verification | 2.55 s | 2.92 s |
| Cold audit including CLI startup | 2.51 s | 2.96 s |
| Warm audit including CLI startup | 0.59 s | 0.59 s |
| Logical reads in the repeated cold audit | 868.52 MB | 965.74 MB |

The release directory measurements exclude the shared normalized store,
which both builds used. The cold audit includes independent authentication
of the backing normalized payload and the ordered reconstruction pass.
The logical read figures were identical across three runs per arm, and
their process counters reported zero physical storage reads. The extra
cold reads are the measured cost of the opt-in storage saving on this
fixture.

For the same fixture, a warm 8,192-row mixture encoder request over adjacent
groups issued 603 backing-file reads, down from 8,192, with the same
49.54 MB and identical ordered text. A seeded scattered request issued
7,519 reads in place of 8,192 and read the same 49.55 MB. Median wall time
was 164–166 ms across both versions and requests.
An experimental full-audit run with coalescing enabled fetched the same
9.40 GB from storage and took 49.69 s versus 49.11 s with per-row reads on the
million-document fixture below. Coalescing is used for mixture encoding.

The Linux audit benchmark runs the same release verifier as `corpus audit`,
first with cold verification and then allowing receipt reuse. Give it the
path of an existing release and a new results directory on the desired
scratch filesystem. Results include elapsed time, CPU time, maximum
individual process RSS, Linux I/O counters and the audit digest. When the
verifier writes a progress journal, the report includes its last sample and
wall time, processed bytes, reused bytes and documents for each phase.
The benchmark times the verifier call directly.

```sh
uv run --locked --no-sync python benchmarks/corpus_release_audit.py RELEASE RESULTS --workers 4
```

Pass `--proof-work-root WORK_ROOT` to measure with the release inside its
owning proof domain. The benchmark creates a private receipt namespace in
that root and a separate signing key under `RESULTS`. By default
`RESULTS/proofs` is the proof domain, which supports whole-release
receipts. File-level receipts require both the proof namespace and the
file to be inside the selected domain. For interrupted audits, keep the
same work root and scratch path across attempts and use receipt-backed
mode from the start. An explicit cold audit ignores prior evidence.

Pass `--sample-scratch 0.2` to also sample named scratch and unlinked regular
files held open by the audit process tree. The report gives individual peaks,
the sampled simultaneous peak, observation time and incomplete sample count.
It counts hard links and repeated descriptors once. This observes allocated
disk blocks at intervals. Short-lived files and mappings whose descriptors
have closed can escape the samples.

For an isolated fixture copy, pass `--evict-fixture PRIVATE_FIXTURE_ROOT` to
request file-local page eviction before independent replay. The command checks
that the release and its dependencies are private fixture files. This advice
does not clear ZFS ARC or guarantee physical reads. Check storage counters
before labeling a result media-cold. On a rotational ZFS copy of the 16,000-row
fixture, both the process counters and the three drives reported zero physical
reads. Independent replay took 2.71 s inline and 3.11 s with the overlay.
Receipt-backed verification took about 0.37 s for either layout.

On a separate NVMe fixture, 16 synthetic web shards brought the same recipe
shape to 1,000,077 documents. The overlay reused the inline build's normalized
partitions.
Their recorded counts and LM view digests agreed. Four audit workers ran with
file-local eviction on the private inputs before independent replay. Each
audit fetched about one full physical input closure from NVMe. Logical
read counters also include cached rereads and the verifier's scratch work.

| Measurement | Inline | Document overlay |
| --- | ---: | ---: |
| Physical document member | 2.72 GB | 2.10 GB |
| Release directory, excluding the shared store | 6.05 GB | 4.89 GB |
| Independent audit time | 36.19 s | 49.50 s |
| Independent audit CPU time | 97.11 s | 135.81 s |
| Logical reads | 24.30 GB | 30.36 GB |
| Process-attributed storage reads | 7.42 GB | 9.40 GB |
| Process-attributed storage writes | 1.44 GB | 1.44 GB |
| Peak sampled named scratch | 855 MB | 855 MB |
| Peak individual process RSS | 798 MiB | 739 MiB |
| Receipt-backed audit time | 0.40 s | 0.38 s |

The overlay saved 1.16 GB per release on this fixture, including the flat
span file. Independent audit took 13.31 s longer and fetched 1.98 GB more
from storage. Both receipt-backed runs fetched zero bytes from storage.
Freeze with independent verification on the pre-coalescing verifier took
34.80 s inline and 47.77 s with the overlay, with uncontrolled OS caches.
These are synthetic measurements. The full incident workload and uncached
rotational replay remain open in [#450](https://github.com/supernovae/model-lab/issues/450).

## Simulate mechanisms and compile curricula

The built-in `bounded_transfer` rule transfers integer units between two
containers with fixed capacities, minimum holdings and an action limit.
The seeded trace records the requested direction and amount, the resulting
state, and any violated conditions. A failed request leaves the state
unchanged. The constraint answer is the largest legal amount from the given
state and direction, including zero. The counterfactual starts from the
same state and changes the amount across the feasibility boundary. Each
world is independent.

A simulation declaration gives a nonnegative 63-bit `seed`,
`max_catalog_bytes`, `max_shard_bytes`, and a list of `sources`. Each source
contains a local JSONL pin (`path`, `sha256`, `max_rows`, and optional
`max_record_bytes`) plus `id`, `uri`, `license`, and `origin`. Use the same
origin labels as the [relation source pins](#extract-and-compile-typed-relations).
A world row gives the split, semantic family, initial state, rule and
trajectory length (1–64). Optional `prose` comes from the pinned input.

```json
{"id":"world:example","family":"family:example","split":"train","rule":{"kind":"bounded_transfer","capacity":[10,12],"minimum":[2,3],"request_limit":7},"initial":[2,11],"steps":5,"prose":"Two containers exchange a conserved quantity."}
```

```bash
klab corpus mechanisms simulate worlds.json --plan
klab corpus mechanisms simulate worlds.json --workers 4
klab corpus mechanisms audit WORLD_KEY --samples 20 --seed 4
klab corpus mechanisms compile WORLD_KEY curriculum.json --plan
klab corpus mechanisms compile WORLD_KEY curriculum.json
```

Published worlds refer to their completed simulation shards and a narrow
SQLite scope catalog. Simulation and source checks stay on the existing
ShardRunner. A retry reuses completed shards and rebuilds the scope catalog
when needed. The catalog enforces unique world IDs, a single split per
semantic family, and disjoint exact prose across splits. Audit selects up to
100 seeded world positions, authenticates their referenced shards, and
replays the exact typed trace and source locator. The audit reports which
worlds it checked. A cold audit of a sampled world can read its entire source
artifact for byte verification.

A compiler declaration lists distinct `targets` selected from `prose`,
`trajectories`, `derivations`, `constraints`, and `counterfactuals`, plus
`max_bytes` and `max_sequences`. For each world, it emits those representations
in the declared order and records missing prose in `omissions.jsonl`.
An optional `relation_keys` list appends up to four verified hierarchy or
factorization views of one canonical relation index. Shared IDs and family
names must agree on split and family assignment. Structural rows keep their
parent key and assertion lineage.

The output is ordinary split JSONL with companion lineage identifying the
input world, original line, rule digest and representation. Source rights
remain with the pinned inputs. Point a [local text dataset](datasets.md) at
the TRAIN and validation files for the existing tokenizer, token store and
loader. Keep the test split for separate evaluation. Curriculum edits reuse
the canonical simulated worlds. Interrupted compilation restarts the ordered
write from those immutable shards. Byte and sequence counts include the
derived views and their companion output files.

### Pack by shared mechanism

```bash
klab corpus mechanisms memberships CURRICULUM_KEY RELEASE --max-inventory-bytes 1073741824 --max-scratch-bytes 268435456 --max-output-bytes 268435456
```

The join matches exact compiled TRAIN text hashes to kept TRAIN documents in a
verified release. It uses the release's compact family inventory when present
and otherwise scans the verified document member. The scan byte cap applies
to the selected member. The two scan formats have per-record caps of 8 KiB
and 64 MiB respectively.

Install the returned `entities.jsonl` path and digest under
`sequence_order.entities` with `sequence_order.kind: entities` in the
existing ordered mixture declaration. It uses `mechanism:<rule digest>`
membership IDs, so worlds with the same rule and validity conditions share
a neighborhood. The packing index rechecks verified TRAIN family scope.
Source text must survive normalization byte for byte to match its compiled
hash. Structural-only rows keep their relational lineage and carry no
mechanism membership unless represented in procedural output.

### Procedural workflow measurements

Four pinned shards supplied 50,000 synthetic worlds with four requests
each and 13.39 MB of source data. On NVMe, the simulator emitted 73.34 MB
of typed observations and offset sidecars plus a 6.70 MB scope catalog.
The compiler emitted 250,000 distinct world/representation rows in five
views, using 221.10 MB for text and lineage together.

| Operation | Wall time | User + system CPU | Peak process RSS |
| --- | ---: | ---: | ---: |
| Cold simulation, one worker | 3.18 s | 3.09 s | 94 MiB |
| Cold simulation, two workers | 2.05 s | 3.45 s | 93 MiB |
| Resume with one of four shards complete, one worker | 2.56 s | 2.49 s | 93 MiB |
| Compile five views | 5.28 s | 5.12 s | 99 MiB |
| Warm curriculum open | 0.70 s | 0.69 s | 98 MiB |
| Replay 100 sampled worlds with warm receipts | 0.59 s | 0.59 s | 98 MiB |

CLI startup is included. All three builds produced identical catalog and
referenced shard digests. The 5,000-world fixture simulated in 0.68 s and
compiled in 1.18 s. These measurements cover the closed transfer system
and artifact path. Learning effects and throughput on other mechanisms
remain experimental questions.

## Run an explicitly authorized Corpus command

A command declaration pins one executable, optional file dependencies, and
named typed inputs and outputs. Pins give an exact `path`, lowercase
`sha256`, and byte `size`. The computation key binds those bytes, the
contract declarations and bounds, implementation, host architecture,
arguments, environment and determinism claim. Local paths resolve relative
to the declaration and appear separately in the approval plan.

For example, declare a document-preserving text transform as follows.

```json
{
  "operator": "clean-text",
  "determinism": "deterministic",
  "executable": {"path": "clean-text", "sha256": "<executable sha256>", "size": 2048},
  "inputs": {
    "source": {"path": "source.jsonl", "sha256": "<source sha256>", "size": 4096, "contract": "local_text", "max_rows": 100}
  },
  "outputs": {
    "train.jsonl": {"contract": "local_text", "aligned_to": "source", "max_rows": 100, "max_bytes": 8192}
  },
  "timeout_seconds": 30
}
```

```bash
klab corpus operator plan command.json
klab corpus operator run command.json --allow-command-operators APPROVAL
klab corpus operator inspect ARTIFACT_KEY
klab corpus operator plan command.json --replay ARTIFACT_KEY
klab corpus operator run command.json --replay ARTIFACT_KEY --allow-command-operators REPLAY_APPROVAL
```

Review the plan and the pinned program before passing the printed approval.
The approval binds the resolved declaration, file locations, and requested
replay artifact. It is an explicit invocation choice. The recipe cannot
grant it. Planning and inspection never launch the program. A subsequent
replay uses its own approval. Deterministic runs verify and reuse an
existing result by key. On reuse, changed source generations are rechecked
against their pins. A deterministic replay verifies exact output bytes and
keeps the original on mismatch. Nondeterministic runs create distinct
artifact keys. Use an exact published key and output digest to reuse one.

The program receives literal `arguments` and a private working directory.
`KLAB_OPERATOR_REQUEST` points to a JSON file that names its staged
`inputs`, `dependencies` and expected `outputs`. It must write only the
named files inside `outputs/`. Arguments can reference a staged file,
such as `dependencies/transform.py` when the pinned executable is a Python
interpreter. The child receives the declared `environment` plus the resolved
default locale, time zone, PATH, and request variable shown by the plan.
Supply output-affecting files as pinned dependencies. Keep credentials out
of the declaration and receipt.

The available JSONL contracts are:

| Contract | Boundary checks |
| --- | --- |
| `local_text` | One nonblank `{"text": ...}` document per line. Optional `aligned_to` checks row counts against a local-text input. |
| `document_ids` | A lowercase SHA-256 `document_id` per row. |
| `text_statistics` | A document ID and nonnegative `utf8_bytes`, `codepoints`, and `lines`. `aligned_to` requires the same ordered document IDs as a pinned document-ID or statistics input. |
| `relation_scope` | Input-only entity ID, family and split rows, using the existing relation scope contract. |
| `relation_records` | The existing explicit typed assertion format. Outputs require a named `scope` input. All entity endpoints and entity-valued qualifiers must resolve within one split. |

Inputs and outputs have a `max_rows` cap and an optional
`max_record_bytes` cap (1 MiB by default, at most 64 MiB). Set
`max_validation_bytes` to budget the temporary entity index for scoped outputs.
The stage checks every row, the declared file and record sizes, output names,
and any alignment rule before publication. Inputs and executable data are
copied while hashing. The output is privately snapshotted before validation
and published through the shared artifact store. The receipt records the
declared environment, output hashes, record counts and timing. A failed
command or validation leaves no published result. A retry starts the failed
command again. Typed validation establishes shape and alignment. The
operator remains responsible for the meaning of its computed values.

The subprocess runs with **the caller's filesystem and network permissions**.
Lab supplies private staged copies, a declared wall-time limit, a hard
per-regular-file write limit inherited by the command, and 64 KiB per
diagnostic stream. The declared output byte budgets and scratch-space check
apply to the files managed by Lab. Other file paths, aggregate temporary
files, CPU, RAM, network access, and detached descendants remain subject
to the host and caller. A caught timeout or interruption stops the launch
process group. The command can access the ambient interpreter, libraries
and tools allowed by the caller, so the plan records the platform and
launcher version as well as the explicit dependency pins. Run only reviewed
code under an account appropriate for that code.

### Command operator measurements

A synthetic NVMe benchmark used a pinned Python executable and script to
uppercase 100,000 ordered local-text records. The input and output were
13.90 MB each. It validated both JSONL contracts and the row count, and
the replay reproduced the original output digest.

| Operation | Wall time | User + system CPU | Peak process RSS |
| --- | ---: | ---: | ---: |
| Plan | 0.31 s | 0.31 s | 82 MiB |
| Cold staging, execution and publication | 0.70 s | 0.69 s | 84 MiB |
| Warm verified reuse | 0.59 s | 0.59 s | 98 MiB |
| Explicit replay | 0.96 s | 0.96 s | 99 MiB |

CLI startup is included. Cold staging hashes each pinned source while
copying. Warm reuse checks unchanged source generations and uses the
verified output receipt. The 5,000-record control took 0.37 s cold and
0.59 s warm. These timings measure the bounded fixture and the command
boundary. Larger or more complex operators have their own execution costs.

## Materialize a mixture

```sh
klab corpus materialize-mixture DECLARATION --output OUTPUT [--workers N]
klab corpus verify-mixture DECLARATION --output OUTPUT [--audit | --reseal]
```

Run `klab corpus describe RELEASE --tokenizer TOKENIZER --mixture TEMPLATE`
first: it needs only the release and the fitted tokenizer, not the family
inventory, and is the gate before near-duplicates, the mixture export and the
family inventory. The quota check includes the EOS target per training record.
The reported view token totals count the rendered text. The quota check uses
the counts before cross-document deduplication, so `materialize-mixture` can
still refuse a quota that this check passes. A quota failure there means the
release must be rebuilt with corrected `mixture` weights and `policy.mixture`,
so check it as soon as a
tokenizer exists.

A mixture declaration sets per-stratum token quotas, `max_exposures` (1 for
unique tokens only, or 2), the tokenizer and optional
`unique_train_content_floors`. Materialization encodes documents into a binary
token stream (`train.tokens.ids`) and a small record file; a run then uses it
through `dataset.source: local_token_mixture`. Nothing is published until every
quota and floor is met; a shortfall is reported per stratum.

**Selection index.** Before encoding, `materialize-mixture` builds an index of
the train documents it may draw from: sorted by stratum and rank, with each
document's byte offset in `documents.jsonl`, as flat memory-mapped columns
(about 200 bytes per document, no database). Three sharded passes build it
(`mixture index: documents`, `mixture index: family inventory` and
`mixture index: TRAIN lineage`, see [Verification cost, scratch and
receipts](#verification-cost-scratch-and-receipts)) and check the family
inventory against the verified release. They take `--workers` and, with
`--scratch-dir`, keep each finished shard, so a killed run resumes; the index
is the same on any worker count. Document IDs and content digests longer than
255 bytes are refused. The finished index is kept under `WORK/cache/mixture-preflight`
and reused by any later mixture over the same documents, family inventory, TRAIN
lineage, `seed`, `order_policy` and `source_strata`, whatever its quotas,
tokenizer or output. The digests of `documents.jsonl` and the TRAIN lineage come
from the release manifest, not from rereading the files; the run refuses if an
input file's inode, size or times change while it runs.

**Family inventory.** The declaration's `family_inventory` is a JSONL file with
one row per kept document (`document_id`, `family_id`, `split`, `stratum`,
`content_sha256`). Materialization checks it against the verified release:
it must cover every kept document exactly once, agree with the release on
split and content, put each source in its mapped stratum (which must be one of
the document's `domains`), and keep every family and every identical content
inside one split. Which command writes it depends on how the release was split.

- **Reviewed splits** (`freeze-splits`): `finalize-family-inventory` exports the
  reviewed families.
- **Declared splits** (`unit: source_document_family` or `source_repository`
  with inline `assignments`, as a project's `splits.yaml` writes them): there is
  no reviewed freeze, so
  `klab corpus derive-family-inventory DECLARATION` reads the declaration's
  `release_path` and `source_strata` and writes the declaration's
  `family_inventory`. A document's family is its `source_family`, the unit the
  release assigned to a split, so isolation is whatever the source assignment
  says; the mixture re-checks that no family spans splits. The command refuses
  a release split by reviewed assignment files, a document whose source is
  unmapped, or one whose `domains` omit its stratum. An existing output or
  symlink is refused before release verification. It streams the verified
  documents into receipted segments, then assembles
  them in release order. Several declarations over one release can share
  the inventory. Pass `--scratch-dir` and reuse that directory on retry to
  retain completed segments. Use `--cold` to read and verify the release
  from its bytes. Allow roughly the size of the resulting inventory for
  the segments, plus the same amount for the assembly beside the output.
  Without explicit scratch, both use temporary space beside the output.
  Explicit scratch keeps the segments after success. Remove them when no
  inventory attempt is using the scratch directory. Existing published
  inventories keep the same format and need no rebuild. Older disposable
  range checkpoints with a different input fingerprint are ignored.

The family does not choose what a quota takes: documents of a stratum are
ranked individually by a seeded hash and taken in rank order, so a stratum of
several sources is drawn across all of them in proportion to their documents,
never source by source. The family only salts that hash and is the unit of the
isolation check, and the receipt's `eligible_train_families` counts families,
so with declared splits it counts sources. A declared split does not review
repositories or near-copies; screen those separately.

Strata are written in name order and documents in seeded rank order within a
stratum. By default (`packing: contiguous`) the records follow each other and
training cuts the stream every `seq_len` targets, so a row holds several short
documents and a long one starts mid-row. Two optional settings change that:

```yaml
max_exposures: 1
packing: document_start
row_tokens: 2048            # must equal training.seq_len
strata:
  reference:
    max_exposures: 4        # repeat this stratum only
  books:
    min_document_tokens: 2048
```

- **`strata.NAME.max_exposures`** (an integer of 1 or more) repeats one
  stratum; strata without it use the mixture-wide `max_exposures`.
- **`packing: document_start`** with `row_tokens` and at least one
  `strata.NAME.min_document_tokens` starts every record of that many targets or
  more (its EOS included) on a row boundary. The space before it is masked
  filler ending in EOS, so its first token is read after an EOS as in a
  contiguous stream. Its tokens stay contiguous, so a long document fills
  consecutive rows in order; records after it fill the rest of its last row.
  Each training row is an independent example, so shuffling rows never mixes
  another document into one. Packing refuses a run whose `training.seq_len`
  differs from `row_tokens`, and the training storage preflight sizes the
  prepared data from the receipt's packed rows, filler included.

A declaration that sets neither keeps its identity and its receipt. When
`strata` is set the receipt adds `stratum_max_exposures` and
`stratum_exposures` (records and target tokens per exposure, per stratum).
`document_start` adds `row_layout`: `row_tokens`, total `rows`,
`filler_positions` and, per stratum with a minimum, the number of row-start
`documents` and of `rows` whose every target belongs to one such document.
`materialize-mixture` and `verify-mixture` print both. Cold checks and
reseal recompute them from `train.records.jsonl` and refuse a differing
receipt. Receipt-backed verification binds the sealed summary to the exact
record file generation.
`training.matched_stories` still refuses a mixture, whose packed data always
carries a loss mask; `document_start` is the mixture's way to give long
documents their own rows.

- **Resume.** An interrupted run resumes from its last committed frontier in
  `.OUTPUT.assembly-ID`, where `ID` names the declaration, release manifest,
  family inventory, tokenizer and Lab source the checkpoint was written for;
  keep that directory and the output parent's `cache`. Another declaration,
  release, inventory, tokenizer or Lab revision beside the same output starts
  its own checkpoint, and the command lists the others at once (delete the ones
  you will not resume). A checkpoint whose `request.json` disagrees with its
  name is refused before any verification, sampling or indexing, naming the
  directory to delete. The commit markers bind the lengths and checksums of
  the staged token and record files. On retry, the writer checks the committed
  bytes in place, refuses damage to the committed prefix, discards the
  uncommitted tail and rebuilds disposable SQL state from the index events.
  In reference mode, retry derives the range file from the committed record
  prefix and the sealed segments before publishing. Layout and exposure
  summaries use the same record pass when the reference schedule is built.
  Publication renames the staged files into the output. It removes the index
  segments and commit markers and keeps `progress.json`. Checkpoints from
  earlier Lab revisions start a separate assembly. Published mixtures can
  refresh their completion proof with `verify-mixture --reseal` if required.
  `KLAB_MIXTURE_COMMIT_CANDIDATES=N` sets how often it commits (default 4096
  candidates, 64 MiB or 30 seconds).
- **Workers.** `--workers N` (default: half the CPU count) sets the number of
  tokenizer processes. The coordinating process keeps the order-dependent work:
  it walks each stratum's candidates in rank order, drops duplicate content,
  counts quotas and writes the output. The workers read each document's row from
  `documents.jsonl` themselves and tokenize it on the shared
  [encoder pool](token-store.md#one-encoder), with up to three batches per
  worker requested ahead of the document being applied. The output, receipt and
  checkpoints are the same for every worker count, and a resumed run may use a
  different count. Tokens are kept in a [content token
  store](token-store.md#tokens-by-content), so rebuilding a mixture does not
  tokenize unchanged documents again. Allow about 512 MiB per worker; the
  count is lowered to what the host's memory allows.
- **Token cache.** Add `token_cache: sealed` to the mixture declaration to
  write bounded [sealed content segments](token-store.md#sealed-content-segments)
  as the existing encoder runs. `token_cache: append` is the default.
- **Token output.** `token_output: references` uses the sealed cache and
  publishes a [reference schedule](token-store.md#reference-schedules).
  Configure `dataset.train_path` from the command's `train_schedule_path`
  field. The default `token_output: contiguous` reports
  `train_tokens_path`.
- **Progress.** `.OUTPUT.assembly-ID/progress.json`, refreshed every few
  seconds, reports per-stratum counts, time spent waiting for the encoder,
  worker utilization and memory.
- **Verify.** Routine `verify-mixture` checks the signed completion against
  the unchanged token and record generations. Reference outputs also verify
  the schedule and sealed segment closure. `--cold` checks output bytes and
  recorded layout or exposure summaries. `--audit` reproduces the whole
  schedule with token reuse disabled. All modes authenticate the release
  and tokenizer. When the tokenizer export has verified the same release
  and held-out view, the training dataset check carries forward its license
  and validation bounds. Other origins can reuse verified export measurements
  for the current release from the selected proof store.
- **Reseal.** When the recorded completion is gone or no longer matches the Lab
  code (`native mixture completion unavailable or changed`), `verify-mixture
  --reseal` records it again without replaying the schedule: it hashes
  the contiguous ID and record files in parallel, or checks the range file,
  records and sealed segment dependencies for a reference schedule. It
  authenticates the release and tokenizer through
  their receipts, checks that the receipt's declaration, release, tokenizer,
  inventory, seed, quotas and exposure limit are this declaration's, and checks
  the receipt's counts and sizes agree with each other. It takes about the time
  to read the two files (minutes for 12B tokens on NVMe, dominated by one SHA-256 pass over the token file)
  instead of the replay's hour or more, and its output says the schedule was not
  replayed. It proves the output is byte-identical to what a builder that
  verified its inputs sealed. It does not prove the receipt follows from the
  inputs: only `--audit`, an independent replay, shows that. `--audit` and
  `--reseal` are exclusive.
- **Several releases.** `additional_releases` adds one separately built release
  whose splits are bound to the baseline's families.

`tools/benchmark_mixture.py` runs a synthetic mixture cold and warm and writes
timings and output hashes, for comparing two Lab revisions on one host.
Set `--token-cache sealed` to compare immutable cache segments with the
default append cache. With that cache, `--token-output references`
separates schedule time, dependency verification and logical target scans.

Add `--packing-recovery` to measure clean packing and retry from a signed
checkpoint for both prepared storage layouts. The benchmark uses smaller
checkpoint intervals for the synthetic fixture. It stops once at a durable
checkpoint and once at the same cursor with an artificial tail. It checks
target and record-plan reuse and compares the training ID and supervision
digests with the clean run. The report includes prefix verification time
and logical and device I/O.

```sh
uv run --locked python tools/benchmark_mixture.py --root /path/to/new/scratch/packing-benchmark \
  --documents 8192 --text-bytes 1024 --token-cache sealed --token-output references \
  --loader-row-tokens 512 --packing-recovery
```

In the 8,192-document fixture, each retry reused 2,096,074 of 4,194,304
targets and all 4,081 record boundaries. Both layouts matched the clean
training digests. On NVMe and ZFS, logical reads rose from 4.85 to 15.34 MB
for a contiguous tail and from 4.59 to 6.68 MB for a referenced tail.
Referenced packing stores training IDs by reference and materializes
supervision. These cached fixture runs isolate layout and checkpoint
behavior on each filesystem.

#### Mixture handoff measurements

A 2 GiB synthetic contiguous token array and its records checked against
an actual signed completion. With the files in the host page cache, a
separate cold process returned 2.15 GB of logical reads in 1.64 s.
Receipt-backed verification returned 6.02 MB in 0.90 s, including
verifier metadata. Both checks returned the same receipt. The fixture
isolates output authentication from release and tokenizer verification.

On the retained Workshop release, an eight-worker scan measured the
license set and 21,073 validation rows in 90.44 s and returned 189.20 GB
of logical reads. Reusing those signed export measurements in a new
process returned 1.69 MB in 0.64 s. Both paths agreed with the published
tokenizer config on license, row count and the 73,042,751 validation
budget. These were isolated NVMe measurement phases. A tokenizer
export that already verified this same release and held-out file supplies
its totals directly to the mixture dataset check.

A synthetic reference schedule with one million records and a 212 MB
record file produced identical range bytes, layout and exposure totals.
Combining schedule emission with summary calculation reduced the
isolated pass from 3.22 s and 424 MB of logical reads to 2.40 s and
212 MB. The fixture supplied fixed segment offsets and excludes
encoding and segment verification.

Existing outputs retain their formats and identity. Changed Corpus
verifier code can require a one-time refresh of release, export, or
mixture receipts. Use the existing reseal mode when a mixture only needs
its byte proof refreshed.

The record-file check below used three warm runs per size with exposure and
row-layout verification. It measures record verification alone. Logical
reads come from the Linux process counters.

| Records | File size | Logical reads before / after | Median time before / after |
| --- | ---: | ---: | ---: |
| 100,000 | 21.30 MB | 63.90 / 21.30 MB | 199.6 / 184.9 ms |
| 1,000,000 | 213.00 MB | 639.00 / 213.00 MB | 1.681 / 1.556 s |

A mixture declaration's `tokenizer_observation` (`method:
post_run_observation`) reuses a tokenizer from a completed local job by binding
that job's records and the tokenizer files, instead of verifying the fit from
scratch.

## Resources

Admission, splitting, building and mixtures stream metadata through temporary
on-disk databases under the work root and spool encoded data to disk, so memory
is bounded by individual records rather than corpus size. Individual rows are
limited to 8 MiB in admission and splitting and 64 MiB in mixtures. Scratch
space includes indexes, spools, index events and the staged output. Mixture
checkpoints share the staged token and record files through authenticated
prefixes. Watch free space on the corpus filesystem throughout. Reuse of completed work
depends on a private verification key under `XDG_CONFIG_HOME`; keep it, the work
root and the service user the same across restarts.

## Zero-Identity Logic Corpus Compiler

To synthesize deterministic paired `SSA` and `SExpr` zero-identity transducer
corpora plus Waymark-Seed corrupted gate triples across the four SQLite
micro-world domains:

```sh
klab corpus compile-logic --output "$KLAB_WORK_DIR/darkmatter-zero/corpus" --skeletons 4000 --seed 42
```

Every emitted IR sample is parsed and statically provenance-checked through
`klab.ir`, balanced across the four behavioral regimes (`complete_compute`,
`underspecified`, `out_of_scope`, `multi_row_compare`), verified for identical
`SSA`/`SExpr` semantic `VerifiedTrace.trace_hash`, and filtered by the hard
Zero-Identity Lexicon Filter on all `[EGRESS]` targets.
