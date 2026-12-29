# Corpus work area and knowledge compilation

Corpus prepares reusable training information from pinned sources. The same
work area serves conventional natural-language pretraining and experiments
with relational, hierarchical, symbolic, and procedural representations.
An ordinary text recipe can still go from acquisition to training without
any structured extraction. Small datasets can still use the
[local data path](../datasets.md#prepare).

The original increments were reviewed at Lab `b53022b2` and Workshop `4164998`.
The table below traces the original increments through the shipped interfaces
and remaining measurements. Current commands
are in [Corpus preparation](../corpus-preparation.md) and
[Token store](../token-store.md). Historical decisions are recorded in
[#459](https://github.com/supernovae/model-lab/issues/459) for the design,
[#450](https://github.com/supernovae/model-lab/issues/450) for bounded build and
verification, and [#485](https://github.com/supernovae/model-lab/issues/485)
for recovery. The [recovery matrix](../corpus-preparation.md#recovery-acceptance-batches)
tracks outstanding measurements. The [historical backlog](https://github.com/supernovae/model-lab/issues/497)
records the decisions from [the original design](https://github.com/supernovae/model-lab/pull/493).
The [D1–D12 decision table](https://github.com/supernovae/model-lab/blob/b53022b2/docs/design/corpus-workarea.md#9-open-decisions-for-the-owner) preserves the labels used in that backlog.

## Current implementation

Prepared-input publication, schedule derivation, staging, preflight and
training share evidence where they consume the same immutable files. A
schedule-only horizon change reuses compatible prepared inputs. The stage
input and enclosing manifests retain distinct structural checks and reuse
the same host-local byte proofs. See the
[retained workflow handoff measurement](../training.md#prepared-workflow-handoff-measurements).

| Original increment | Evidence on main | Remaining work |
| --- | --- | --- |
| 1. Shared shard runner and verification | #494 and #495 landed the range runner. #576 bounds its worker window by CPU and available RAM, limits native threads, and verifies cached JSON and file-backed results within the same window. | Extend bounded scratch admission and receipted reductions to the remaining long passes. |
| 2. Near-duplicate screen | #491 and #496 landed checkpointing, sharded scans, and template-aware classes. Completed screens can retain verified held-out and sampled training shingle evidence across threshold changes. The same screen can emit advisory passage IDs and spans and score labeled pairs. | Measure constructed index reuse and classification on representative production sources. |
| 3. Tokenizer sampling | #494 and #499 landed range scans and seeded-hash sampling. Workshop #112 pins the sample seed. | Keep this path. Track fit and cold sample-verification costs separately from sample selection. |
| 4. Acquisition parts | #456 landed the verified transport cache. Bounded Git, Hugging Face and PDF reuse verified parts. Archives and wiki dumps reuse pinned inputs and completed derivations. Indexed Wikimedia commits planning and extraction in groups. #601 adds exact-generation staging inspection and removal under the adapter lock. | Measure representative archive and partial-body replay, wider Wikimedia runs, and recovery on slower storage. |
| 5. Narrow build | #486 checkpoints complete disk-build index and dedup stages. #488 landed the canary. #579 resumes native disk LM view emission from verified append boundaries. The native index references prepared payloads, and #640 and #712 reuse completed indexes and support the normalized document overlay. | Measure out-of-cache emission, the largest input group, and the remaining replay boundaries in the [recovery matrix](../corpus-preparation.md#recovery-acceptance-batches). |
| 6. Freeze and verification | #500–#502 landed signed receipt reuse, freeze by verified rename, and resumable describe measurement. Reviewed, fractional and chat releases retain signed range-index checkpoints. #718 measured interrupted verification and physical rotational reads on a synthetic workload. On the retained Workshop release, completed [inventory](../corpus-preparation.md#retained-workshop-inventory-recovery), [stage](../corpus-preparation.md#retained-workshop-stage-recovery), [snapshot](../corpus-preparation.md#retained-workshop-snapshot-recovery), [row-index](../corpus-preparation.md#retained-workshop-row-index-recovery) and [raw-source](../corpus-preparation.md#raw-source-replay-recovery) checks were reused after interruption. [Source manifest reuse](../corpus-preparation.md#source-manifest-reuse) cut warm source-phase reads from 37.45 GB to 8.56 GB. Production [lineage](../corpus-preparation.md#lineage-and-lm-stage-range-recovery), [LM stage and view](../corpus-preparation.md#lm-stage-and-view-recovery) checks have range recovery. The retained [inline freeze](../corpus-preparation.md#retained-workshop-freeze-recovery) resumed in 3.03 s and the [LM export for a new vocabulary](../corpus-preparation.md#retained-workshop-export-recovery) reused its measurements in 5.57 s. [Signed SHA-256 prefixes](../corpus-preparation.md#recovery-inside-a-file-hash) bound recovery inside eligible inventory and snapshot file hashes. [Raw replay](../corpus-preparation.md#recovery-inside-a-raw-source) and [canonical stages](../corpus-preparation.md#recovery-inside-a-canonical-stage) also checkpoint within eligible files. Raw replay reuses verified snapshot bytes across phases. [Signed row phases](../corpus-preparation.md#signed-streaming-row-index-phases) retain checked span and document facts across sorting and reduction and reuse completed lookups without hashing the SQLite outputs. [Family inventory and mixture handoffs](../corpus-preparation.md#mixture-handoff-measurements) reuse byte evidence and release measurements through training data verification. [Prepared assembly](../runtime.md#prepared-array-assembly-measurements) carries export digests forward and writes known-length arrays without a separate raw spool. | Measure recovery inside unfinished scans and on the other placement and preparation paths in the [recovery matrix](../corpus-preparation.md#recovery-acceptance-batches). Keep integrity, transformation replay and sampled audits distinct. |
| 7. Shared work area | #567 shipped shared normalized partitions, verified release payload references, dependency-aware plans and protected pruning. Typed relational, procedural and command artifacts share the store and retention contracts. | Measure reuse and storage demand on production source expansions. |
| 8–9. Operators and sidecars | #448/#451 moved choice into recorded release policy. The shared annotation path publishes text, upstream and detected language, quality, privacy, and source-local repeated-line evidence. Native TRAIN selection consumes approved predicates. The native index retains policy-independent exact groups with bounded inspection. Labeled audits cover annotations and document or passage screens. | Measure detector coverage and source quality on each planned production recipe. |
| 10. Reference releases and mixtures | Mixture checkpoints bind prefixes of the files that will be published. The sealed cache publishes bounded int32 or opt-in uint16 segments keyed on exact content, tokenizer behavior and physical encoding. Reference schedules bind exact segment dependencies. An opt-in direct loader reads those segments. Reference-only bundles own the schedule, records, validation and masks. Offline dispatch supports whole sealed segments or selected ranges with fidelity checks. The [retained Workshop mixture comparison](../token-store.md#retained-workshop-mixture-comparison) supports keeping contiguous as the default. | Measure transfer and replay costs when deploying selected ranges on hosted workers. |
| 11–12. Planner and external operators | #717 completes native storage planning with a measured canary. #711 ships explicit approval and replay authorization for local command operators. The [Corpus dashboard](../dashboard.md#corpus) covers typed and conventional release evidence, saved serialization comparisons, run-owned mixture lineage, and pinned studies linking recipe declarations to native development evaluations. | Extend study coverage as new recipes record compatible evidence. |
| 13. Training preemption | #533 added opt-in device-layout changes under runtime optimization. #535/#537 added finished-run data cleanup and reuse. | Manual recovery is covered by [#987](https://github.com/supernovae/model-lab/issues/987) and supervised restart by [#988](https://github.com/supernovae/model-lab/issues/988). Corpus tracks data and schedule identity so those changes can proceed independently. |

Workshop's [foundational corpus](https://github.com/supernovae/kybern-workshop/pull/112)
uses source-family splits, seeded tokenizer sampling, and mixture declarations.
Its [additive release](https://github.com/supernovae/kybern-workshop/issues/109)
can proceed through the existing workflow, with independent rights, split,
contamination, and quota checks. Retain the screening and reporting decisions
for the existing base release. Keep active training on its pinned checkout.

The [long-stage recovery inventory](../corpus-preparation.md#long-steps-and-what-a-failure-costs)
records the committed units, restart work and measured costs for the current
Corpus and training paths.

## Design closeout

The implementation tracks for this design have shipped through the existing
Corpus work area, command line, dashboard and trainer. The table maps the
design acceptance criteria to their implementation evidence.

| Acceptance area | Shipped evidence |
| --- | --- |
| Shared storage, dependency planning, reference publication and retention | Verified release references, protected pruning of detached scratch and a measured native planning canary. [#567](https://github.com/supernovae/model-lab/issues/567) |
| Bounded execution and verification | The shared runner, narrow build and reviewed audit use receipted boundaries. The retained release exercises byte, lineage, view, freeze and export recovery. [#450](https://github.com/supernovae/model-lab/issues/450), [retained recovery evidence](../corpus-preparation.md#long-steps-and-what-a-failure-costs) |
| Refinement and typed compilation | Selection consumes typed evidence. The native operators extract relations, compile structured and procedural views, and run explicit user-authorized commands. [#568](https://github.com/supernovae/model-lab/issues/568), [#571](https://github.com/supernovae/model-lab/issues/571), [#572](https://github.com/supernovae/model-lab/issues/572), [#573](https://github.com/supernovae/model-lab/issues/573), [#574](https://github.com/supernovae/model-lab/issues/574) |
| Token reuse, coherent packing and training compatibility | Both loaders and the packing strategies use the existing trainer. The paired retained benchmark supports the contiguous default. [#569](https://github.com/supernovae/model-lab/issues/569), [#570](https://github.com/supernovae/model-lab/issues/570), [paired loader measurement](../token-store.md#retained-workshop-mixture-comparison) |
| Inspection and research workflow | The dashboard and CLI show typed and conventional corpus evidence, saved representation comparisons, and verified recipe-to-evaluation links. Workshop has run paired miniature-world and real-domain experiments. [Lab #733](https://github.com/supernovae/model-lab/pull/733), [Workshop #118](https://github.com/supernovae/kybern-workshop/issues/118) |

Production recovery acceptance remains in the
[tracked recovery batches](../corpus-preparation.md#recovery-acceptance-batches).
Measure optimizer and data-order recovery in [#987](https://github.com/supernovae/model-lab/issues/987).
[#988](https://github.com/supernovae/model-lab/issues/988) covers supervised restart on the same layout.
See [checkpoint resume](../checkpointing.md#resume) for device-count changes.

Workshop owns continued representation comparisons and recipe promotion.
The paired studies record development results against the foundational recipe.
The study keeps its final families held back for a candidate that passes
its gates.
[Workshop #118](https://github.com/supernovae/kybern-workshop/issues/118)

## Architectural decisions

- Keep one content-addressed work area under `WORK/store`, immutable source and
  release artifacts, atomic publication, separate annotations, explicit
  policies, and reuse by reference. Keep the optional transport cache on its
  own configured storage. Resolve rights for each project from retained
  evidence. A shared artifact supplies data and provenance, while a project
  supplies the decision to use it.
- Keep documents and passages as typed artifacts. Add source observations and
  structured records alongside them. Let normalization preserve the source
  syntax and locator needed by typed adapters. Acquisition, normalization,
  split assignment, and release assembly remain owned Lab stages. An adapter
  may parse pinned source data. Authored code and rule systems enter as data
  unless a user explicitly authorizes execution.
- Replace the five-kind ceiling with typed operator ports and declared
  capabilities. Annotation, selection, deduplication, extraction, analysis,
  compilation, tokenization, and mixture construction have distinct output
  contracts. Keep a small built-in registry and Lab-owned stage ordering.
  Dependency planning follows manifests through that order. There is no
  recipe-defined workflow scheduler.
- Replace the independent map and small-merge restriction with explicit
  execution patterns. Native multithreading, bounded cross-partition work,
  and documented sequential stages belong in the same recovery contract.
- Treat structural redundancy as research evidence. Approximate similarity
  and heuristic co-occurrence can propose candidates. They require independent
  justification before claiming equivalence, causal relationships, or
  suitability for automatic removal.
- Retain the decisions to prefer reference releases, seeded-hash sampling,
  explicit prune, and smaller token IDs when the vocabulary and measurements
  justify them. Keep cold verification and full replay available. Stage the
  transition to routine integrity verification plus seeded replay samples
  with distinct results and measured audit coverage. The old target of
  landing layout changes before the next large Workshop run is historical.
  Use a verified cutover before building a new release that needs the layout.

## Artifacts and dependencies

An artifact manifest carries the payload type and schema, computation key,
payload sizes and digests, producer identity, resolved semantic options,
typed input references, provenance, and receipt references. Keep time,
resource use, progress, and reporting fields outside the computation key.
Use Lab's canonical digest and file hashing functions. The three identities
have separate purposes:

| Identity | Meaning |
| --- | --- |
| Computation key | Reuse decision. Bind the producer and its output-affecting implementation dependencies, resolved options, input identities, and partition descriptor. |
| Payload digest | Byte integrity. Hash exactly what was published. Re-encoding a table changes its byte digest even when its records are equivalent. |
| Record ID | Stable reference within a typed contract. Source occurrence IDs retain a pinned location, input digest and parser/normalizer identity. Semantic IDs follow the typed identity rules and retain links to all supporting or conflicting occurrences. Dictionary ordinals stay local to their index. |

Native LM builds now share normalized source partitions by computation key
within one Lab work root. The typed receipt binds the pinned source,
resolved rights and admission, renderer options and three payload digests.
Projects resolve eligibility before lookup. The shared cache is outside
project-specific stage retention. `klab corpus plan PROJECT` reads the pinned
inventory and resolves the native build ID. It reports an existing build or
consumed release, or predicts normalization work and index and deduplication
reuse from the ordered input receipts. Those candidates carry byte counts
for payloads the build will verify. Missing receipts defer dependent keys.
The planner and builder share identity construction. Updating those modules
changes the normalized artifact producer and the native build key. New
builds at this cutover re-normalize from their existing source snapshots
and derive fresh index and deduplication keys. Existing releases remain
addressable by their recorded IDs.
With retained index and deduplication receipts, the native planner can
identify a view checkpoint and report the candidate verified prefix and
uncommitted tail from metadata. Build authenticates the checkpoint chain
before reuse. The shared view identity implementation changes the native
build key. New builds can reuse verified normalization, index and deduplication
artifacts across that change.
Native storage inspection reports the filesystems' available bytes, published
normalized candidate sizes and the flat span output and append bytes when
their inputs are known. Builds journal logical output footprints for sealed
index, deduplication and checkpointed view payloads. Planning can use a
same-key observation to forecast new writes, subtracting a verified-candidate
view prefix. Build also samples named workspace allocations with a bounded
entry budget. The planner shows matching historical peaks. Unmeasured first
builds can use a matching native canary to model fresh normalization and
stage writes and named workspace demand by device. Coverage gaps and
incompatible placements leave affected estimates unknown. The full incident
workload, anonymous scratch and uncached rotational validation stay in
[#450](https://github.com/supernovae/model-lab/issues/450).
`klab corpus plan --build BUILD` previews ordinary freeze from existing
build metadata. It reports the release identity, verification and placement
dependencies, shared store growth and duplicate staging bytes. Optional
verification inspection checks signed receipts, available scratch space and
matching row-index checkpoints. A valid complete receipt forecasts zero
verification scratch. The verifier journals observed logical and allocated
row-scratch peaks, and inspection reports recent observations for the same
artifact. A byte-verification plan still leaves total peak demand unestimated.
`klab corpus artifacts` reports retained bytes, computation keys and staging
counts from shared-store metadata. Its paginated inspection is advisory.
Release sample, review, lineage, source, audit and description queries use the
manifest-bound release reader and keep verification in scope until the query
finishes. Export creation, cold export verification and tokenizer bakeoff
also use this reader. Export and bakeoff check the verified generation before
publishing their results. Sampled tokenizer fitting resolves the members
through its authenticated export proof and keeps their recorded input
generations through fit and audit. Native and additive mixture preparation,
tokenizer observation, the training validation view, publication metadata,
family inventory derivation and finalization, prior split preparation,
protected-lineage audits and source-token measurement also resolve their
release payloads through the shared contract. Ordinary freeze can opt in to
digest references for transform outputs, released documents, evidence spans
and LM text views. The manifest binds their content and placement. LM
lineage stays with each release, and export config paths resolve the shared
view for the tokenizer and trainer.
Release and export verification receipts track their file generations.
Shared placement records the verified generation of a large payload once
it moves to its retained digest path. Later freezes can reuse that signed
check. The move checks the original verified staging generation before
signing the stored file.
Corpus artifact inventory reports unique stored bytes and published or
in-flight references for each store. Its unreferenced preview withholds
candidates when the metadata scan is incomplete. Releases still render a
project-scoped document inventory. The release payload stores support
explicit digest pruning. The apply path walks all published and staged
release roots under the work-area publication lease and uses the same
per-digest locks as freeze. These roots protect the payloads reached by
exports, prepared bundles and runs through their release manifests.
Ordinary native builds catalog normalized evidence span partitions in
acquisition order. Freeze can bind the ordered partition keys and receipts
directly to the release after verifying that they reproduce the logical
span digest. Published releases then retain the referenced normalized spans
and receipts. Normalized inventory can inspect published and staged span
references for one page of partitions using the same guarded manifest scan
as the digest stores. It can include unconsumed builds and sealed native view
staging in the same scan. Consumed build markers hand off retention to release
manifests, and unsealed native views make the combined counts unknown. A native
build can opt in to a verified span projection before view emission and carry
it through freeze. The seal binds the ordered
input hashes and exact file generations, so a view retry can reuse it while
the original partitions are available. Normalized pruning accepts explicit
partition IDs and checks the combined release and build roots, plus durable
pins for interrupted native preparation. Builders hold a shared normalized
lease, and apply takes that lease exclusively along with the release lease
and selected writer locks. Apply retires each directory by rename before
deleting its members. Native builds can opt in to a [document text overlay](../corpus-preparation.md#reference-normalized-document-text).
The overlay keeps release-specific split and duplicate decisions in logical
document order and references exact normalized rows through the existing
span catalog. Verified readers rejoin the text where needed, while metadata
queries use the narrow view. The same retention closure protects both kinds
of referenced record. The [typed inventory](../corpus-preparation.md#inspect-and-retain-typed-corpus-artifacts)
follows receipt dependencies for the standalone relational, procedural
and command stores. Published outputs and sealed staging are retention
roots. Explicit prune reclaims detached worker shards under the same
Corpus retention lease as publication.

Start with typed document, passage, annotation, duplicate-group, selection,
entity, assertion, evidence, edge, index, and compiled sequence payloads.
An assertion carries subject, predicate, typed value or object, qualifiers,
validity where present, and evidence links. Keep observations, formal rules,
constraints, and derivations in their own tables as consumers arrive.
Preserve source-specific claims and conflicting values. An extraction result
identifies explicit source statements, derived results, and heuristic
candidates. Unsupported data keeps its original source locator and receives
a diagnostic.

Store immutable text and serialized sequences in sharded files. Use Arrow
batches and Parquet for narrow tables with the existing PyArrow dependency.
Keep bulk joins sequential within partitions and spill sorts to configured
scratch. Measure an out-of-core engine such as DuckDB on the same workload
before introducing it. Use compact integer dictionaries and partitioned
edge tables. Add memory-mapped lookup or CSR/CSC adjacency where measured
query patterns justify it. CPU execution is the baseline. No full graph or
large Python object per edge is required.

| Changed input | Reuse and rebuild |
| --- | --- |
| Selection or project eligibility policy | Reuse acquisition, normalization and unrelated sidecars. Refresh the decisions and dependent release. |
| New source or changed partition | Reuse unaffected partition outputs. Recompute scope-wide duplicate decisions or indexes if their semantics depend on the combined scope. |
| Compiler options | Reuse canonical records and unrelated indexes. Rebuild affected representations and their downstream artifacts. |
| Serialization | Reuse canonical records. Encode only affected serialized sequences again. |
| Tokenizer or encoding behavior | Reuse extraction, indexes and serialized content. Re-encode affected bytes. |
| Mixture weights or sequence length | Reuse token segments. Rebuild the schedule or prepared view as required. |

The proposed `klab corpus plan` traverses these dependencies and reports
reuse, rebuild or missing inputs, the reason, affected partitions, and
estimated work and scratch in text and JSON. Show when estimates lack a
measured baseline. Filesystem paths are locations for artifacts, not
computation identities.

## Operators and execution

Each built-in operator declares its input and output payload types, typed
parameters, implementation revision and output-affecting dependencies,
partition or global scope, execution pattern, determinism, and resource
envelope. Pin output-affecting seeds and libraries in its identity. Record
the Lab revision for traceability and exercise deterministic outputs in CI
to catch an unrecorded semantic change. Keep format versions separate from
named policy options.

Extend the shared runner (`klab.corpus.shards.run_sharded` and `run_tasks`)
and `StageStore` together. Start with one partitioned
recipe path from normalization to a sealed release. Add file-backed maps,
partitioned shuffle and external sort, indexed joins, and bounded iterative
passes as operators require them. Workers pass small manifests and counts.
Cap working memory across processes and native threads, bound completed
results awaiting ordered publication, and reserve or monitor assigned
scratch. Oversized work is repartitioned or refused with its estimated
cost. Each multi-pass operator must identify its receipted boundaries and
largest unit of replay.

Stage output on the destination filesystem, validate it, then durably
publish by atomic rename under a per-key lock. Stop launching work on
cancellation. Completed units remain reusable, staging output remains
ineligible, and aggregation resumes at a committed boundary. Report
processed and reused units, rates, resource bounds and replay cost. Test
that deterministic stages produce the same payload digests after
interruption and across worker counts.

The [external command operator](../corpus-preparation.md#run-an-explicitly-authorized-corpus-command)
binds a pinned executable, declared dependencies, typed contracts and
resolved execution context. The CLI requires explicit approval for the
exact plan, with a separate approval for replay. Planning and inspection
never execute code. Output schema, bounded size and alignment are verified
before the shared store publishes anything. A nondeterministic attempt is
reusable by its exact artifact key. The host grants a plain subprocess the
caller’s filesystem and network authority. The CLI records the actual
resource bounds and the command's declared environment.

## Text refinement and compilation

- **Sidecars and policy.** Join sidecars by document ID within the identified
  normalized artifact. Text-only annotation can memoize by exact content
  digest. Metadata- and corpus-scoped annotation binds the dependencies it
  reads. Start with language, privacy, source statistics, quality indicators,
  exact and normalized duplicate groups, and reusable template evidence.
  Put selection in recorded release policy over typed columns. Build can
  run missing annotators or adopt their verified outputs through the same
  path. Preserve duplicate evidence, representative decisions, and the
  original material. Approximate document and passage matches default to
  reporting. Continue explicit exact-overlap policy for held-out data.
  The text-statistics annotator publishes fixed-width counts keyed to one
  verified normalized partition. It binds the exact document order and
  IDs, supports bounded inspection, and reuses completed evidence across
  release view changes. The ordinary native LM transform can apply a
  minimum TRAIN byte count from these sidecars after duplicate resolution.
  This option changes view and release identities, and cold verification
  checks the resulting coverage and quota supply against released text.
  The source-language annotator uses the same receipt and page path. It
  keeps explicit source declarations separate from recorded row labels
  and scores. These metadata claims bind the partition receipt rather
  than memoizing by text digest. Native LM builds can select TRAIN by
  upstream row label after duplicate resolution. Ordinary and reviewed
  builds check the decision in source replay. Completed preparation uses
  authenticated renders and binds the resulting views to signed build
  evidence. A separate bounded language detector reports its own observations
  and abstentions and can memoize text-only work by exact content digest.
  The source-quality annotator preserves typed upstream scores, token
  counts and family-qualification evidence. The TRAIN policy sets a minimum
  in each named source's units and handles missing and invalid values explicitly.
  Recorded privacy exclusions use a sparse sidecar over the normalized
  rejection inventory. It records reason codes and numeric locators for
  events that occurred before document IDs were assigned. It reuses
  prior screening without reading source bodies or changing exclusion
  rules. A separate annotator scans surviving normalized text for
  contact-detail candidates and publishes document IDs and category
  flags. The optional TRAIN policy selects which candidate categories to exclude.
  Both policies compose with byte and row-language filtering and record their
  exclusion counts and resulting mixture supply. Partition-local repeated-line
  profiles and passage matches remain advisory. Labeled audits bind the exact
  sidecar payloads, candidate reports, and manual labels so threshold changes
  can be compared on the same sample.
- **Coherent packing first.** Compare seeded random, source-coherent,
  lexical-topic, explicit-entity and link-neighborhood schedules using
  identical natural-language bytes and exposure budgets. Assign semantic
  families to splits before building indexes or neighborhoods. Preserve
  boundaries, attention, and supervision masks through the normal loader.
  Source-coherent ordering now derives a schedule from a verified baseline
  selection. The paired arm keeps exact record and range membership.
  Lexical-topic ordering uses a reusable TRAIN-only index of bounded
  per-document word features. It uses the same schedule writer and records
  grouping coverage while retaining the original token segments.
  Source-link ordering ingests digest-pinned directed edges against the
  verified TRAIN family scope. The retained index supports bounded
  outgoing-link queries and one-hop grouping through the same writer.
  Entity ordering uses explicit namespaced memberships and the same scoped
  index lifecycle. Its bounded entity-to-document queries also cover
  entities beyond the packing anchor cap.
  The procedural compiler exports exact-content mechanism membership for
  the same TRAIN-scoped entity packing path.
- **Structured sources and compilation.** The [relations interface](../corpus-preparation.md#extract-and-compile-typed-relations)
  extracts from pinned Wikipedia page links and categories, a bounded
  Wikidata statement subset and explicit miniature worlds. Shard receipts
  preserve accepted records and unresolved locators. A scope-wide SQLite
  reduction keeps typed assertions, separate evidence and split-scoped
  integer adjacency. Triples and seeded walks serialize independently from
  the graph and feed the existing local-text preparation and next-token
  loader. Reference schedules over compiled representations remain a later
  integration. Add infoboxes, explicit linguistic
  relationships, scientific observations, software ASTs and formal
  definitions through separate source adapters as evidence warrants.
  The compiler also emits bounded hierarchy groups over an explicit
  acyclic predicate and shared-relationship groups over the same verified
  split index. It checks round-trip assertion fidelity, records deliberate
  qualifier omissions, and compares serialized bytes and tokens using
  a fixed tokenizer. Motif discovery and description-length experiments
  remain research directions. The [mechanism workflow](../corpus-preparation.md#simulate-mechanisms-and-compile-curricula)
  publishes bounded deterministic transfer traces, exact derivations,
  constraints and counterfactuals. It mixes source prose, procedural
  representations and compatible structural views through the ordinary
  training input, with source locators, bounded replay and split checks. Use the same canonical inputs when
  comparing representations. Verify lossless transformations by round trip
  or semantic equivalence. A lossy compiler records omitted information
  and reason while evidence and qualifiers remain in canonical artifacts.
- **Provenance.** Record known human-authored material, structured sources,
  deterministic compilations, formal derivations, procedural simulations,
  teacher-generated data, and unknown or mixed upstream origins. Recipes
  can select by those classes. The baseline compilers use parsers,
  deterministic algorithms, specified seeds, solvers, or simulations
  without a teacher model. Upstream provenance remains a separate claim.
- **Training.** Seal reusable token segments through the existing content
  encoder. Key the encoding on exact serialized bytes and all relevant
  tokenizer behavior and options. Schedule and pack references, attaching
  boundaries and masks where required. Train with the normal next-token
  objective. Keep contiguous materialization as an option for the same
  schedule. Record packing, representation and exposure in run lineage.
  Evaluate uint16 separately with a vocabulary-boundary and decoding check.

## Verification and performance

Report byte integrity, lineage, structural validation, independently
checked semantic correctness, transformation fidelity, sampled semantic
audit, and learning outcomes separately. Continue to use parallel hash
manifests and host-local verification receipts. A stat match permits reuse
only within the current verifier's trust rules. Keep full audit available.
For new typed artifacts, add a seeded sample with published scope and
findings before changing routine replay defaults.

Make reference releases immutable through sealed manifests and verified
payloads. Roots include retained releases, prepared bundles, retained runs,
and in-flight publication. Prune walks the full dependency closure, previews
reclaimable paths and bytes, and uses the publisher's locks before removal.
Keep acquired source data outside automatic cleanup. Validate the closure
even when original project pointers have moved.
Native build and release receipts already include the parent snapshot
required to replay each declared retained subset. The dependency comes from
the pinned source declaration in the build identity.
Streaming replay checks lineage, stage and view coverage over the verified
document row IDs with a single reusable file-backed bitmap. The source and
document indexes still provide the semantic checks and eligibility counts.
Measured coverage scratch and sampled full-audit peaks are recorded in the
[Corpus guide](../corpus-preparation.md#streaming-replay-coverage-measurements).
The streaming verifier carries compact duplicate keys and representatives
from the document scan into one grouped check. The checked index keeps the
document references for subsequent replay. The grouping input is temporary.
[Streaming duplicate verification measurements](../corpus-preparation.md#streaming-duplicate-verification-measurements)
cover the isolated grouping and the full cold audit.
The span and document checkpoints bind pinned file rights, source identities
and exact row generations. Raw replay reads those checked facts and the
original source bytes. It uses the document and span payloads during index
construction. [Raw replay measurements](../corpus-preparation.md#raw-replay-from-checked-index-facts)
report full audit costs and the small increase in sampled named scratch.
The checked document index clusters raw replay facts by source position.
The build sorts narrow temporary records once, and repeated replay scans
the resulting table in storage order. [Source-ordered replay measurements](../corpus-preparation.md#source-ordered-replay-index-measurements)
include the cold scan, index construction and full audit trade-offs.
Reviewed admission, fractional releases and chat use indexes of file ranges
and compact document metadata. Explicit owned scratch retains each completed
index and its signed receipt for interrupted verification. The source-order join sorts
locators, then reads the verified payloads from their original members.
Point lookups retain the full evidence semantics for generated records and
citations. [Reviewed release range index measurements](../corpus-preparation.md#reviewed-release-range-index-measurements)
cover cold and warm audits of two file-admitted release sizes.

| Workload | Evidence |
| --- | --- |
| Workshop HDD incident, 57 GB and 6.7M documents | #450 reports a 4h40m freeze. Audit was stopped after 1h45m with 160 GB scratch and about 1.6 TB read. Indexing measured 3.4k docs/s on HDD and 19.8k on NVMe. |
| Later Workshop NVMe workload, approximately 12B tokens | #493 reports a 374 GB, 92-minute freeze copy, a 227 GB wide index, and about 1.3 TB peak-scale storage accounting. Its 30–45 minute and roughly 0.4 TB end-state figures are estimates. |
| Receipt and freeze changes | #500 reports roughly 1 second for a warm verification of the real release. #501 reports synthetic 13.2 GB freeze improving from 158.6 to 72.3 seconds. |
| Subsequent profiling | #499 measures seeded sampling on a warm synthetic 11.9 GB, 2M-document release. #502 measures synthetic 5M-row describe at 119.9 seconds before and 55.1 seconds after, without a tokenizer. #506 replaces the mixture-selection SQLite snapshot with mapped columns, but its merge and checkpoint footprint need scale checks. #521 reports a 94-minute real mixture audit and cheaper re-sealing with a narrower guarantee. |

Sources: [#450](https://github.com/supernovae/model-lab/issues/450),
[#493](https://github.com/supernovae/model-lab/pull/493),
[#499](https://github.com/supernovae/model-lab/pull/499),
[#500](https://github.com/supernovae/model-lab/pull/500),
[#501](https://github.com/supernovae/model-lab/pull/501),
[#502](https://github.com/supernovae/model-lab/pull/502),
[#506](https://github.com/supernovae/model-lab/pull/506),
[#521](https://github.com/supernovae/model-lab/pull/521).

Use the connected canary for correctness, a repeatable approximately
1M-document workload for profiling, and the historical Workshop workloads
for scale where the source data and host are available. Separate cold,
warm, one-partition append, and resumed runs. Record wall and CPU time,
throughput, peak RSS, peak scratch, I/O amplification, worker scaling,
reuse and recovery cost. Include storage and hardware details and compare
NVMe with slower storage where practical. Record inferred costs separately
from measurements. Require bounded memory and scratch, no release-sized
copy at reference freeze, and zero re-encoding after a schedule-only
change. Before a loader default changes, compare both modes on the same
schedule for batch waits, access locality, host memory, step throughput,
and accelerator utilization. The [Workshop comparison](../token-store.md#retained-workshop-mixture-comparison)
records the reference and contiguous loader decision and the production-data
sample used to check source grouping.

### Acquisition replay measurements

By default, the [replay benchmark](../../tools/benchmark_acquisition_replay.py)
interrupts after the adapter finishes deriving its output and before the
staged snapshot verifier starts. It retries through the ordinary
acquisition entry point and times through publication. Run it in the Lab
development environment with the command below. Use `--adapter git` to
run one case or `--scratch-dir` to test another filesystem. Each output line
is a JSON record with timings, request and subprocess counts, payload identity
and staging bytes where the adapter records them.

```sh
uv run --locked --no-sync python tools/benchmark_acquisition_replay.py
```

The baseline table reports the median of three retries for each configuration
at Lab `1b4e31a4` on tmpfs with Python 3.14.8 and a 24-core AMD Threadripper PRO
9965WX.
Payload digests were stable across repetitions and across cache settings
for the archive and dumps. Those fixtures contain 256 selected text records
of 64 KiB each. The text is
hexadecimal output from Python's `Random(485).randbytes`. The gzip and
bzip2 fixtures use compression levels 1 and 3 respectively. The other file
fixtures use 64 files or rows of 256 KiB each. The HTTP fixture combines
them in one document.
The HTTP responses and the Hub file lookup are local fixtures. Git fetches
from a local pinned upstream. The measured times cover local replay and
verification.

| Adapter | Input / output | Retry without Lab transport cache | Retry with warm Lab transport cache |
| --- | --- | --- | --- |
| Archive, gzip tar | 9.37 MiB compressed, 16.00 MiB emitted | 0.400 s, one body request | 0.399 s, zero requests |
| MediaWiki, gzip XML | 9.38 MiB compressed, 16.07 MiB emitted | 0.761 s, one body request | 0.748 s, zero requests |
| Wikimedia, bzip2 XML | 8.17 MiB compressed, 16.08 MiB emitted | 1.117 s, body and checksum requests | 1.116 s, zero requests |
| Git include | 16.00 MiB emitted | 0.880 s, one local fetch and all selected files extracted | 0.292 s, zero fetches and all selected files extracted |
| Hugging Face include | 16.00 MiB emitted | 0.063 s, one Hub client call against the fixture and all selected files validated and copied | Outside the Lab transport cache |
| Local files | 16.00 MiB emitted | 0.059 s, all files copied | Outside the Lab transport cache |
| Pinned HTTP document | 16.00 MiB emitted | 0.038 s, one body request | 0.037 s, zero requests |

The same harness compared Git at `1b4e31a4` with the batched reader on
tmpfs. For 64 files, each retry went from 128 `git cat-file` subprocesses
to one. In three trials per configuration, the median went from 0.897 s to
0.773 s without a cache and from 0.287 s to 0.171 s with a warm cache. The
payload inventory digest matched across builds and cache settings. The
cached Git reader computes the blob hash while copying. On a Wikimedia
cache miss, the SHA-1 check likewise shares the copy pass with SHA-256.

Archive and dump retries wrote the complete derived payload again in both
cache configurations. Their peak staged file bytes were 25.37 MiB for the
archive, 25.45 MiB for MediaWiki and 24.25 MiB for Wikimedia. Those figures
include the raw body and output as they coexist in staging. Network
latency, NVMe and HDD replay, and retained-subset replay time were outside
this measurement. The Workshop base recipe at `4164998` has 15 Git sources
and 18 Hugging Face sources. The dump and archive figures describe other
adapter paths and should be measured again with a representative source
before setting a scale target.

The retained Workshop acquisition lock is **4,120,395,181 bytes**, measured
from file metadata. The former loop read it once per consulted source.
Across 33 consultations, that is about 136 GB of calculated logical input.
Acquisition now reads the advisory lock at most once and falls back to
verified immutable snapshots if that read fails, including on memory
exhaustion. Acquisition then reads and verifies the candidate lock before
atomically publishing it. Independent audits verify the published lock. The
[wide acquisition metadata trials](#wide-acquisition-metadata) measure
the full lock read separately from the snapshot audit.

The first retained-copy optimization used the final candidate-lock check
for the origin recheck before publication. On ext4 over local NVMe,
copying a new retained Git snapshot in cold verification mode read one
fewer full payload than `11b1b9a1`. The medians below are from three runs
per revision and fixture with the origin already acquired. Reads are
Linux process `rchar` counters.

| Synthetic payload | Logical reads before / after | Elapsed before / after | Peak RSS before / after |
| --- | --- | --- | --- |
| 128 MiB in one file | 768.50 / 640.34 MiB | 0.411 / 0.354 s | 72.5 / 72.5 MiB |
| 128 MiB across 512 files | 769.00 / 640.76 MiB | 1.194 / 1.091 s | 77.4 / 77.4 MiB |

Snapshot identities matched across revisions. Origin hashing went from
384 to 256 MiB for both fixtures. That revision hashed the copy twice,
once in staging and once during final validation.

Acquisition now carries verified retained snapshots through lock publication.
A new copy gets one independent payload check in staging. Lock finalization
reuses that check and the verified origin while their fingerprints and exact
manifests match. Receipt-backed publication records proof for the new copy
through the existing verifier. Separate cold audits read both payloads.

The retained-source trials compare against `0e1b875c`. They use a new
destination for each acquisition and private copies of two Workshop
snapshots. The Git snapshot contains 3,812 files totaling 21.24 MB.
The row snapshot contains one 4.06 GB shard and a 223 MB manifest.
Each trial allows four verification workers and caps the disposable
metadata database at 1.5 GiB. The receipt-backed trials seed the origin
receipt before timing. The cold trials disable receipts. Both leave the
host page cache in place. Reported logical reads are Linux process `rchar`.

| Snapshot and verification mode | Storage | Logical reads before / after | Wall time before / after |
| --- | --- | ---: | ---: |
| Git, origin receipt present | NVMe ext4 | 80.10 / 57.48 MB | 19.33 / 19.43 s |
| Git, origin receipt present | Rotational ZFS | 80.04 / 57.46 MB | 3.43 / 3.62 s |
| Row shard, origin receipt present | NVMe ext4 | 16.83 / 12.46 GB | 115.75 / 108.29 s |
| Row shard, origin receipt present | Rotational ZFS | 16.83 / 12.46 GB | 119.65 / 107.62 s |
| Row shard, receipts disabled | NVMe ext4 | 24.06 / 15.31 GB | 116.68 / 86.01 s |

The Git figures are medians of three acquisitions per condition. Timings
varied on the host while the logical reads stayed consistent. Each
acquisition preserved the pinned snapshot identity. A fresh receipt-backed
process reused both Git snapshot receipts after lock publication.
The row-shard comparison uses one trial per condition. With receipts
disabled, peak RSS stayed near 78 MiB, and named SQLite scratch at
completion went from 1.08 GB to 0.81 GB. With the origin receipt present,
peak RSS was 90–93 MiB and named scratch stayed near 1.08 GB. Device reads
were below 0.1 MB in the row-shard trials. These timings characterize
warm filesystem caches on both storage types.

The verifier code change refreshes affected snapshot, release, and export
receipts on next use. Reuse immutable snapshots and prepared arrays by their
existing identities. Completed local preparation binds the execution producer
to its checkout. Finish an existing completed-preparation workflow on its
pinned checkout, or republish its build using the current producer.
[#485](https://github.com/supernovae/model-lab/issues/485)

Archive and MediaWiki acquisition now retain the verified body and seal the
derived output before publication. Using the same fixture on tmpfs, the
median retry without a transport cache was approximately 0.14 s for the
archive and 0.08 s for MediaWiki across three trials each. Both retried
without requests, and both matched the baseline payload inventory digests.
The timed retry verifies staged output and publishes it. A stop inside a
compressed stream still replays parsing from the retained body. The
[source recovery inventory](../corpus-preparation.md#recovery-by-source-adapter)
records the current replay boundary for every adapter. [#485](https://github.com/supernovae/model-lab/issues/485)

On the same 16 MiB archive fixture, a source-step retry from a finished
derivation reduced payload bytes hashed from 48 MiB to 16 MiB. A retry from
the body reduced that count from 50.74 MiB to 25.37 MiB. These counters cover
SHA-256 reads in one source-step call. They exclude extraction reads and
later verification in a separate command.

#### Wide acquisition metadata

The bounded metadata reader stores selected rows in ordered batches. A
narrow digest index shares identical batches between the acquisition lock
and snapshot manifests within one operation. The SQLite payload table uses
integer row IDs and appends new batches in input order. Verification still
checks exact input bytes, JSON validity, and row order. The batch store is
disposable scratch.

An independent acquisition-lock audit compared with `c171571f` used the
retained 4.06 GB row shard. Each snapshot has a 223 MB manifest. Receipts
were present for both snapshots before timing the warm runs. Both modes
used the host page cache.

| Verification mode | Storage | Logical reads before / after | Wall time before / after |
| --- | --- | ---: | ---: |
| Both snapshot receipts present | NVMe ext4 | 2.19 / 1.12 GB | 75.52 / 3.80 s |
| Both snapshot receipts present | Rotational ZFS | 2.19 / 1.12 GB | 75.79 / 4.04 s |
| Receipts disabled | NVMe ext4 | 9.86 / 8.80 GB | 79.75 / 6.81 s |

The warm comparison uses one baseline run and the median of three new
runs on each filesystem. The cold comparison uses one run per revision.
Warm named SQLite scratch fell from 807 MB to 222 MB. Peak RSS stayed
near 92 MiB. The same audit completed under a 384 MiB database cap on both
filesystems. A Git control with 3,812 files read about 8.4 MB on both
revisions and took about one second. The cold audit checked both payloads.
Snapshot identities matched in every trial.

A read-only parse of the full retained 4.12 GB lock covered 33 sources
and 20,719,707 selected rows in 21.67 s. It read 4.42 GB logically, used
4.15 GB of named SQLite scratch, and peaked at 25 MiB RSS. An initial
layout that stored payloads in the digest index read 70.29 GB logically on
the same lock. The final layout keeps wide payloads out of index probes.
This full-lock trial used the host page cache and timed parsing and hashing
the lock. A full audit also verifies the 33 source snapshots.

Existing lock and snapshot files can be reused after upgrading. The
changed snapshot, release, export, and tokenizer verifiers refresh affected
host-local receipts on next use. Existing completed-local-preparation
workflows can finish on their pinned checkout or republish their build with
the current producer.
[#485](https://github.com/supernovae/model-lab/issues/485)

#### Interrupted transfer and file selection

On Lab `64c87c6c`, a private copy of the retained Workshop Kubernetes
documentation repository supplied commit
`2674d5095a50d781d2f884c83973921f48c5cf28`. The Git declaration selected
1,722 Markdown files totaling 16,198,722 bytes. A `git archive` of
`content/en/docs` compressed with `gzip -1 -n` used the same selection.
The archive body was 4,213,450 bytes, and
extraction consumed 19,005,440 expanded bytes. Requests were served by
a local fixture, and the pinned bare Git repository was already cached.

Each stopped process received SIGKILL before publishing a snapshot or lock.
The body stop left 2,106,725 compressed bytes in staging. The selection
stops left 861 complete files totaling 4,470,328 bytes before retry.

| Stop | Work repeated by retry |
| --- | --- |
| Git file selection | Copied all 1,722 files again with no Git fetch. |
| Archive body transfer | Requested all 4,213,450 compressed bytes and extracted the whole selection. |
| Archive file selection | Reused the pinned compressed body with zero requests and extracted the whole selection. |

| Acquisition attempt | NVMe ext4 | Rotational ZFS |
| --- | ---: | ---: |
| Uninterrupted Git | 4.27 s | 15.83 s |
| Git retry after selection stop | 4.26 s | 17.18 s |
| Uninterrupted archive | 34.06 s | 88.88 s |
| Archive retry after body stop | 58.04 s | 88.64 s |
| Archive retry after selection stop | 52.12 s | 93.71 s |

Archive retries after the body and selection stops read 44.33 MB and
42.22 MB logically in the acquiring process, respectively. Both peaked at
20.41 MB of staged files and below 93 MiB resident on each filesystem.
At that revision, the archive copy path observed staging and synced its
resource journal repeatedly while extracting files.
A separate instrumented tmpfs run of the same archive spent 12.56 s of
13.50 s in 3,452 staging observations. Each observation walks the current
staging tree. Walking the growing tree repeatedly makes the entry visits
quadratic in the file count. These single trials measured local acquisition
and receipt work, with the host page cache left in place.

The selected file inventory digest matched across adapters. Each retry
matched its uninterrupted snapshot identity. The selected-file loss unit
is the full pattern selection for Git and the full extraction for this
compressed archive. The incomplete-body loss unit is the transfer.

In a separate NVMe fault trial, one byte of the completed archive body
changed after the selection stop. With the fixture transport unavailable,
the retry rejected the checkpoint, extracted zero files and published
neither a snapshot nor a lock. Restoring the pinned response let the retry
publish the same snapshot as the uninterrupted run.

Use the same benchmark for a repeatable synthetic comparison. The 64 MiB
tmpfs trials exercised the same boundaries through the public acquisition
path, with three clean and three interrupted trials per configuration.
The commands inject recoverable I/O faults and report completed bytes at
the stop. Archive retries also report the count and time of staging
observations.

```sh
uv run --locked --no-sync python tools/benchmark_acquisition_replay.py --interrupt-at mid-body --size-mib 64
uv run --locked --no-sync python tools/benchmark_acquisition_replay.py --interrupt-at mid-selection --size-mib 64
```

#### Pinned download suffix recovery

A local HTTP server served the retained 31,174,994-byte CPython gzip tar
archive at commit `ebf955df7a89ed0c7968f79faec1de49f61ed7cb`. It closed the
first response after delivering 15,587,497 bytes. The retry requested a
range from that offset and checked the SHA-256 of the assembled body before
extraction. The selection contains 325 reference documents totaling
6,823,267 bytes. Their inventory digest matched the clean run and the
baseline at `5109b553`.

| Storage | Retry payload before / after | Retry logical writes before / after | Retry wall time before / after |
| --- | ---: | ---: | ---: |
| NVMe ext4 | 31.17 / 15.59 MB | 38.07 / 22.48 MB | 9.11 / 8.97 s |
| Rotational ZFS | 31.17 / 15.59 MB | 38.07 / 22.48 MB | 6.65 / 6.36 s |

Each row is one pair with the file cache left in place. The server and
client ran in the same process. Retry logical reads fell from 92.2 MB to
76.6 MB on both filesystems. Clean wall times were 9.67 and 9.74 s on NVMe
and 7.07 and 7.12 s on ZFS. Local HTTP removes WAN latency from the timing.
Archive extraction still scans the pinned body. MediaWiki uses the same
transfer path and retains its existing XML replay boundary. The test suite
also covers a server returning the whole body, malformed ranges, corrupted
prefixes, and recovery of a fully downloaded body without another request.
Existing immutable snapshots are reusable after upgrading. Affected source,
release, export, and tokenizer receipts refresh on use. Finish an existing
completed-local-preparation workflow on its pinned checkout or republish
the build with the current producer.
[#485](https://github.com/supernovae/model-lab/issues/485)

#### Archive member recovery

The retained 31.17 MB CPython gzip tar archive contains 325 selected files
totaling 6.82 MB. The extractor stopped after writing member 257, with 256
members in two committed groups. On both filesystems the retry reused those
256 files (5.26 MB), wrote 69 files (1.56 MB), and kept the clean run's
snapshot identity and inventory. The older code at `2d6bb6e8` rewrote all
325 files. Neither retry used the network.

| Storage | Retry wall time before / after | Retry logical reads before / after | Retry logical writes before / after |
| --- | ---: | ---: | ---: |
| NVMe ext4 | 6.60 / 1.96 s | 76.47 / 62.97 MB | 6.88 / 1.62 MB |
| Rotational ZFS | 5.00 / 1.59 s | 76.47 / 62.96 MB | 6.88 / 1.62 MB |

These are single paired observations with the host page cache in place.
In clean acquisition and on retry, output bytes reread for hashing through
lock publication fell from 13.65 MB to zero. Peak staging on the new retry
was 38.07 MB, and peak RSS was about 89 MiB. The clean pairs were 8.57 vs
8.91 s on NVMe and 8.18 vs 8.37 s on ZFS. Signed group publication syncs
the new directory entries before recording each checkpoint. The separate
cold audit read the published files and matched the acquisition lock.

On the 64 MiB synthetic tar fixture, three retries reused the same 128
members and 32 MiB of output with zero requests. The no-cache median was
0.258 s, with the same snapshot identity as acquisition without a stop.
Gzip still has to decode earlier input. Plain TAR can seek over unneeded
payloads and ZIP can skip opening reused members.
Interrupted members and completed files in the uncommitted group are the
remaining rewrite unit.

##### Seeking over plain TAR payloads

A 1.141 GB archive fixture had a 1 GiB excluded member followed by 256
selected files totaling 64 MiB. The benchmark stopped after writing 129
files, with 128 committed. Both retries reused the verified body and 128
files, made zero HTTP requests, and matched the clean inventory digest.
The excluded bytes still count toward the expansion limit. Peak private
staging was 1.21 GB in both revisions.

| Storage | Retry time before → after | Logical reads before → after |
| --- | ---: | ---: |
| NVMe ext4 | 1.83 → 0.90 s | 1.145 GB → 39.14 MB |
| Rotational ZFS | 4.17 → 3.75 s | 1.145 GB → 39.14 MB |

Each row is one pair with file-cache eviction requested and no transport
cache. NVMe device reads fell from 1.141 GB to 35.54 MB. ZFS reported zero
device reads through the process counters for both runs, so its result
establishes logical I/O savings. Logical writes were about 33.7 MB on
both filesystems. Fresh NVMe acquisition read 2.282 → 1.209 GB logically,
including delivery of the full pinned body by the fixture. Fresh wall
times varied across runs that included body delivery and staging.

On the 118 MB uncompressed form of the retained CPython source, retry
read 120.31 → 30.30 MB logically and took 0.79 → 0.66 s. The gzip form
still read 33.42 MB and took 0.93 s in each revision. These warm observations
selected the same 325 files and matched their inventory digest.

In a separate gzip fixture with 300,325 headers and 325 selected files,
peak process RSS across clean acquisition, interruption and retry fell
from 219 to 88 MiB. Both revisions produced the same inventory and read
about 4.93 MB logically on retry. The fixture isolates retention of parsed
headers while preserving the sequential decompression cost.

```sh
uv run --locked --no-sync python tools/benchmark_acquisition_replay.py \
  --adapter archive --archive-format tar --archive-excluded-mib 1024 \
  --size-mib 64 --interrupt-at mid-selection --advise-drop-replay-cache --trials 1
```

Archive snapshots can be reused after upgrading. Affected verification
receipts refresh on use. Completed-local-preparation workflows can finish
on their pinned checkout or republish the build using the current producer.
[#485](https://github.com/supernovae/model-lab/issues/485)

#### Sequential wiki output recovery

Sequential dump selection commits after 128 selected rows, 4,096 scanned
pages, or 64 MiB of emitted JSONL. The signed receipt binds each output group
and scan position to the pinned body. On restart, the writer reads each
eligible output range once to reestablish the running hash. Earlier XML is
still decompressed and parsed. The selector skips cleaning and serializing
the pages covered by the last verified checkpoint. An invalid group drops
its output and the suffix, so selection resumes from the previous group.

A synthetic 256-page MediaWiki fixture emitted 67.18 MB of JSONL. An
interruption after page 128 left 33.59 MB of committed output. On both
filesystems the retry cleaned and wrote 128 pages, compared with 256 at
`2780c144`. Both reproduced the clean output and made zero requests.

| MediaWiki storage | Retry time before / after | Logical reads before / after | Logical writes before / after |
| --- | ---: | ---: | ---: |
| NVMe ext4 | 4.29 / 3.50 s | 213.29 / 112.58 MB | 67.27 / 33.70 MB |
| Rotational ZFS | 3.85 / 2.55 s | 213.29 / 112.58 MB | 67.27 / 33.70 MB |

These are single pairs with warm filesystem caches. Clean MediaWiki
wall times were 8.75 vs 8.74 s on NVMe and 5.78 vs 5.99 s on ZFS.
Output reads for staging and lock verification fell from 134.36 MB to
zero. The retry reads the committed output once in addition to the body
check and sequential XML scan. An independent audit reads the published
JSONL. Peak staging grew by 31 KB on the MediaWiki fixture. Attempt
receipts keep operational resource counts so the recovery path produces
the same snapshot identity as a clean run.

The synthetic unindexed Wikimedia bzip2 fixture emitted 67.19 MB. Its NVMe
retry kept 128 pages and 33.60 MB. Time fell from 6.76 to 6.23 s, logical
reads from 203.28 to 102.55 MB, and logical writes from 67.28 to 33.70 MB.
The checksum manifest and compressed body were reused without requests.
The full clean pair took 9.10 and 9.26 s. The existing indexed Wikimedia
path keeps its physical-member recovery checkpoints.

A larger synthetic MediaWiki trial on NVMe emitted 268.51 MB and stopped
after 128 of its 256 pages. The retry restored 134.25 MB and matched the
clean inventory and snapshot identity. Its wall time fell from 10.50 to
6.90 s, logical reads from 851.16 to 448.46 MB, and logical writes from
268.66 to 134.44 MB. On the clean pair, logical reads fell from 694.33 to
157.37 MB and wall time from 20.79 to 20.06 s. The fixture supplied a
157 MB gzip body from memory and the runs used warm filesystem caches.

Existing published snapshots can be reused. Affected receipts refresh on
first use. Completed-local-preparation workflows can finish on their pinned
checkout or republish the build with the current producer.
[#485](https://github.com/supernovae/model-lab/issues/485)

#### Signed pin check for a retained acquisition body

Whole-project acquisition with receipt-backed verification records the
compressed body's pin check once the private body is durable. Archive
and MediaWiki copies keep the generation observed during hashing or
verified cache copy. Wikimedia records the generation verified against
the official SHA-1 and any declared SHA-256. The local receipt binds
that generation to the exact acquisition request and lives with the
staging directory. A retry checks the signature, private ownership,
and unchanged inode metadata. A changed body or an unavailable receipt
falls back to the pin check. Cold verification and bounded source-step
admission check the bytes. Whole-project acquisition also checks the
bytes when the transport ledger enforces a staging limit.

Published pinned snapshots retain their existing reuse rules. A staging
generation created before the adapter update can supply a rechecked body
to the new generation. Derived checkpoints stay tied to their original
producer. [#485](https://github.com/supernovae/model-lab/issues/485)

On the retained 31.17 MB CPython tarball, retry followed the same
256-member checkpoint as the earlier extraction trial. Logical reads
fell from 66.37 to 35.20 MB on NVMe and from 66.36 to 35.20 MB on
rotational ZFS. Each retry reused 256 files and rewrote 69, with zero
requests and matching output bytes. Retry wall times were 0.84 and
0.81 s on NVMe, and 1.62 and 1.58 s on ZFS, one warm-cache pair per
filesystem. Gzip still scans the preceding archive bytes.

The wider Wikipedia replay selected all 17,403 eligible pages from
27,352 scanned pages across 274 indexed members of the pinned
`enwiki-20261101-pages-articles-multistream1.xml-p1p41242.bz2` shard.
The compressed input was 300,985,503 bytes and the JSONL output was
287,014,365 bytes. The previous real-shard measurements selected up to
5,000 pages. The fault was injected after the 24th eight-member
extraction commit, with three decode workers and 64 MiB of lookahead.
Both paths reuse completed plan groups and extraction groups.

Each row compares one run on `891ced21` with one run using the
signed body check. Values are baseline / signed.

| Storage | Fresh acquisition | Retry | Logical retry reads | Process-accounted storage reads on retry |
| --- | ---: | ---: | ---: | ---: |
| NVMe ext4 | 83.57 / 73.28 s | 21.72 / 21.37 s | 1.129 / 0.828 GB | 512.10 / 285.45 MB |
| Rotational ZFS | 83.18 / 87.41 s | 20.58 / 20.17 s | 1.129 / 0.828 GB | 0 / 0 MB |

Both pairs saved 300.97 MB of logical reads on retry. The retries decoded
562.43 MB, wrote about 370.16 MB logically, and made zero requests. Clean
and resumed acquisitions matched snapshot IDs within each revision.
The emitted files matched across revisions. Peak staging was about
877.67 MB and peak process RSS ranged from 279 to 293 MiB across the
complete benchmark invocations. The elapsed times are individual
observations on a shared workstation.

Run the retained-input replay with a one-source indexed Wikimedia recipe
and its original dump, SHA-1 manifest and multistream index in a private
input directory. The measured recipe used scan, selection and emission
caps of 46,000 pages, 20,000 pages and 1 GiB respectively, with a 2 GiB
expanded-body limit. The benchmark streams these files through the normal
acquisition adapter and checks public snapshot parity after retry.

```sh
uv run --locked python tools/benchmark_acquisition_replay.py \
  --wikimedia-recipe RECIPE --wikimedia-input-dir INPUT_DIR \
  --scratch-dir PRIVATE_SCRATCH --interrupt-at member-checkpoint \
  --interrupt-after 24 --wikimedia-checkpoint-members 8 \
  --workers 3 --wikimedia-prefetch-bytes 67108864 --trials 1 \
  --advise-drop-replay-cache
```

`--advise-drop-replay-cache` requests per-file cache eviction for the
inputs before the fresh acquisition and the staged files before retry.
The runner reports both logical process I/O and process-accounted
storage I/O. Per-file advice on ZFS does not establish that its ARC or
the underlying disks were cold.

#### Streaming archive staging accounting

The archive records staging growth from streamed write lengths and new paths,
with filesystem checks before extraction and at completion. A running byte
total enforces the selection cap. Intermediate resource readings are
persisted by bytes written or members opened, and live free-space floor
checks remain in the copy path for observational storage. The resource
receipts describe staging usage. The verified body and complete derivation
remain the acquisition restart boundaries.

The paired trials repacked the same pinned Kubernetes tree, stopped after
861 selected files and retried from the verified body. The table gives
wall time from single before-and-after trials against Lab `e316b428`
with the host page cache left in place.

| Attempt | NVMe before / after | Rotational ZFS before / after |
| --- | ---: | ---: |
| Uninterrupted acquisition | 65.73 / 8.78 s | 91.53 / 18.34 s |
| Started through the selection stop | 22.61 / 3.56 s | 41.56 / 9.03 s |
| Retry after the selection stop | 71.56 / 7.95 s | 92.48 / 18.00 s |

On NVMe, acquisition CPU time on retry dropped from 21.35 s to 1.42 s.
Device writes fell from 35.20 MB to 21.15 MB and logical reads stayed
near 42.22 MB.
The retry made three whole-tree observations and 18 resource journal
writes, down from 3,446 and 3,448. The selected inventory digest, the
20.41 MB staging peak, 1,918 staging inodes and 19.01 MB of expanded data
matched across revisions. Within each revision, clean and resumed snapshot
identities matched.
A repeat of the damaged-body fault rejected the checkpoint before
publication. Restoring the pinned body published the clean inventory.

On the 64 MiB synthetic archive, the three-run median after a selection
stop fell from 0.526 s to 0.290 s and whole-tree observations fell from
514 to three. The interrupted-body retry fell from 0.541 s to 0.325 s and
made one request for the pinned body in both revisions. The payload inventory
and peak staging bytes matched. A separate 72 MiB single-member tmpfs
trial stopped after writing 65 MiB. The journal retained the 64 MiB
reading and retry verified the complete member without another request.
A fresh tmpfs acquisition of 12,000 synthetic 4 KiB members in 120
directories took 3.40 s and peaked at 98.68 MB of staged files. It made
52 staging observations, including those while downloading the body.

New snapshots record the updated acquisition implementation digest.
Existing verified immutable snapshots can still be used. The source snapshot,
release and export verification authorities rotate; the independent file and
release inventory hash authorities keep their identities.

#### Wikimedia stream and member recovery

Wikimedia uses the same recovery boundary. A retry also checks a completed
download that was interrupted before promotion. On the 256-page bzip2
fixture on tmpfs, the follow-up to `b89e2ca1` reduced the three-trial median
after a halfway XML stop from 1.085 s to 0.744 s. Retry from a finished
derivation went from 0.051 s to 0.045 s. The extraction shortcut skips the
per-letter language count for ASCII pages. Output hashing shares the write
pass, and cold verification checks file and page digests in one read. The
payload digest matched across builds. Both interruption points retried
without requests and yielded identical snapshots within each build, with
and without the transport cache. Pass
`--adapter wikimedia_dump --interrupt-at mid-xml` to rerun the halfway stop.

Mid-stream replay still decompresses and parses the full input.
[#587](https://github.com/supernovae/model-lab/issues/587) tracks verified
compressed ranges, ordered checkpoints, and worker scaling on a
representative dump. Wikimedia's index marks compressed streams within
one XML document, so range extraction must preserve the shared XML
context. [Wikimedia multistream format](https://meta.wikimedia.org/wiki/Data_dumps/Dump_format#Multistream_dumps)

The [Wikimedia range planner](../corpus-preparation.md#verify-wikimedia-multistream-ranges)
validates pinned local dump and index bytes, physical bzip2 member boundaries,
shared XML context and ordered page IDs. Its metadata is proportional to the
number of compressed members. The planner emits no decoded payload. The
indexed acquisition path uses those offsets to checkpoint selected JSONL
in source order. A retry verifies the saved range plan and member outputs.
Only unfinished or damaged members need to be decoded again.
On tmpfs, three runs of the planner on 256 synthetic pages with separate
header and footer members took a median 0.75 s for 16 MiB of page text
and 1.98 s for 64 MiB. Peak RSS was about 81 MiB in both cases, including
CLI startup. These are serial planning measurements on synthetic input.

With an index declared, the 16 MiB text fixture's three-trial cold median
was 1.184 s, compared with 0.750 s for serial acquisition of the same
multistream body. Cold indexed acquisition also verifies the range plan.
After interruption following the first 100-page checkpoint, the median
retry was 0.495 s with zero requests. It decoded the remaining 156 pages,
returned 9.77 MiB of expanded data to the extractor, and peaked at
40.36 MiB of staged files while assembling the snapshot. Output digests
matched serial acquisition.

Indexed acquisition can now overlap bzip2 decoding with ordered XML
selection and commits. It uses the shared shard runner, an explicit
extra buffer budget, and the existing member checkpoints. The cold range
planner is still serial. Speculative workers write no stage files. Changing
the worker count leaves the acquisition identity unchanged.

Three trials per setting on tmpfs used a 64 MiB prefetch allowance for
three workers. The resumed run started after one of three page members
committed, with no transport cache configured. Times include range
verification on a cold acquisition. Peak staging and decoded bytes are
from the acquisition receipts.

| Synthetic page text | Cold, 1 / 3 workers | Resumed, 1 / 3 workers | Retry expanded | Peak staging, both |
| --- | --- | --- | --- | --- |
| 16 MiB | 1.192 / 0.947 s | 0.494 / 0.405 s | 9.77 MiB | 40.36 MiB |
| 64 MiB | 4.708 / 3.773 s | 1.957 / 1.608 s | 39.02 MiB | 160.83 MiB |

Both worker counts produced identical payload and snapshot digests with
zero retry requests. The benchmark process peaked at 174 / 193 MiB RSS
for the 16 MiB fixture and 458 / 514 MiB for 64 MiB, including in-memory
fixture construction and transport. Run `tools/benchmark_acquisition_replay.py`
with `--adapter wikimedia_dump --interrupt-at member-checkpoint` and
compare `--workers 1` with `--workers 3 --wikimedia-prefetch-bytes 67108864`.

The first dated English Wikipedia shard (`p1p41242`, 2026-11-01,
287.04 MiB compressed) was also replayed from pinned local files on
NVMe ext4. Each run used a fresh work root or resumed its own hard stop.
The operating system page cache was left in place. The recipe capped
selection at 5,000 pages and scanning at 24,000. The selected prefix used
82 page members and produced 83.96 MiB of JSONL. The interrupted runs
received `SIGKILL` after the 25th member commit. [Dated dump inventory](https://dumps.wikimedia.org/enwiki/20261101/)

| Real shard, one run per setting | 1 worker | 3 workers, 64 MiB prefetch |
| --- | --- | --- |
| Cold acquisition | 56.67 s, 185 MiB peak RSS | 46.26 s, 199 MiB peak RSS |
| Time to hard stop, including startup | 35.09 s, 154 MiB peak RSS | 35.29 s, 164 MiB peak RSS |
| Resumed acquisition | 19.42 s, 174 MiB peak RSS | 13.53 s, 193 MiB peak RSS |
| Retry expanded bytes | 237.92 MiB | 245.63 MiB |
| Peak staging, completed attempts | 455.89 MiB | 455.89 MiB |

All four completed attempts had identical snapshot and payload digests
and the same ordered page and revision IDs. Both resumed without
transport requests. Three workers expanded about 7.7 MiB of additional
input speculatively near the selection boundary. Cold range verification
and per-member commits remain part of the elapsed time. Parallel
decoding stays opt-in because the improvement and memory cost depend on
the input and storage. The [wider-selection replay](#signed-pin-check-for-a-retained-acquisition-body)
used this shard on NVMe and rotational storage.

The #590 review measured 3.3 to 3.5 s in serial XML selection on a
160-member synthetic dump. Three workers reduced total time from about
7.4 to 6.1 s, and eight workers gave no further measured gain. Bounded
process-based XML selection and shared commits for consecutive extraction
members remain unmeasured at production scale. [Performance review](https://github.com/supernovae/model-lab/pull/590#discussion_r4688320386) · [recovery matrix](../corpus-preparation.md#recovery-acceptance-batches)

Indexed acquisition now checkpoints whole-dump verification every 64
physical members. Each receipt binds the dump and index digests, range
bounds, and XML context at the group boundary. The temporary payloads
are range metadata. A retry uses the signed body proof or checks both
dump pins in one pass. The planner uses the checked body generation
and reads the entire index. It can restore the parser with the bounded
XML header and skip decoding verified groups. The public range planner
continues to run read-only.

On the same 287 MiB official shard, a single-worker acquisition took
50.38 s from a fresh work root. A retry after `SIGKILL` following two
64-member verification commits took 37.38 s. It reused two of five
groups, avoided 539.88 MiB of decompression, and made zero transport
requests. Both runs used about 185 MiB peak RSS and 455.96 MiB of logical
staging. Snapshot, payload, and ordered page and revision IDs matched.
The plan digest also matched the earlier continuous scan. The files were
local on NVMe with the operating system page cache left in place.

On tmpfs, three trials on 16 MiB of synthetic page text stopped after
the first group of a 130-member dump. An 8-page selection took a median
0.422 s cold and 0.234 s on retry. Selecting all 256 pages took 1.160 s
cold and 0.974 s on retry. Both selections matched their uninterrupted
snapshot digests with zero retry requests. Run
`tools/benchmark_acquisition_replay.py --adapter wikimedia_dump --interrupt-at plan-group`
with `--selected-pages 8` or `--selected-pages 256` to reproduce the fixtures.

Across five retries of the 8-page fixture, passing the checked dump to the
planner reduced full-body hash reads from 17,163,290 to 8,581,645 bytes
per attempt. Plan and payload digests matched the two-pass baseline.

On a cold indexed acquisition, Lab now stages the selected prefix as
verification groups commit. A later verification failure prevents
snapshot publication. An interruption after staging a member preserves
that output even if the full range plan is unfinished. Selection and
verification batches still run in order. The whole-dump validation cost
therefore remains part of the successful acquisition time.

Three paired trials per setting on the 16 MiB synthetic fixture measured
the wall time to the first committed extraction member and to a completed
acquisition. The baseline completes the range plan before extraction.

| Selection | Workers | First member, baseline / prefix | Total cold, baseline / prefix |
| --- | ---: | ---: | ---: |
| 8 pages | 1 | 0.397 / 0.203 s | 0.418 / 0.417 s |
| 256 pages | 1 | 0.393 / 0.202 s | 1.159 / 1.171 s |
| 8 pages | 3 | 0.396 / 0.203 s | 0.413 / 0.411 s |
| 256 pages | 3 | 0.399 / 0.204 s | 0.839 / 0.846 s |

The committed prefix was available about twice as early. Total cold
times differed by at most 12 ms. Payload digests matched at both worker
counts. The full-selection fixture used 29,425 more logical staging
bytes for the member range metadata in the receipts. The replay tool's
`median_cold_first_member_seconds` reports this checkpoint latency.

On the pinned 287 MiB English Wikipedia shard, time to the first durable
extraction member was 26.57 s on the baseline and 7.19 s with prefix
staging. Total acquisition was 50.40 and 48.68 s. Those are single runs
with one worker and local inputs on NVMe. Peak RSS was 193 and 195 MiB.
Plan digest, payload bytes, and ordered page and revision IDs matched.

Indexed acquisition can also send verified members to the process runner
for XML parsing. `--wikimedia-prefetch-bytes` bounds decoded lookahead.
`--wikimedia-parse-bytes` bounds candidate JSONL across the active worker
window. The coordinator applies the remaining limits in order from row
positions and writes the selected member receipts. Candidates stay in
memory. An exhausted candidate budget or a speculative parser error leads
to ordered serial extraction if that member is still required. The shared
runner's process workers exit when the coordinator dies.

Three trials per selection on the 16 MiB synthetic fixture used three
workers and a 64 MiB decode budget, with a 64 MiB candidate budget for
process parsing. The replay tool stopped after the first verification group.

| Selection | Cold, threaded / process | Retry, threaded / process | Peak process-tree RSS, threaded / process |
| --- | ---: | ---: | ---: |
| 8 pages | 0.412 / 0.645 s | 0.223 / 0.465 s | 157 / 317 MiB |
| 256 pages | 0.871 / 1.226 s | 0.674 / 1.024 s | 157 / 328 MiB |

RSS is the sampled sum across the benchmark and its children, including
fixture construction and shared pages. Snapshot digests and staging
bytes matched. The short batches took longer with process startup and
candidate transfer. Run `tools/benchmark_acquisition_replay.py` with
`--adapter wikimedia_dump --interrupt-at plan-group --workers 3`,
`--wikimedia-prefetch-bytes 67108864`, and compare
`--wikimedia-parse-bytes 0` and `--wikimedia-parse-bytes 67108864`.

On the pinned 287 MiB English Wikipedia shard, three process workers
finished the cold acquisition in 40.63 s versus 43.73 s with threaded
decode. The first extraction checkpoint took 11.57 s versus 7.52 s.
Sampled process-tree RSS was 590 versus 205 MiB. Both runs used 455.97 MiB
of peak logical staging and produced the same snapshot, payload, and
ordered page and revision IDs. These are single runs on NVMe with local
inputs. Process parsing stays opt-in because startup and candidate transfer
costs vary with member size, and the larger run used more host memory.

Indexed extraction can group consecutive members into a single JSONL
payload and receipt. A retry verifies the payload hash while copying it
to the staged snapshot. A failed receipt discards the provisional copy
before rebuilding its group. This leaves the hash check and atomic
publication in the existing stage store.

On the 287 MiB English Wikipedia shard, one cold NVMe run per setting
compared single-member commits with groups of up to eight. Acquisition
made 1,217 and 720 `fsync` calls and used 357 and 73 peak staging inodes.
The first durable extraction commit took 11.31 and 13.41 s. Total times
were 54.85 and 51.33 s. Snapshot, payload, and ordered page and revision
IDs matched. The single-member default retains the finer recovery unit.

On tmpfs, three retries per setting on the 16 MiB synthetic fixture
started after the same eight extracted members were committed. Median
retry time was 0.934 and 0.901 s, with 876 and 148 `fsync` calls. In both
settings, verification shared the copy of 1,053,781 committed payload
bytes. These timings do not characterize rotational storage.

A separate hard stop before publishing the second eight-member group
kept the first group, rebuilt eight uncommitted members, and decoded one
new member. The retry made zero transport requests and produced the same
snapshot as a fresh single-member run. The replay tool accepts
`--wikimedia-checkpoint-members` for grouped extraction measurements.

To reproduce the adapter-upgrade recovery case in
[#591](https://github.com/supernovae/model-lab/issues/591), an indexed fixture
was stopped with SIGKILL after the body was committed and before extraction.
Each retry used a new adapter identity. The fixture had 32 MiB of generated
text, a 17,121,236-byte compressed body, and local HTTP fixtures without a
transport cache. On NVMe, the baseline at `5ef6af68` made three requests.
The retry that moved the verified body made only the index request. At the
start of extraction, combined compressed bodies across staging generations
occupied 34,242,472 bytes on the baseline and 17,121,236 bytes with reuse.
One run per case took 1.466 and 1.345 s respectively. A separate run with an
altered older body fetched the dump again and left that older body intact.
All three snapshots had the same digest. These timings use local fixtures.

## Relational Knowledge Microlab

Keep named recipes and study outputs in Workshop. Start with deterministic
miniature worlds with known entities, rules and answers. Add bounded
astronomy data and software metadata or AST-derived dependency and type
relationships to test transfer. Use the same small architecture, paired
seeds and fixed evaluation inputs. Run separate studies matching training
tokens, source-information coverage and measured compute. Lab comparisons
record declared training-data changes and require identical held-out
inputs and evaluation protocols.

Use ordinary natural language with random packing as the baseline and
the same bytes with coherent packing as the first comparison. Then add
relational serialization, graph traversal, hierarchy and factorization,
executable mechanisms and trajectories, and a mixed curriculum as their
operators land. Evaluate direct and inverse recall, held-out entities and
combinations, multi-hop composition, rule application, counterfactuals,
overrides, boundary conditions, calibration, transfer, expression, and
forgetting. Use exact answers, executable outcomes or formal checks where
available. Keep semantic families intact across training and evaluation,
and keep an untouched final evaluation for a chosen representation.
Report learning effectiveness per parameter, token and compute with
negative results. Use existing instrumentation for interference or gradient
studies when it supplies a valid measurement. Promote a representation to
a foundational Workshop recipe after replicated evidence and measured
pipeline costs.

## Delivery order and cutover

1. Measure replay through [#985](https://github.com/supernovae/model-lab/issues/985),
   [#986](https://github.com/supernovae/model-lab/issues/986) and [#987](https://github.com/supernovae/model-lab/issues/987).
   [#450](https://github.com/supernovae/model-lab/issues/450) records earlier work on metadata and verification.
2. Introduce shared artifacts and reference releases with planning,
   retention and source/lineage inspection. [#567](https://github.com/supernovae/model-lab/issues/567)
3. Add annotation, selection and duplicate evidence, and seal token segments
   for referenced and contiguous loading. [Sidecars #568](https://github.com/supernovae/model-lab/issues/568) ·
   [Schedules #569](https://github.com/supernovae/model-lab/issues/569)
4. Ship coherent packing, then structured adapters and relational
   compilation. Start the microlab with the packing comparison.
   [Packing #570](https://github.com/supernovae/model-lab/issues/570) ·
   [Relational compiler #571](https://github.com/supernovae/model-lab/issues/571) ·
   [Workshop #118](https://github.com/supernovae/kybern-workshop/issues/118)
5. Add hierarchy and factorization, then bounded symbolic and procedural
   compilation. Expand microlab arms as each lands. After sidecars and
   structured records exercise the operator contracts, add the authorized
   command extension independently. [Factorization #572](https://github.com/supernovae/model-lab/issues/572) ·
   [Procedural compilation #574](https://github.com/supernovae/model-lab/issues/574) ·
   [Command extension #573](https://github.com/supernovae/model-lab/issues/573)

Land machine-readable inspection and current documentation in every
increment. The dashboard shows typed inventory, direct artifact dependencies,
representation counts, and paginated assertion and duplicate evidence.
Indexed browser queries authenticate a host-local proof and open the selected
SQLite index read-only. Conventional release pages check the digest of each
control file they open and show source rights, sidecar pins, published duplicate
decisions and recorded run references. The CLI remains the entry point for
full release verification and cold index scans. Saved serialization comparisons
can be inspected without encoding again. Run manifests pin base and additive
mixture lineage and the recipe digest. Pinned study declarations connect
repository recipes and published development results to native evaluation and
run records. The same bounded reader serves the dashboard and CLI.

Each format change switches all readers and writers together and names
the artifacts to rebuild. Reuse verified transport and snapshots where
their contracts still match. Keep existing runs on their pinned
revisions. Plan one coordinated rebuild of normalized artifacts and
releases when the shared reference layout changes. Refit a tokenizer only
when its sample or fit inputs change, and rebuild token segments when
serialized bytes or encoding behavior change. Rebuild schedules and
prepared views when their contracts change. Report the rebuild cost
before switching Workshop recipes.

Use the existing connected Corpus recipe test and the smallest focused
tests for drift, corrupt data, budget refusal, concurrent publication,
protected pruning, worker-count determinism and recovery. Every delivery
must preserve ordinary Corpus preparation and small local training.
