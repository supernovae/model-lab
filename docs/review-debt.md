# Review debt audit: November 28 to December 6, 2026

The fastest way to shrink review is to check more of the real handoff and less
of the test machinery. In this sample the most common miss was correct-looking
code that failed at another entry point, backend, artifact consumer or resume
boundary. Unused code was real, but was not the largest source of review work.

## Sample and counting

- Cohort: the latest 100 Model Lab PRs by creation time as of December 6,
  16:24 UTC, [#746](https://github.com/supernovae/model-lab/pull/746) through
  [#879](https://github.com/supernovae/model-lab/pull/879), inclusive of actual
  PRs only. All 100 were merged by extraction. Source scan: 462 production
  Python files at main commit `62d1d99e`.
- GitHub review submissions, inline threads, general comments and PR commits
  were read for all 100. The bot left 60 reviews and 80 inline threads across
  26 PRs; also present were three other review submissions and seven general
  comments. This is bot coverage, not a defect rate for all 100. Review bodies
  and commit histories corroborate dispositions; they are not counted again.
- Count the leading concern in each actionable inline thread, once per underlying
  condition within a PR. Five repeated/overlapping findings and two pure
  observations were excluded, yielding 73 categorized findings. For a practical
  trigger, **three distinct PRs** in a future window calls for a named disposition:
  existing check, new invariant, scoped experiment, or explicit reviewer
  judgment. Count finding opportunities, not minutes or prompt-credit savings.
- Looked at commit chronology and named feedback fixes. Four commit titles in
  three PRs explicitly matched review/feedback/follow-up; this is only a lower
  bound. For example, [#828 at 9abd3be4](https://github.com/supernovae/model-lab/pull/828/commits/9abd3be41f07c2d12f140a896189dbe7a93578f6)
  and [#832 at 31f54576](https://github.com/supernovae/model-lab/pull/832/commits/31f545768de3375f0c9706a5ba4afd4315e6e685)
  close concrete review findings. The [#846 re-review](https://github.com/supernovae/model-lab/pull/846)
  confirms a fix even without a review-labeled commit title. A squash or later
  CI pass alone does not establish why a change was made.
- Re-run the cohort selection with the GitHub pull list sorted by creation
  time, 100 per page; bind the audit time and paginate review, comment, commit
  and review-thread connections. Join CI on exact head SHA where possible,
  otherwise the PR head branch and time window. Record cancellations separately.
  Inspect failed **job** logs, not only conclusions or latest reruns. Do not
  infer unreviewed PRs had no findings or store whole logs in the repository.

## Ranked findings

| Cluster | Findings / distinct PRs | Disposition and evidence |
| --- | ---: | --- |
| Behavioral contracts and cross-path parity | 25 / 16 | Use a production writer/loader pair, real public consumer, and one decisive refusal. A toy receipt can be valid in ways the actual writer is not. Check train/eval and fresh/resume only where they can diverge. See [#832 train vs eval](https://github.com/supernovae/model-lab/pull/832#discussion_r4774749436), [#857](https://github.com/supernovae/model-lab/pull/857), and [#879 native producer](https://github.com/supernovae/model-lab/pull/879). Ruff now rejects ambiguous multi-statement refusal scopes; 12 existing scopes were narrowed, without adding a pytest job. |
| Resource cost and accelerator behavior | 18 / 12 | Measure bytes, calls, allocations or peak memory at the owning seam before introducing a threshold. CPU CI covers deterministic operation counts, not device dispatch, host-to-device overlap or peak VRAM. The latter remains a reviewer judgment backed by a relevant benchmark. See [#822](https://github.com/supernovae/model-lab/pull/822), [#847](https://github.com/supernovae/model-lab/pull/847), and [#854](https://github.com/supernovae/model-lab/pull/854). |
| Docs and advertising drift | 13 / 5 | Keep the existing docs index, link, anchor and command syntax checks; run them earlier, not twice. Link to the owning capability table or code-backed output instead of retyping thresholds in multiple guides. Claims such as hardware support or the right recommendation for a given run still need a human or measured capability receipt. See [#836](https://github.com/supernovae/model-lab/pull/836) and [#853](https://github.com/supernovae/model-lab/pull/853). |
| Repeat work or duplicate implementation | 6 / 6 | Use one owner and observe work at the I/O boundary. The existing [#875](https://github.com/supernovae/model-lab/pull/875) regression now checks a single physical hash per watched array for cold/first use, zero on warm reuse and a fresh hash on same-size mutation. Reuse shared host detection and directory sync; no global similarity gate. Correct distinct contracts can look alike. See [#832](https://github.com/supernovae/model-lab/pull/832), [#858](https://github.com/supernovae/model-lab/pull/858), [#859](https://github.com/supernovae/model-lab/pull/859). |
| Terminal, resume and partial outcome semantics | 5 / 5 | Explicit status from the producer, not inferred from presence of a seal or fresh-looking counters. Paper reports now surface failed, interrupted, completed or unknown using the sealed outcome; existing trainer/resume and export fixtures verify the path. Metric stream integrity is a separate producer/consumer problem; a sealed manifest alone still does not bind metric bytes. See [#848](https://github.com/supernovae/model-lab/pull/848), [#855](https://github.com/supernovae/model-lab/pull/855), and [#878](https://github.com/supernovae/model-lab/pull/878). |
| Dead config, flags and symbols | 3 / 3 | Default Ruff already catches common unused locals/imports, not unused module constants or no-op accepted options. A read-only scan surfaced two unique private literal names with no reads, both removed after a tracked-reference check. Test behavior for user-visible options; do not globally flag all unused parameters (many are framework signatures) or delete a state field on a textual scan. See [#824](https://github.com/supernovae/model-lab/pull/824), [#846](https://github.com/supernovae/model-lab/pull/846), and [#864](https://github.com/supernovae/model-lab/pull/864). |
| Scientific interpretation and comparison fairness | 2 / 2 | Enforce exact pairs, data and prompt parity where declared. Whether an interval is useful or a prompt intervention is scientifically fair remains judgment, not a lint. See [#856](https://github.com/supernovae/model-lab/pull/856) and [#860](https://github.com/supernovae/model-lab/pull/860). |
| Formatting already enforced | 1 / 1 | Keep Ruff; run it before asking for review. No pytest duplicate. See [#824](https://github.com/supernovae/model-lab/pull/824). |

The 37 findings in the contracts, duplication, outcome and formatting buckets
are the first candidates for cheaper feedback. This is an opportunity count,
not a prediction that the checks in this change would have caught all 37.

The source scan found three identical multi-statement module-function bodies
after ignoring docstrings. Two repeated real implementation (host identity and
directory durability) were unified; the third was two lazy wrappers around the
same existing hash implementation. That is not two hash implementations. The
scan is deliberately not a merge gate: AST similarity does not diagnose
re-indexing, repeated scans across call boundaries, or intentional polymorphism.

## CI cross-check

144 attributable PR workflow runs across 99 head branches: 113 passed,
21 were canceled, 10 failed. A canceled superseded run is not a code failure.
Ten failed job logs separate into four repeats of one dashboard test
([example](https://github.com/supernovae/model-lab/actions/runs/46497919864)),
two tiered Engram resume hash mismatches, two outcomes from one multiprocessing
test (missing file and empty queue), one missing docs index entry
([#858](https://github.com/supernovae/model-lab/actions/runs/47573206782)), and one
legacy project-name failure. These are five affected test families and six
observed failure signatures, not ten unrelated defects. This historic sample
does not prove the multiprocessing failures are still present or safe to skip.

Of the eight latest failed scheduled nightlies inspected, six were one
standalone export mismatch fixed by [#876](https://github.com/supernovae/model-lab/pull/876);
the other two involved older native preparation timeouts and one training
assertion. The first fixed nightly is tracked in [#474](https://github.com/supernovae/model-lab/issues/474).
The docs index check did real work here; the full PR staging/model checks did not
help find that missing entry. Selective docs workflow routing is a separate change,
not a change to required checks or nightly coverage in this work.

## What was made cheaper

- Keep all 10 tokenizer sampling scenarios and the real parallel equivalence and
  restart paths. Remove 10 repeated multi-worker launches from tests for quota,
  seeds and metadata that can use the same cheaper algorithm. Paired local serial
  run: 25.67 to 6.17 seconds. Injecting a lost worker result or dropping a serial
  candidate still failed the intended test. These are local results, not GitHub
  runner estimates.
- Remove a repeated two-arm training test by asserting exact effective seeds and
  masked delta evidence in the existing installed CLI smoke. The separate
  no-override behavior and validation failures remain covered. The removed test's
  isolated call took 3.29 seconds, not counting shared import/setup.
- Do not add a suite to test Python, PyTorch or Ruff behavior. Keep a boundary
  test when it proves something the tool alone cannot: for example, an installed
  command must not import a heavy backend, open credentials or start a worker to
  display help. Use a deliberate bad artifact or setup to show the assertion can
  actually fail. See [test feedback](test-speed.md) for the existing runners.
