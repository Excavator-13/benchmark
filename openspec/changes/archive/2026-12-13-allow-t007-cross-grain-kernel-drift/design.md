## Context

`_previous_evidence` in `published_graph_comparison/stages.py` compares the preceding run's full runtime dictionary with the current runtime. `run_cost_sample` uses that result before launching any sample. `_require_decision` rebuilds the same evidence when checking a saved cost decision. The two observed platform strings are `Linux-5.4.0-182-generic-x86_64-with-glibc2.35` and `Linux-5.4.0-126-generic-x86_64-with-glibc2.35`.

## Goals / Non-Goals

Keep the exception local to preceding-granularity evidence and make it reproducible from the saved and current runtime identities. The run, preflight and checkpoint identity formats remain as recorded by their producers.

## Decisions

- Keep the existing exact-match path. On a mismatch, compare every non-platform runtime field exactly. Recognize the Linux platform format with a release and an identifiable architecture and libc suffix. Compare the complete non-release portions and preserve the previous and current release values. Treat ambiguous formats as incompatible. Releases like `5.4.0-182-generic` contain hyphens, so splitting at a fixed hyphen index would lose part of the release.
- Apply the comparison inside `_previous_evidence` with the existing receipt checks. Return the existing evidence payload for exact matches. Add the release pair to the evidence only when the exception is used, so the existing decision digest and `_require_decision` comparison bind the new field and exact-match saved decisions remain readable.
- Reuse the current runtime identity and preceding run's saved `runtime.platform`. The saved preflight already binds the preceding run and records that platform. The current granularity continues to use its own exact run identity for preflight and all subsequent stages.

## Risks / Trade-offs

- The stored platform value is a composite string. Verify the observed cloud pair and rejection cases for architecture, libc, non-Linux and malformed values before enabling the exception.
- Host kernel differences can affect timing. Each granularity projects costs from its own samples against the existing cumulative ledger.

## Migration Plan

Use the current frozen protocol bytes, existing batch ID, completed r0 receipts and cumulative ledger. After implementation, archive and research acceptance, repeat Region preflight and cost sampling under the original Region identity. A subsequently changed Region identity remains subject to the existing same-granularity checks.
