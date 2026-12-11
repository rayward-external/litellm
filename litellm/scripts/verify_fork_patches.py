#!/usr/bin/env python3
"""
Verify that every patch recorded in .github/fork-patches.txt is still present.

This is the "daily-patch-verify" the manifest's own header has described since
it was created, and that (until this script) nothing implemented -- see
rayward-internal/llm-gateway-infra#694. A -X theirs upstream sync can silently
drop a fork-only hunk with zero merge conflict (git's 3-way merge just loses a
change that never conflicts textually with the surrounding diff); this script
is the only thing standing between that and the patch being gone with no
signal, exactly like the digest-pin drift that broke the image build from
2026-08-30 to 2026-09-02 (rayward-external/litellm#239) -- the manifest row
for that patch was PRESENT and asserted the pin was present, and it was: the
literal digest had just gone stale relative to the ARG default it shadows,
and nothing compared the two. Presence-only is exactly the failure mode this
script must not repeat, so read the "Row kinds" note below before assuming a
plain grep is enough.

Manifest format (.github/fork-patches.txt):

    <file>[ / <file> ...] | <pattern> | <description>

  - <file> is repo-relative. Multiple files separated by " / " means the
    pattern must be found in at least one of them (used by rows that
    describe the same fact landing in several budget files at once).
  - <pattern> is matched two ways, either of which counts as present:
      1. as a literal substring (handles the common case: most patterns are
         literal source-code fragments, and several contain unescaped
         regex metacharacters -- '(', '.', '[' -- that were written with
         literal intent, e.g. row `py.detach(f)` in gil.rs, where an
         unescaped '(' turns "detach(f)" into a *regex group* that no
         longer requires the literal parens. Trying the literal substring
         first means a mis-escaped-as-regex pattern still gets credit
         for the literal code it names.)
      2. as a Python regex (MULTILINE, deliberately NOT DOTALL -- see
         pattern_present), for the handful of rows that deliberately use
         regex features (`^`/`$` anchors, `\\(`/`\\)`/`\\.` escapes for
         literal parens/dots, an explicit `[\\s\\S]` where a row really
         must span lines). Invalid regexes (unbalanced parens/brackets that
         were meant as literal code, e.g. `expect(...).toEqual([])`) fall
         back to the literal check only.
    A pattern of exactly `N/A` marks a row that has no local, greppable
    artifact to check -- see "Row kinds" below -- and is always skipped.

Row kinds (why this is not a blanket "grep every row" script):

  1. Current-assertion rows (the majority): the pattern must be found in
     the named file(s) *right now*. A miss here is exactly the "patch
     reverted to vanilla" failure this script exists to catch, and it
     fails the run.

  2. Ratchet-log rows: every row whose file(s) all end in `-budget.json`
     (ruff-strict-budget.json, type-discipline-budget.json,
     basedpyright-code-budget.json, test-quality-budget.json). These
     files hold live numeric ceilings that a separate, pre-existing gate
     (scripts/ruff_strict_gate.py and siblings, wired into
     test-linting.yml) ratchets on every PR; fork-patches.txt rows for
     them are a chronological changelog of past hand-raised ceilings, not
     a claim that stayed true. Measured directly against this tree
     (2026-09-02): the manifest's three most recent "C901" rows read
     319 -> 318 -> 314 in that order, while ruff-strict-budget.json's
     actual current C901 limit is 311 -- lower than every one of them,
     because `make lint-budget-update` ratchets a rule down whenever the
     branch's own count improves, silently, with no manifest row. A
     literal-match requirement here would be permanently and correctly
     red on ~30% of the manifest (56 of 198 rows) for values that were
     never wrong. These rows are still parsed and their file(s) are
     confirmed to exist (catches a renamed/deleted budget file), but
     their pattern is not matched. Their own currency is enforced by the
     ratchet gate they describe, not by this script.

  3. Historical / superseded rows, marked `N/A`: narrative incident
     write-ups (a "file" field that is actually an event title, e.g.
     "2026-08-05 sync merge corruption (12 files, ...)") and individual
     rows superseded by a later row recording the same fact's current
     value (e.g. a cryptography floor bumped from >=49.0.0 to >=50.0.0
     got its own later row; the earlier one is kept for audit trail and
     marked N/A rather than deleted). Skipped, loudly, in the summary.

Phase 2 -- digest pins must not be STALE, not merely present:

  Presence is necessary but not sufficient for one whole class of row. The
  fork replaces upstream's `FROM $LITELLM_BUILD_IMAGE` indirection with a
  literal `FROM <image>@sha256:<digest>` so OpenSSF Scorecard's
  PinnedDependencies check passes. A literal pin is not a variable
  reference, so when an upstream sync bumps the `ARG ..._IMAGE` default the
  literal `FROM` stays behind and nothing compares the two. The row keeps
  asserting "a pin is present" -- and it is; it is just the WRONG pin.

  That is what made the image unbuildable 2026-08-30 -> 2026-09-02: the ARG
  moved to a wolfi-base with glibc 2.44 for its new python3.13 while the
  literal FROM stayed on glibc 2.43 (rayward-external/litellm#239). It is
  not a one-off: this phase's first run found the SAME drift live and
  undetected on the `ui-builder` stage of Dockerfile,
  docker/Dockerfile.database and docker/Dockerfile.non_root -- upstream
  moved `ARG UI_BUILD_IMAGE` to node:24.19-alpine3.24 on 2026-08-04 (commit
  487074f602, "move the Admin UI toolchain to Node 24"; the dashboard's own
  package.json now declares `engines: {"node": ">=24.14.1"}`) while the
  literal FROM stayed on node:20.18-alpine3.20.

  So phase 2 compares, for every Dockerfile the manifest names, each
  literal `FROM <ref>@sha256:<digest>` against the `ARG` default it
  shadows, matching the FULL reference (name, tag AND digest -- the node
  drift above changed the tag too, so a digest-only comparison keyed on an
  exact repo:tag string does not even pair the two lines up). Stage names
  map to the ARG upstream's un-patched `FROM $VAR` would have used; any
  other stage falls back to matching on the image name with its tag
  stripped. REQUIRED_PINNED_DOCKERFILES makes the phase non-vacuous at file
  level, and EXPECTED_LITERAL_PIN_STAGES does it at STAGE level: every
  (file, stage) the fork deliberately pins must still BE a literal pin, so
  reverting a single stage to `FROM $VAR` fails instead of quietly dropping
  out of the comparison.

Usage:
    python3 litellm/scripts/verify_fork_patches.py

Exit status: 0 if every current-assertion row's pattern was found, every
referenced file exists, and every literal digest pin still equals the ARG
default it tracks; 1 otherwise, with every failure listed.
"""

from __future__ import annotations

import os
import re
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MANIFEST_PATH = os.path.join(REPO_ROOT, ".github", "fork-patches.txt")

# --- Phase 2: literal digest pin vs ARG default ------------------------------

# Dockerfiles that MUST be covered by the pin check. Listed explicitly so the
# phase cannot go vacuous if a manifest row is dropped, a file is renamed, or
# the FROM/ARG regexes stop matching. These are the five that carried the
# 2026-08-30 drift (rayward-internal/llm-gateway-infra#694);
# docker/Dockerfile.non_root is checked too when the manifest names it (all
# four of its stages are now literal-pinned), but it is not required here
# since it is a non-root variant of Dockerfile, not one of the five originals.
# Rows currently marked `pattern = N/A` (never checked). Pinned so that
# silencing a LIVE row by flipping its pattern to N/A -- the cheapest possible
# way to make this script green without fixing anything -- shows up as a diff
# to this number and has to be argued for in review.
# 2026-10-10 sync: +4 for the deploy/lens/Dockerfile (x2) and
# litellm-rust/crates/traces/src/otlp/span.rs rows flipped to N/A when
# upstream's #45529 Lens-service refactor deleted those files outright,
# plus the new litellm-rust/Cargo.lock regenerate-lockfile row (same
# recurring class as the 2026-09-13/09-24/10-06 rows).
# 2026-10-12 sync: +6 rows flipped to N/A when upstream deleted the
# jest-based tests/proxy_admin_ui_tests/ui_unit_tests project (replaced by
# vitest co-located under ui/litellm-dashboard, which already overrides
# ws/brace-expansion and has no ts-jest/handlebars dependency) and the
# npm-based tests/pass_through_tests project (replaced by pure-Python
# tests/pass_through_unit_tests/, with no @google-cloud/vertexai JS
# dependency to need a protobufjs/brace-expansion override for).
# 2026-10-16 sync: +1 for the gemini_passthrough_logging_handler.py row
# flipped to N/A when upstream rewrote _build_complete_streaming_response
# around GeminiSseChunkParser, eliminating the GeminiModelResponseIterator/
# Any construction that row's pattern protected.
# 2026-10-16 security sweep: +1 for the .github/dependabot.yml row recording
# the removal of its two dead npm ecosystem entries (tests/pass_through_tests,
# tests/proxy_admin_ui_tests/ui_unit_tests) -- the row documents a deletion,
# so it has no current-state pattern to check.
# 2026-10-17 sync: +1 for the azure_ai additive-reasoning row, superseded by
# upstream's own XAIChatConfig.fold_reasoning_tokens_into_completion.
# 2026-10-24 security sweep: +3 -- the osv-scanner.toml braces/GHSA-vfj7-8cjw-p6xm
# row flipped to N/A (its ignore is unused now, condition met), plus two new
# removal-tracked rows with no current-state pattern to check: the ctutils
# Cargo.lock bump and the tests/e2e/ui/package-lock.json dev-dependency bump.
# 2026-10-25 sync: +2 -- the deepseek reasoning_effort row flipped to N/A,
# superseded by upstream's own fix (BerriAI/litellm#38736), plus a new
# N/A row recording the #1131 code-scanning alert dismissal.
# 2026-10-28 security sweep: +1 for the spend-logs-guard.yml row recording
# the #1135 Scorecard DangerousWorkflowID alert dismissal, plus +3 for the
# crypto-bigint, rsa and deepmerge REPORTED-no-patch dependency rows, plus +1
# for the dnspython REPORTED-sandbox-blocked row.
# 2026-10-30 sync: +5 -- the mcp_server_manager.py mutable-ok row, the
# command-r-plus-08-2024 cohere test row, the diskcache osv-scanner.toml row,
# and both filelock python_version-split pyproject.toml rows flipped to N/A,
# each superseded by upstream dropping/reshaping the code they tracked.
# 2026-10-30 sync (2): +1 -- the old _translate_legacy_thinking_for_adaptive_model
# duplicate's row flipped to N/A after the duplicate itself was deleted in favor
# of the shared AnthropicModelInfo helper (see that row's own text).
# 2026-10-31 security sweep: +1 -- the osv-scanner.toml GHSA-qwgh-2vcv-g2f7
# (block-buffer) row flipped to N/A after a live scan stopped flagging it and
# the IgnoredVulns entry it described was removed.
# 2026-11-06 sync: +1 for the new router_python_core.py SYNC BOUNDARY row,
# a narrative note about where this sync stopped with no current-state
# pattern to check.
# 2026-11-08 sync: +9 for the router_python_core.py rows, flipped to N/A
# once upstream deleted that file outright (the rust core is now the only
# router core), leaving those rows nothing left to grep-check.
# 2026-11-08 sync: +1 for the vscode-extension @azure/msal-node override row,
# flipped to N/A once @vscode/vsce's own @azure/identity dependency bumped its
# msal-node floor past the override's target.
# 2026-11-10 sweep: +4. +1 new osv-scanner.toml cleanup row (removing 15
# unused filelock IgnoredVulns entries has no single greppable pattern of its
# own); +3 for the GHSA-567q-5qvw-pf92, GHSA-9vhv-jxww-xfm5 and
# GHSA-2g95-wg33-c5x2 rows, flipped to N/A because that same cleanup removed
# the IgnoredVulns entries they asserted (filelock's python >= 3.11
# resolution is already past the 4.2.1 fix those entries were waiting on).
# 2026-11-16 sweep: +3. The GHSA-gcqx-w48m-w2h4 ignore's two live-canary rows
# (2026-11-10, 2026-11-14) flipped to N/A, plus the new removal row itself:
# osv-scan reported the entry unused, since jest-config/deepmerge is gone
# from every lockfile in the tree, not just the retired root package.json.
# 2026-11-16 sync: +1. tests/unit/proxy/test_budget_reservation.py's
# AsyncMock row flipped to N/A -- REMOVAL CONDITION MET by #51535's rewrite
# of the file onto a real ProxyLogging instance (see fork-patches.txt row).
# 2026-11-18 sync: +2. parallel_request_limiter_v3.py's noqa row and
# gateway-mcp/Cargo.toml's rmcp pin row both flipped to N/A -- REMOVAL
# CONDITION MET by upstream #51537/#51540 (Rust port deleted the Python
# batch-rate-limiter path) and #52221 (deleted the gateway-mcp crate and
# its rmcp dependency outright); see fork-patches.txt rows.
# 2026-11-18 sync gate: +1. New litellm-rust/Cargo.lock row recording the
# two package entries (multiversion_no_op, nix) the -X theirs merge
# dropped -- not pattern-checked, same as every other Cargo.lock row.
# 2026-11-19 sync gate: +3. litellm/proxy/prisma_migration.py's two rows and
# litellm/deploy/docker/Dockerfile's row all flipped to N/A -- REMOVAL
# CONDITION MET by upstream #52460 (commit 943a42b6), which ships the same
# prisma-generate skip generically via an actual writability check instead
# of the fork's opt-in LITELLM_PRISMA_CLIENT_PREBAKED env var.
# 2026-11-19 sync gate: +1. test-unit.yml's rust-bridge sccache fail-open row
# flipped to N/A -- REMOVAL CONDITION MET by upstream #52718 (commit
# b0c734ff), which replaced that job's build steps with the new
# .github/actions/build-rust-bridge composite action (actions/cache based,
# no mozilla-actions/sccache-action dependency left to fail open for).
# 2026-11-19 sync gate: +1. New litellm/rust/Cargo.lock row recording this
# sync's git-merge-stitched lockfile regeneration (cargo generate-lockfile).
# 2026-11-19 sync gate: +1. .github/osv-scanner.toml's picomatch/GHSA-fc5q-39xc-vjpf
# row flipped to N/A -- this sync's osv-scan reports that ignore unused against
# an unchanged picomatch 4.0.7 pin, so the advisory no longer matches. (A sibling
# RUSTSEC-2023-0071/rsa row was added the same commit but is pattern-checked,
# not N/A, so it does not count here.)
# 2026-11-21 security sweep (#399): +1. New .github/osv-scanner.toml N/A row
# recording the same picomatch IgnoredVulns entry's removal from osv-scanner.toml
# itself; the 2026-11-19 row above only recorded the fork-patches.txt row's own
# flip to N/A, not this second, separate row this sweep added.
# 2026-11-21 sync gate: +1. litellm/proxy/proxy_server.py's noqa: C901 row
# flipped to N/A -- REMOVAL CONDITION MET: upstream's own #40841
# _increment_spend_counters_batched function, the sole reason for the
# annotation, no longer exists; upstream replaced it with a decomposed
# spend-counter-batch module that doesn't trip C901.
# 2026-11-21 sync gate: +1. New litellm/rust/Cargo.lock row recording this
# sync's cargo-check-stitched lockfile fixup (multiversion_no_op/nix
# re-added, same recurring class as the 2026-11-18 row).
# 2026-11-22 sync gate: +1. router_surface_allowlist.json's get_model_list
# entry retired now that fallback_event_handlers.py's safeguard functions
# (its only caller) are themselves gone.
# 2026-11-23 security sweep: +1. New litellm/rust/Cargo.lock row recording
# the url 2.5.8->2.5.9 bump (RUSTSEC-2026-0592) -- not pattern-checked,
# same as every other Cargo.lock row.
# 2026-11-24 sync gate: +1. litellm/llms/e2b/sandbox/transformation.py's
# Any-import patch retired now that upstream itself replaced every
# **kwargs: Any with **kwargs: object, so Any is no longer used anywhere
# in the file.
# 2026-11-24 sync: +1. New litellm/rust/Cargo.lock row recording the
# `cargo update --workspace` lockfile-consistency fix -- not pattern-checked,
# same as every other Cargo.lock row.
# 2026-11-25 security sweep: +3. RUSTSEC-2026-0459's osv-scanner.toml row
# flipped to N/A (RETIRED, sqlx-sqlite 0.9.1 lifted the libsqlite3-sys cap)
# plus two new rows recording that retirement and the rusqlite 0.39->0.41 /
# Cargo.lock bump that followed it -- not pattern-checked, same as every
# other Cargo.lock row.
# 2026-11-25 osv-scan (same day, later run): +1. New litellm/rust/Cargo.lock
# row recording the h2/rustls/rustls-webpki bump -- not pattern-checked,
# same as every other Cargo.lock row.
# 2026-11-26 sync: +1. New litellm/rust/Cargo.lock row recording the
# `cargo metadata` re-lock fix for the sync's --locked rust-lint failure --
# not pattern-checked, same as every other Cargo.lock row.
# 2026-11-30 osv-scan: +1. New litellm/rust/Cargo.lock row recording the
# curve25519-dalek 5.0.0->5.1.0 bump (RUSTSEC-2026-0620) -- not
# pattern-checked, same as every other Cargo.lock row.
# 2026-11-30 merge from main: +1. main independently landed the same
# curve25519-dalek bump (PR #403) with its own Cargo.lock row, kept
# alongside this branch's row for audit trail -- not pattern-checked, same
# as every other Cargo.lock row. main's other two new rows this merge
# (test-unit.yml deselect, assert_ci_coverage.py fix) carry real patterns
# and are pattern-checked, so they don't add to this count.
# 2026-12-08 security sweep: +1. New litellm/rust/Cargo.lock row recording
# the serde_json 1.0.154->1.0.157 bump (RUSTSEC-2026-0649/0650) -- not
# pattern-checked, same as every other Cargo.lock row.
# 2026-12-08 sync: +3. REMOVAL CONDITION MET on all three gemini_passthrough_logging_handler.py
# dead-code rows (originally PR #138, then the 2026-08-27 and 2026-11-24 recurrences) plus the
# test_streaming_handler.py "EndpointType.GEMINI is deliberately absent" row: this sync's new
# antigravity/code-assist feature makes get_endpoint_type actually return EndpointType.GEMINI for
# code-assist URLs (litellm/proxy/pass_through_endpoints/pass_through_endpoints.py's
# is_code_assist_generation check), so streaming_handler.py's separate EndpointType.GEMINI dispatch
# branch calling GeminiPassthroughLoggingHandler._handle_logging_gemini_collected_chunks is now
# genuinely reachable and necessary (it unwraps code-assist's nested `{"response": ...}` SSE
# envelope, which VertexPassthroughLoggingHandler does not understand); confirmed by
# tests/unit/proxy/pass_through_endpoints/test_antigravity_subscription.py::test_code_assist_relays_google_wire_format_and_logs_subscription_usage
# failing to log usage for the streaming case once the method was removed. Restored the method,
# its streaming_handler.py dispatch branch, and the test_streaming_handler.py parametrize case,
# matching upstream's current files exactly.
# 2026-12-10 sync: +1. The 2026-12-06 endpointaudit coverage_allowlist.txt budget-scope row flipped
# to N/A: upstream 28026e2b reverted budget scopes, so its five /budget/scope entries became stale
# allowlist entries and were removed, leaving the file identical to upstream.
EXPECTED_NA_ROWS = 161

REQUIRED_PINNED_DOCKERFILES = ("litellm/deploy/docker/Dockerfile",)

# Stage name -> the ARG that upstream's un-patched `FROM $VAR` would have used.
# `docker/Dockerfile.database`'s runtime stage is the reason this map exists at
# stage granularity: only its runtime stage is literally pinned, and in the
# 2026-08-30 incident it had drifted to a THIRD digest that would have built
# fine and died at run time on the glibc mismatch.
STAGE_TO_ARG = {
    "builder-os-standard": "LITELLM_BUILD_IMAGE",
    "builder-os-fips": "LITELLM_FIPS_BUILD_IMAGE",
    "fips-scan": "LITELLM_FIPS_BUILD_IMAGE",
    "liteadmin-builder": "LITELLM_BUILD_IMAGE",
    "pgbouncer-os-standard": "LITELLM_BUILD_IMAGE",
    "pgbouncer-os-fips": "LITELLM_FIPS_BUILD_IMAGE",
    "prisma-openssl-builder": "LITELLM_BUILD_IMAGE",
    "rust-native": "LITELLM_BUILD_IMAGE",
    "runtime-os-standard": "LITELLM_RUNTIME_IMAGE",
    "runtime-os-fips": "LITELLM_FIPS_RUNTIME_IMAGE",
    "service": "LITELLM_RUNTIME_IMAGE",
    "ui-builder": "UI_BUILD_IMAGE",
    "uvbin": "UV_IMAGE",
}

# Every (file, stage) that MUST be a literal `FROM <image>@sha256:` pin.
#
# Anti-vacuity has to be per-STAGE, not per-file. A file-level "did we compare
# anything here?" guard is satisfied by any one surviving pin, so reverting a
# SINGLE stage back to `FROM $LITELLM_RUNTIME_IMAGE` used to pass green: the
# reverted line simply stopped being a literal pin, so nothing compared it, and
# the file still had three other pins to vouch for it. Measured on this tree
# before this map existed: reverting docker/Dockerfile.database's `runtime`
# stage -- exactly the stage rayward-internal/llm-gateway-infra#694 calls out,
# the one that would have built clean and died at run time -- exited 0.
#
# The 2026-11-11 sync's upstream Docker consolidation deleted every other
# pinned Dockerfile (backend/, gateway/, migrations/, docker/Dockerfile.database,
# docker/Dockerfile.non_root) back into this single root Dockerfile, and
# deploy/lens/Dockerfile's own entry was removed outright on the 2026-10-10
# sync the same way. Only the root Dockerfile's stages remain to pin.
#
# The 2026-12-01 sync's upstream FIPS/standard flavor split moved the actual
# registry-pulling FROM line out of `builder`/`runtime`/`pgbouncer-builder`
# (now pure `FROM builder-app-${FLAVOR}`-style flavor selectors with no base
# image of their own) down into new `*-os-standard`/`*-os-fips` stages, so
# those are what must carry the literal pin now.
EXPECTED_LITERAL_PIN_STAGES = {
    "litellm/deploy/docker/Dockerfile": (
        "uvbin",
        "ui-builder",
        "builder-os-standard",
        "builder-os-fips",
        "runtime-os-standard",
        "runtime-os-fips",
        "liteadmin-builder",
        "pgbouncer-os-standard",
        "pgbouncer-os-fips",
        "prisma-openssl-builder",
        "fips-scan",
    ),
}

_ARG_PIN_RE = re.compile(
    r"^ARG\s+(?P<name>[A-Z0-9_]+_IMAGE)\s*=\s*(?P<ref>\S+@sha256:[0-9a-f]{64})\s*$",
    re.MULTILINE,
)
_FROM_PIN_RE = re.compile(
    r"^FROM\s+(?:--\S+\s+)*(?P<ref>\S+@sha256:[0-9a-f]{64})"
    r"(?:\s+AS\s+(?P<stage>\S+))?\s*$",
    re.MULTILINE | re.IGNORECASE,
)


def image_name(ref: str) -> str:
    """`node:24.19-alpine3.24@sha256:ab...` -> `node`; registry paths kept whole."""
    ref = ref.split("@", 1)[0]
    head, sep, tail = ref.rpartition(":")
    # A ':' is only a tag separator when what follows has no '/' (else it is a
    # registry port, e.g. `localhost:5000/img`).
    if sep and "/" not in tail:
        return head
    return ref


def _is_dockerfile_path(path: str) -> bool:
    base = os.path.basename(path)
    return base == "Dockerfile" or base.startswith("Dockerfile.")


def dockerfiles_named_by_manifest(rows: list[Row]) -> list[str]:
    """Every Dockerfile path the manifest records a patch for, deduplicated.

    The manifest is the single source of truth for WHICH files carry the pin
    patch; REQUIRED_PINNED_DOCKERFILES only asserts the answer still covers
    the five that must never go unchecked.
    """
    seen: dict[str, None] = {}
    for row in rows:
        for f in row.files:
            if _is_dockerfile_path(f):
                seen.setdefault(f, None)
    return list(seen)


def dockerfile_pin_failures(rows: list[Row], repo_root: str = REPO_ROOT) -> list[str]:
    """Every literal FROM digest that no longer equals the ARG default it tracks.

    `repo_root` is injectable so the negative tests can run the real rule
    against a synthetic tree instead of mutating the working copy.
    """
    # (file_key, message). The key is structured rather than recovered by
    # substring-matching the rendered message: `rel_path in message` treated
    # "Dockerfile" as present in "docker/Dockerfile.database: ...", so the root
    # Dockerfile's own vacuity finding was suppressed by any failure naming a
    # DIFFERENT Dockerfile.
    found: list[tuple[str | None, str]] = []
    named = dockerfiles_named_by_manifest(rows)

    missing_from_manifest = [f for f in REQUIRED_PINNED_DOCKERFILES if f not in named]
    if missing_from_manifest:
        found.append(
            (
                None,
                f"manifest names no patch row for {missing_from_manifest}, so the pin "
                f"check would not cover them. Either the row was dropped by an upstream "
                f"sync (restore it) or the file was renamed (update the row and "
                f"REQUIRED_PINNED_DOCKERFILES).",
            )
        )

    pinned_stages_seen: dict[str, set[str]] = {}

    for rel_path in sorted(named):
        full_path = os.path.join(repo_root, rel_path)
        if not os.path.isfile(full_path):
            if rel_path in REQUIRED_PINNED_DOCKERFILES or rel_path in EXPECTED_LITERAL_PIN_STAGES:
                found.append((rel_path, f"{rel_path}: required pinned Dockerfile does not exist"))
            continue
        with open(full_path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()

        args = {m.group("name"): m.group("ref") for m in _ARG_PIN_RE.finditer(text)}
        by_name: dict[str, dict[str, str]] = {}
        for name, ref in args.items():
            by_name.setdefault(image_name(ref), {})[name] = ref

        pinned_stages_seen[rel_path] = set()

        # Build- and runtime-ARGs for the SAME image must not disagree: they are
        # the same base image in every current Dockerfile, so a split means a
        # bump was applied to only one of them.
        for name, refs in sorted(by_name.items()):
            if len(set(refs.values())) > 1:
                rendered = ", ".join(f"{n}={r}" for n, r in sorted(refs.items()))
                found.append(
                    (
                        rel_path,
                        f"{rel_path}: ARG defaults for `{name}` disagree ({rendered}). "
                        f"A base-image bump appears to have been applied to only some of "
                        f"them, so whichever literal FROM tracks the un-bumped ARG is now "
                        f"pinned to a different image than the rest of the build.",
                    )
                )

        for m in _FROM_PIN_RE.finditer(text):
            ref = m.group("ref")
            stage = (m.group("stage") or "").lower()
            # STAGE_TO_ARG is keyed by stage name alone, so it only applies to
            # files that actually use the shared ARG_IMAGE indirection this map
            # describes. Without this guard, an unrelated Dockerfile that
            # happens to reuse a stage name like `runtime` (e.g. ai-gateway's,
            # which pins its own base image with no ARG at all) is wrongly
            # flagged as if it had dropped that ARG.
            expected_arg = STAGE_TO_ARG.get(stage) if rel_path in EXPECTED_LITERAL_PIN_STAGES else None
            pinned_stages_seen[rel_path].add(stage)

            if expected_arg and expected_arg in args:
                if ref != args[expected_arg]:
                    found.append(
                        (
                            rel_path,
                            f"{rel_path}: stage `{stage}` pins\n"
                            f"        {ref}\n"
                            f"    but {expected_arg} defaults to\n"
                            f"        {args[expected_arg]}\n"
                            f"    The literal FROM pin has DRIFTED from the ARG default it "
                            f"shadows. A literal pin is not a variable reference, so an "
                            f"upstream ARG bump leaves it behind with nothing comparing the "
                            f"two -- the exact failure that made this image unbuildable "
                            f"2026-08-30 -> 2026-09-02. Set the FROM to the ARG's value; do "
                            f"NOT change the ARG, and do NOT revert the pin to "
                            f"`FROM ${expected_arg}` (see .github/fork-patches.txt).",
                        )
                    )
                continue

            if expected_arg:
                found.append(
                    (
                        rel_path,
                        f"{rel_path}: stage `{stage}` is literally pinned but the file "
                        f"declares no `ARG {expected_arg}=...@sha256:...` to compare it "
                        f"against. The ARG was renamed or dropped, which leaves this pin "
                        f"tracking nothing.",
                    )
                )
                continue

            candidates = by_name.get(image_name(ref), {})
            if not candidates:
                # An image this file pins with no ARG counterpart at all: nothing
                # to drift against, so not a finding.
                continue
            if ref not in set(candidates.values()):
                rendered = ", ".join(f"{n}={r}" for n, r in sorted(candidates.items()))
                found.append(
                    (
                        rel_path,
                        f"{rel_path}: stage `{stage or '<unnamed>'}` pins\n"
                        f"        {ref}\n"
                        f"    which matches none of this file's ARG defaults for that "
                        f"image ({rendered}).\n"
                        f"    Set the FROM to the ARG's value. Do not revert the literal "
                        f"pin -- it is a deliberate fork patch.",
                    )
                )

    # Per-STAGE anti-vacuity. Every stage the fork deliberately pins must still
    # BE a literal pin. A per-file guard cannot see a single reverted stage:
    # the reverted line just stops matching _FROM_PIN_RE, so nothing compares
    # it, while the file's other pins keep the file looking covered.
    files_with_findings = {key for key, _ in found if key is not None}
    for rel_path, expected_stages in sorted(EXPECTED_LITERAL_PIN_STAGES.items()):
        if rel_path in files_with_findings and rel_path not in pinned_stages_seen:
            continue
        seen = pinned_stages_seen.get(rel_path)
        if seen is None:
            if rel_path not in files_with_findings:
                found.append(
                    (
                        rel_path,
                        f"{rel_path}: expected literal digest pins for stages "
                        f"{list(expected_stages)} but the file was never scanned -- "
                        f"it is not named by any .github/fork-patches.txt row, or it "
                        f"no longer exists.",
                    )
                )
            continue
        missing = [st for st in expected_stages if st not in seen]
        if missing:
            found.append(
                (
                    rel_path,
                    f"{rel_path}: stage(s) {missing} are no longer a literal "
                    f"`FROM <image>@sha256:...` pin (literal pins still present: "
                    f"{sorted(seen)}).\n"
                    f"    An upstream sync reverted that stage to the vanilla "
                    f"`FROM $VAR` form, or the pin was deleted. This is NOT caught by "
                    f"the file's other pins: a reverted stage simply stops being "
                    f"compared, which is why anti-vacuity is asserted per STAGE. "
                    f"Re-apply the literal pin (set it to the stage's ARG default); "
                    f"do not delete the row or this entry to make the check pass.",
                )
            )

    return [msg for _, msg in found]


class Row:
    __slots__ = ("line_no", "raw_file_field", "pattern", "description")

    def __init__(self, line_no: int, raw_file_field: str, pattern: str, description: str):
        self.line_no = line_no
        self.raw_file_field = raw_file_field
        self.pattern = pattern
        self.description = description

    @property
    def files(self) -> list[str]:
        return [p.strip() for p in self.raw_file_field.split(" / ")]

    @property
    def is_ratchet_log(self) -> bool:
        return all(f.endswith("-budget.json") for f in self.files)

    @property
    def is_historical(self) -> bool:
        return self.pattern.strip() == "N/A"


def parse_manifest(path: str) -> list[Row]:
    rows: list[Row] = []
    with open(path, encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split(" | ", 2)
            if len(parts) != 3:
                raise ValueError(
                    f"{path}:{line_no}: expected 3 ' | '-separated fields "
                    f"(<file> | <pattern> | <description>), got {len(parts)}: "
                    f"{line[:120]!r}"
                )
            file_field, pattern, description = (p.strip() for p in parts)
            if not file_field or not pattern:
                raise ValueError(f"{path}:{line_no}: empty file or pattern field: {line[:120]!r}")
            rows.append(Row(line_no, file_field, pattern, description))
    return rows


def pattern_present(pattern: str, content: str) -> bool:
    """True if `pattern` proves present in `content`, by either match strategy.

    MULTILINE but deliberately NOT DOTALL. Under DOTALL a `.` crosses newlines,
    so a row like `FROM.*sha256:` was satisfied by ANY `FROM` anywhere in the
    file followed by `sha256:` anywhere later -- i.e. one surviving pinned stage
    vouched for every other stage in the same file, and a per-stage revert to
    `FROM $LITELLM_RUNTIME_IMAGE` passed green. Measured on this tree: reverting
    docker/Dockerfile.database's runtime stage (the one #694 calls out as the
    silent-failure stage) exited 0 before this change.

    Only two rows in the manifest ever relied on DOTALL (the image-scan.yml
    `<job>-image ... --require-hashes` pairs); both were rewritten to tempered
    patterns that cannot cross into a neighbouring job. A row that genuinely
    needs to span lines should say so explicitly with `[\\s\\S]` or `\\n`
    rather than leaning on a global flag that silently widens every other row.
    """
    if pattern in content:
        return True
    try:
        rx = re.compile(pattern, re.MULTILINE)
    except re.error:
        return False
    return rx.search(content) is not None


def main() -> int:
    try:
        rows = parse_manifest(MANIFEST_PATH)
    except ValueError as e:
        print(f"::error::{e}")
        return 1

    if not rows:
        print(f"::error::{MANIFEST_PATH} yielded zero patch rows -- parser is broken or the file is empty.")
        return 1

    failures: list[str] = []
    missing_files: list[str] = []
    historical_skipped = 0
    ratchet_skipped = 0
    checked = 0

    for row in rows:
        if row.is_historical:
            historical_skipped += 1
            continue

        if row.is_ratchet_log:
            ratchet_skipped += 1
            for f in row.files:
                if not os.path.isfile(os.path.join(REPO_ROOT, f)):
                    missing_files.append(f"line {row.line_no}: ratchet-log file missing: {f}")
            continue

        checked += 1
        found = False
        any_file_exists = False
        for f in row.files:
            full_path = os.path.join(REPO_ROOT, f)
            if not os.path.isfile(full_path):
                continue
            any_file_exists = True
            with open(full_path, encoding="utf-8", errors="replace") as fh:
                content = fh.read()
            if pattern_present(row.pattern, content):
                found = True
                break

        if not any_file_exists:
            missing_files.append(f"line {row.line_no}: none of {row.files} exist (patch: {row.description[:100]!r}...)")
            continue

        if not found:
            failures.append(
                f"line {row.line_no}: pattern not found in {row.files}\n"
                f"    pattern: {row.pattern!r}\n"
                f"    patch:   {row.description[:160]!r}..."
            )

    pin_failures = dockerfile_pin_failures(rows)

    print(f"fork-patches.txt: {len(rows)} rows total")
    print(f"  {checked} current-assertion rows checked")
    print(f"  {ratchet_skipped} ratchet-log rows skipped (see script docstring, kind 2)")
    print(f"  {historical_skipped} historical/superseded rows skipped (pattern=N/A, kind 3)")
    print(
        f"  {len(dockerfiles_named_by_manifest(rows))} manifest-named Dockerfiles "
        f"checked for STALE digest pins (phase 2)"
    )
    print()

    ok = True

    if historical_skipped > EXPECTED_NA_ROWS:
        ok = False
        print(
            f"N/A ROW COUNT ROSE: {historical_skipped} rows are marked "
            f"`pattern = N/A` (never checked), but EXPECTED_NA_ROWS is "
            f"{EXPECTED_NA_ROWS}. Flipping a live row to N/A silences it without "
            f"fixing anything. If the new N/A row is genuinely narrative or "
            f"superseded, raise EXPECTED_NA_ROWS in the same commit so the change "
            f"is visible in review."
        )
        print()

    if missing_files:
        ok = False
        print(f"MISSING FILES ({len(missing_files)}) -- a row references a path that no longer exists:")
        for m in missing_files:
            print(f"  - {m}")
        print()

    if failures:
        ok = False
        print(f"REVERTED OR DRIFTED PATCHES ({len(failures)}):")
        for fmsg in failures:
            print(f"  - {fmsg}")
        print()
        print(
            "A recorded fork patch's pattern is no longer present in its file. "
            "Either the patch was silently dropped by an upstream sync (re-apply "
            "it) or the surrounding code changed shape and the manifest's pattern "
            "is stale (update .github/fork-patches.txt to match). Do not delete "
            "the row to make this pass."
        )
        print()

    if pin_failures:
        ok = False
        print(f"STALE DIGEST PINS ({len(pin_failures)}):")
        for pmsg in pin_failures:
            print(f"  - {pmsg}")
        print()
        print(
            "A literal FROM digest pin no longer equals the ARG default it shadows. "
            "The pin is PRESENT but WRONG, which a presence-only manifest check "
            "cannot see -- that is the whole reason this phase exists "
            "(rayward-internal/llm-gateway-infra#694)."
        )

    if ok:
        print(f"OK: all {checked} current-assertion patches are present.")
        print("OK: every literal digest pin still equals the ARG default it tracks.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
