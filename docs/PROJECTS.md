# Projects and checkpoint forks

A workspace project groups runs and trainers in Grad. You can link a directory
to a project by name. A repository can contain many such directories.
Commit a small `grad.toml` where each starts.

```toml
[project]
name = "reasoning"
```

A plain script also works. Discovery starts at the entrypoint,
walks to the nearest manifest or association, and stops at the Git boundary.
Use ordinary Python imports for shared code. No experiment registry is involved.

To copy a single project from GitHub use
`grad fork github.com/owner/research --path reasoning --ref main`.
Omit the path for a repository-root project, or the ref for the default branch.
Git reads a shallow clone using your existing Git access. Grad materializes the
selected tracked directory, including direct links into shared datasets,
environments and benchmarks, and records the commit locally. It creates no
GitHub fork or upstream remote. For projects using other relative imports or
submodules, clone the full repository with Git instead.

```sh
grad projects list --local
grad projects create reasoning
grad run reasoning/train.py
cd reasoning
grad projects list
grad runs list
grad runs list --all-projects
grad runs list .  # exported records on disk
grad runs compare baseline group-8
grad runs compare main:baseline HEAD:group-8
```

Use `grad run --project NAME train.py` to override the destination for one launch.
Options after the filename belong to the script. Use `grad projects link NAME`
to write the workspace project name to `grad.toml`. An explicit SDK project ID
takes precedence over a name. The CLI uses the flag, then `GRAD_PROJECT`, then
a workspace-bound link or the nearest manifest. Without a selection Grad uses
the only project, seeds an empty workspace on the first successful submission,
or asks you to choose when several projects exist.

For checkpoint workflows, `grad link --project NAME` and `client.projects.current()`
can also pin the server, workspace and project ID in `.grad/project.json`.
Use `grad unlink` to remove that private binding. It leaves `grad.toml` intact.
Git origin metadata never grants access to a repository. Never commit `.grad/`.

A script can start several trainers, each with a separate run ID and cost cap.
The CLI supplies a launch ID and entrypoint. A driver can record additional
settings and input digests in the private launch, including a bounded UTF-8
source snapshot using `client.projects.snapshot(paths)`. GRAD_CAPTURE_SOURCE=1
opts into capturing the entrypoint and conventional dependency files. Include
shared dependencies explicitly. Only captured files can be recovered. Review
inputs for secrets and redistribution rights. A heuristic cannot prove safety.

## Continuing training

```sh
grad runs list owner/reasoning
grad fork owner/reasoning --run baseline --step 32
cd reasoning
# Read the source before executing trusted Python.
grad run train.py --plan
grad run train.py
grad runs compare
```

The example requires a published checkpoint and a driver implementing these
flags. A base fork starts from initial weights. A checkpoint fork materializes
reviewed files and records the exact state selection in .grad/fork.json. It
does not run downloaded Python. Drivers can inspect the parent offline with
`grad.project.branch()` or select a Git record with `grad.project.branch("baseline@32")`.
Validate the driver version, settings and cursor before opening a session.
When the user starts training, `grad.project.destination(client, parent)` checks
the server and workspace and resolves the local project and checkpoint IDs.
Pass those IDs to `client.trainers.resume(checkpoint_id, project_id=..., max_cost_usd=...)`.
This creates a **new** trainer ID. The parent stays unchanged. Training state
includes adapter weights, AdamW state, RNG and step. A compatible driver
must restore its own input cursor, sampling seed and any custom schedule.
A final exported adapter alone cannot continue optimizer state. Local Python
still orchestrates training, including remote GPU sessions. Keep it running.

## Portable run records, version 1

```sh
grad runs export baseline --include-source --state-step 32
grad status
# Point GRAD_ARTIFACT_DIR at a trusted mounted object directory.
grad push baseline@32
git add runs/baseline
# Review the record and files, then use ordinary Git commits and pushes.
grad diff main
grad pull baseline@32
grad run train.py --from baseline@32 --local
```

Export is explicit. Under runs/NAME, run.json carries version, ID, model,
status, step, parent identifiers, launch metadata and checkpoint references.
metrics.jsonl contains numeric observations as {step,metrics}. evaluations.json
contains aggregate results matched to final release labels in the workspace.
Only compare scores from the same evaluation ID. These files have SHA-256
digests in run.json. Export uses the latest 500 metric events and 20 matching
evaluations. A second export of the same name uses the run ID if available.
Source is optional, with file digests and copies under source/. The launch ID
ties together the variants started by a single script invocation.

### Fork a result from a clone

Run these commands from the project directory containing `runs/baseline`.
Use an export that includes source. The checkout can be on a different commit.

```sh
grad fork . --run baseline --out ../original
grad fork . --run baseline --step 32 --out ../from-32
```

Both commands verify each exported source file and create an editable directory
without running Python, fetching weights or requiring a login. The first copies
only the captured inputs. The second also selects the recorded variant, driver,
data cursor and checkpoint in ignored `.grad/fork.json`. It carries no workspace
association. The driver checks access and state availability when training
starts. A checkpoint reference in Git cannot grant that access.

Use `grad run train.py --from baseline@32` in the original project instead
when you want to run the **current** working tree against the recorded state.
Both continuation paths require a compatible driver. Verify the source and
its dependencies before running it. A digest only detects a mismatch with
the record, and a snapshot can only restore files the author captured.

A checkpoint with capability `reference` requires access to the matching
retained backend object. `trainer_state` archives are available to self-hosted
administrators for trusted states up to 20 MiB. Keep bytes outside Git. The
local cache uses GRAD_CACHE_DIR (default ~/.grad/cache) and a sha256/
subdirectory. Pull, push and lazy restoration verify byte count and digest.
A digest verifies content against a trusted record, not its authorship. Never
import an untrusted archive. Full training is never skipped on a cache hit.

## Sharing and operations

Workspace administrators can create unlisted, individually revocable links
with POST /v1/publications and run_ids (up to eight). The anonymous projection
includes run identity, model, progress and an allowlist of numeric observations.
An ancestry edge appears only when both runs are visible together. A forkable
publication separately requires reviewed=true and an exact checkpoint_id.
An optional final_artifact grants the completed adapter for evaluation.
Only explicitly listed publications appear under public-projects. Operators
can map names to workspace IDs with GRAD_PUBLIC_NAMESPACES (a JSON object).
Revoking a link stops new views, source requests and imports. Copies already
granted remain usable. Revocation of the parent also hides a comparison that
explicitly depends on that public link. A private child grants no parent rights.

For a self-hosted upgrade, apply migrations 0043–0048 using the normal server
migrator before using the new clients. Plan for the historical jobs update and
constraint validation on large installations. Migrations 0043 and 0044 provide
workspace membership and its index. Migration 0045 indexes release digests.
Migration 0046 converts project names to slugs and renames the artifact project
column. Migrations 0047 and 0048 add launch inputs and publication grants.
Upgrade all writers before adding a second project. For rollback, retain the
tables, trigger and published objects, and use a server compatible with 0046.
Revoke outstanding links before removing public routes. Do not drop project
or grant data during a rolling rollback.
