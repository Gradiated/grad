// Guards the rules that keep unreviewed code from publishing (see "Releasing" in
// CONTRIBUTING.md), and tests scripts/release-tag against a local repository.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const workflowDir = path.join(root, ".github/workflows");
const read = (name) => readFileSync(path.join(workflowDir, name), "utf8");

// Top-level jobs of a workflow as [name, text], without a YAML parser: job keys are the only
// lines indented by exactly two spaces after `jobs:`.
const jobsOf = (text) => {
  const body = text.slice(text.indexOf("\njobs:\n") + "\njobs:\n".length);
  const starts = [...body.matchAll(/^ {2}([A-Za-z0-9_-]+):\s*$/gm)];

  return starts.map((match, i) => [match[1], body.slice(match.index, starts[i + 1]?.index)]);
};

// What a job could publish with: any write permission (an OIDC token included) or a secret.
const PRIVILEGED = /^\s+[a-z-]+: write\s*(#.*)?$|permissions: write-all|\bsecrets\.[A-Z]|secrets: inherit/m;

test("the guard sees every way a job can be given something to publish with", () => {
  for (const line of ["      id-token: write", "      packages: write # push", "    permissions: write-all", "    secrets: inherit", "          password: ${{ secrets.DOCKERHUB_TOKEN }}"]) {
    assert.match(`  job:\n${line}\n`, PRIVILEGED, line);
  }

  assert.doesNotMatch("  job:\n    permissions:\n      contents: read\n      GH_TOKEN: ${{ github.token }}\n", PRIVILEGED);
});

test("release.yml only runs by hand, never from a tag or a push", () => {
  const text = read("release.yml");
  const triggers = text.slice(text.indexOf("\non:\n"), text.indexOf("\npermissions:"));

  assert.match(triggers, /^ {2}workflow_dispatch:$/m);
  assert.deepEqual(
    [...triggers.matchAll(/^ {2}([a-z_]+):/gm)].map((m) => m[1]),
    ["workflow_dispatch"],
  );
});

test("jobs get no permissions from the workflow level, only their own", () => {
  for (const name of ["release.yml", "images.yml"]) {
    assert.match(read(name), /^permissions: \{\}$/m, name);
  }
});

test("every release.yml job that can publish runs in the release environment", () => {
  for (const [name, job] of jobsOf(read("release.yml"))) {
    if (!PRIVILEGED.test(job)) continue;

    // The call to images.yml can't name an environment; its jobs are checked below. It may
    // only pass on what those jobs need.
    if (/^ {4}uses: \.\/\.github\/workflows\/images\.yml$/m.test(job)) {
      assert.deepEqual(
        [...job.matchAll(/^ {4}([a-z-]+):/gm)].map((m) => m[1]),
        ["name", "needs", "permissions", "uses", "with", "secrets"],
        `release.yml job ${name}`,
      );
      assert.match(job, /^ {4}permissions:\n {6}contents: read\n {6}packages: write\n {4}uses:/m, `release.yml job ${name}`);
      continue;
    }

    assert.match(job, /^ {4}environment:\n {6}name: release$/m, `release.yml job ${name}`);
  }
});

test("every images.yml job that can publish runs in the images environment", () => {
  for (const [name, job] of jobsOf(read("images.yml"))) {
    if (!PRIVILEGED.test(job)) continue;

    assert.match(job, /^ {4}environment: images$/m, `images.yml job ${name}`);
  }
});

test("the release workflows take no environment name from a caller or an input", () => {
  for (const name of ["release.yml", "images.yml"]) {
    assert.doesNotMatch(read(name), /environment:.*\$\{\{/, name);
  }
});

test("every action is pinned to a commit SHA with a version comment", () => {
  for (const name of readdirSync(workflowDir)) {
    for (const [, ref] of read(name).matchAll(/^\s*(?:- )?uses: (.+)$/gm)) {
      if (ref.startsWith("./")) continue;

      assert.match(ref, /^[\w.-]+\/[\w./-]+@[0-9a-f]{40} # v\d+\S*$/, `${name}: ${ref}`);
    }
  }
});

test("checkouts in the release workflows don't leave the token in .git/config", () => {
  for (const name of ["release.yml", "images.yml"]) {
    const steps = read(name).split(/\n {6}- /).filter((step) => step.includes("uses: actions/checkout@"));

    assert.ok(steps.length > 0);

    for (const step of steps) {
      // The one exception pushes to the Homebrew tap with its deploy key.
      const want = step.includes("ssh-key:") ? "persist-credentials: true" : "persist-credentials: false";

      assert.ok(step.includes(want), `${name}: ${step.split("\n")[0]}`);
    }
  }
});

test("scripts/release-tag creates a tag once and refuses to move it", (t) => {
  const dir = mkdtempSync(path.join(tmpdir(), "release-tag-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));

  const remote = path.join(dir, "remote.git");
  const work = path.join(dir, "work");
  const git = (cwd, ...args) => execFileSync("git", args, { cwd, encoding: "utf8" }).trim();
  const identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"];

  git(dir, "init", "--quiet", "--bare", remote);
  git(dir, "init", "--quiet", work);
  git(work, ...identity, "commit", "--quiet", "--allow-empty", "-m", "one");
  const first = git(work, "rev-parse", "HEAD");
  git(work, ...identity, "commit", "--quiet", "--allow-empty", "-m", "two");
  const second = git(work, "rev-parse", "HEAD");

  const releaseTag = (sha, ...args) =>
    spawnSync(path.join(root, "scripts/release-tag"), args, {
      cwd: work,
      encoding: "utf8",
      env: {
        PATH: process.env.PATH,
        GITHUB_SHA: sha,
        GITHUB_REPOSITORY: "example/example",
        RELEASE_TAG_REMOTE: remote,
        RELEASE_TAG_RETRY_SECONDS: "0",
      },
    });
  const remoteTag = (tag) => git(remote, "rev-parse", `refs/tags/${tag}^{commit}`);

  assert.equal(releaseTag(first, "--check-unused", "v1.0.0").status, 0);
  assert.equal(git(remote, "tag", "--list"), "", "the checks create nothing");

  // ls-remote returns this ref for the pattern refs/tags/v1.0.0 too, and push would write to it.
  git(work, "push", "--quiet", remote, `${first}:refs/tags/refs/tags/v1.0.0`);
  assert.equal(releaseTag(first, "--check-unused", "v1.0.0").status, 0, "a lookalike is not the tag");
  assert.equal(releaseTag(first, "v1.0.0").status, 1, "a push that lands elsewhere is not a success");
  git(remote, "update-ref", "-d", "refs/tags/refs/tags/v1.0.0");

  assert.equal(releaseTag(first, "v1.0.0").status, 0);
  assert.equal(remoteTag("v1.0.0"), first);

  assert.equal(releaseTag(first, "v1.0.0").status, 0, "re-running on the same commit is a no-op");
  assert.equal(releaseTag(first, "--check-unused", "v1.0.0").status, 1, "a new run of a released version");

  const moved = releaseTag(second, "v1.0.0");
  assert.equal(moved.status, 1);
  assert.match(moved.stdout, /already points at/);
  assert.equal(remoteTag("v1.0.0"), first);

  // A tag a maintainer pushed by hand is annotated; its commit is what counts.
  git(work, ...identity, "tag", "-a", "sdks/go/v1.0.0", second, "-m", "sdks/go/v1.0.0");
  git(work, "push", "--quiet", remote, "sdks/go/v1.0.0");
  assert.equal(releaseTag(second, "sdks/go/v1.0.0").status, 0);
  assert.equal(releaseTag(first, "sdks/go/v1.0.0").status, 1);
});
