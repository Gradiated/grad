#!/bin/sh
set -eu

# Resolve from the installed launcher even when npm exposes it through a symlink.
binary=$(node -e '
  const name = "@gradiated/cli-" + process.platform + "-" + process.arch;
  const launcher = require("node:fs").realpathSync(process.argv[1]);
  const fromLauncher = require("node:module").createRequire(launcher);
  try {
    process.stdout.write(fromLauncher.resolve(name + "/grad"));
  } catch {
    console.error("Grad needs " + name + ". Use macOS or Linux (x64 or arm64) and install with optional dependencies enabled.");
    process.exit(1);
  }
' -- "$0")
exec "$binary" "$@"
