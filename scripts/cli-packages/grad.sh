#!/bin/sh
set -eu

# Resolve from the installed launcher even when npm exposes it through a symlink.
# Only fd 3 feeds the substitution. Send any Node preload output to stderr.
binary=$(node --input-type=commonjs -e '
  const name = "@gradiated/cli-" + process.platform + "-" + process.arch;
  const fs = require("node:fs");
  const launcher = fs.realpathSync(process.argv[1]);
  const fromLauncher = require("node:module").createRequire(launcher);
  try {
    fs.writeFileSync(3, fromLauncher.resolve(name + "/grad"));
  } catch {
    console.error("Grad needs " + name + ". Use macOS or Linux (x64 or arm64) and install with optional dependencies enabled.");
    process.exit(1);
  }
' -- "$0" 3>&1 1>&2)
exec "$binary" "$@"
