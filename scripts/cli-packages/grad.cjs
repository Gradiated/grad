#!/usr/bin/env node
const { spawn } = require("node:child_process");

const name = `@gradiated/cli-${process.platform}-${process.arch}`;
let binary;
try {
  binary = require.resolve(`${name}/grad`);
} catch {
  console.error(`Grad needs ${name}. Use macOS or Linux (x64 or arm64) and install with optional dependencies enabled.`);
  process.exit(1);
}

const child = spawn(binary, process.argv.slice(2), { stdio: "inherit" });
child.on("error", (error) => {
  console.error(error.message);
  process.exitCode = 1;
});
child.on("exit", (code, signal) => {
  if (signal) process.kill(process.pid, signal);
  else process.exitCode = code;
});
