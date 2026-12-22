// Run in a separate Node process so a stalled network share can be cancelled.
import { windowsCli } from "./login.js";

try {
  process.stdout.write(await windowsCli(process.env));
} catch {
  process.exitCode = 1;
}
