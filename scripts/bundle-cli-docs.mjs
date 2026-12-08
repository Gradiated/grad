#!/usr/bin/env node
// Package the public Grad reference and the website's portable Markdown for offline use.
import { readFile, readdir, writeFile } from "node:fs/promises";
import { join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const repo = fileURLToPath(new URL("../", import.meta.url));
const { values } = parseArgs({
  options: { check: { type: "boolean" }, website: { type: "string" } },
});

const slashPath = (root, path) => relative(root, path).split(sep).join("/");

async function markdownFiles(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  const files = await Promise.all(
    entries.map((entry) => {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) return markdownFiles(path);
      return entry.isFile() && path.endsWith(".md") ? [path] : [];
    }),
  );
  return files.flat().sort();
}

async function article(path, topic, source) {
  const markdown = (await readFile(path, "utf8")).replace(
    /Idempotency-Key: [0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}/gi,
    "Idempotency-Key: <request-id>",
  );
  const title = markdown.match(/^# (.+)$/m)?.[1]?.trim();
  if (!title) throw new Error(`Missing article title in ${path}`);
  return { topic, title, source, markdown };
}

async function bundle(name, articles) {
  const path = join(repo, "cli", "docs", `${name}.generated.json`);
  const data = (await Promise.all(articles)).sort((a, b) =>
    a.topic < b.topic ? -1 : a.topic > b.topic ? 1 : 0,
  );
  if (new Set(data.map(({ topic }) => topic)).size !== data.length)
    throw new Error(`Duplicate topic in ${name}`);
  const text = `[\n${data.map((doc) => JSON.stringify(doc)).join(",\n")}\n]\n`;
  if (values.check) {
    if ((await readFile(path, "utf8")) !== text)
      throw new Error(
        `Stale ${name} bundle. Regenerate it with node scripts/bundle-cli-docs.mjs${values.website ? " --website PATH" : ""}.`,
      );
  } else {
    await writeFile(path, text);
  }
  console.log(`${name}: ${data.length} articles`);
}

const reference = join(repo, "docs");
await bundle(
  "reference",
  (await markdownFiles(reference)).map((file) => {
    const topic = slashPath(reference, file)
      .slice(0, -3)
      .toLowerCase()
      .replaceAll("_", "-");
    return article(
      file,
      `reference/${topic}`,
      `https://github.com/Gradiated/grad/blob/main/docs/${slashPath(reference, file)}`,
    );
  }),
);

// Website export created by product/website/scripts/prerender.mjs.
if (values.website) {
  const directory = resolve(values.website);
  await bundle(
    "website",
    (await markdownFiles(directory)).map((file) => {
      const path = slashPath(directory, file).slice(0, -3);
      const topic =
        path === "training"
          ? "training/overview"
          : path.startsWith("training/")
            ? path
            : `website/${path}`;
      const url =
        path === "index"
          ? "https://gradiated.com/docs/"
          : `https://gradiated.com/docs/${path}/`;
      return article(file, topic, url);
    }),
  );
}
