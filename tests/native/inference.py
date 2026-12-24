"""Real, isolated inference smoke test. Use --mlx on an Apple Silicon Mac with grad-mlx."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qwen/qwen3.5-0.8b"
OPTIONS = ("--offline", "--quantization", "q4", "--context", "2048")
PROMPT = "Reply with just the word blue."
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def seed(home, cache):
    # Stage only raw downloads, never an extracted executable or a verification
    # marker. The real offline pull will hash them against the built-in catalog.
    release = json.loads((ROOT / "cli/src/native/releases.json").read_text())
    target = {
        ("Linux", "x86_64"): "ubuntu-x64",
        ("Linux", "aarch64"): "ubuntu-arm64",
        ("Darwin", "arm64"): "macos-arm64",
    }[platform.system(), platform.machine()]
    root = home / "data/gradiated/local/inference-v2"
    root.mkdir(mode=0o700, parents=True)
    (root / "weights").mkdir()
    cache.mkdir(parents=True, exist_ok=True)
    for asset, folder, ext in (
        (release["engines"][target], root, ".tgz"),
        (release["models"][MODEL]["q4"], root / "weights", ".gguf"),
    ):
        source = cache / (asset["sha256"] + ext)
        if not source.exists():
            with tempfile.NamedTemporaryFile(dir=cache) as tmp:
                subprocess.run([
                    "curl", "-q", "--proto", "=https", "-fsSL", "--retry", "3",
                    "--max-time", "180", "--max-filesize", str(asset["bytes"]),
                    "-o", tmp.name, asset["url"],
                ], check=True, timeout=250)
                os.link(tmp.name, source)
        shutil.copyfile(source, folder / source.name)


def stream_text(response, path):
    assert response.headers.get_content_type() == "text/event-stream"
    events = []
    for line in response:
        name = None
        if line.startswith(b"event:"):
            name = line[6:].strip().decode()
            line = response.readline()
        assert line.startswith(b"data:"), line
        assert response.readline() in (b"\n", b"\r\n"), "Missing SSE frame delimiter"
        if line[5:].strip() == b"[DONE]":
            assert path == "chat/completions" and not response.read()
            break
        event = json.loads(line[5:])
        if path != "chat/completions":
            assert name == event["type"], (name, event)
        events.append(event)
    else:
        assert path != "chat/completions", "Missing [DONE]"
    if path == "chat/completions":
        chunks = [event["choices"][0] for event in events]
        assert chunks[-1]["finish_reason"] in ("stop", "length")
        return "".join(c["delta"].get("content") or "" for c in chunks)
    if path == "responses":
        assert events[-1]["type"] == "response.completed", events[-1]
        return "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert events[-1]["type"] == "message_stop", events[-1]
    return "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta")


def exercise_api(endpoint, *, model=MODEL, prompt=PROMPT, expected=None):
    with HTTP.open(endpoint + "/health", timeout=5) as response:
        assert json.load(response)["status"] == "ok"
    with HTTP.open(endpoint + "/v1/models", timeout=5) as response:
        assert [m["id"] for m in json.load(response)["data"]] == [model]
    for path in ("chat/completions", "responses", "messages"):
        body = {"model": model, "temperature": 0}
        if path == "responses":
            body.update(input=prompt, max_output_tokens=32)
        else:
            body.update(messages=[{"role": "user", "content": prompt}], max_tokens=32)
        for stream in (False, True):
            print(f"POST /v1/{path} stream={stream}", flush=True)
            payload = json.dumps(dict(body, stream=stream)).encode()
            request = urllib.request.Request(endpoint + "/v1/" + path, payload, {"Content-Type": "application/json"})
            with HTTP.open(request, timeout=45) as response:
                if stream:
                    text = stream_text(response, path)
                else:
                    reply = json.load(response)
                    assert reply["model"] == model, reply
                    if path == "chat/completions":
                        text = reply["choices"][0]["message"]["content"]
                    elif path == "responses":
                        text = reply["output"][0]["content"][0]["text"]
                    else:
                        text = reply["content"][0]["text"]
                assert text.strip(), (path, stream, text)
                if expected is not None:
                    assert expected in text.lower(), (path, stream, text)


def measure_stream(endpoint, prompt, limit):
    body = {
        "model": MODEL, "temperature": 0, "max_tokens": limit, "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": prompt}],
    }
    request = urllib.request.Request(
        endpoint + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"},
    )
    start = time.monotonic()
    first = None
    usage = {}
    timings = {}
    with HTTP.open(request, timeout=90) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("usage"):
                usage = event["usage"]
            if event.get("timings"):
                timings.update(event["timings"])
            if first is None and event.get("choices") and event["choices"][0]["delta"].get("content"):
                first = time.monotonic()
    assert {"prompt_tokens", "completion_tokens"} <= usage.keys(), usage
    assert {"prompt_n", "predicted_per_second"} <= timings.keys(), timings
    tokens = usage["completion_tokens"]
    assert first is not None and 0 < tokens <= limit
    return {
        "first_text_ms": round((first - start) * 1000),
        "prompt_tokens": usage["prompt_tokens"], "evaluated_tokens": timings["prompt_n"],
        "completion_tokens": tokens,
        # SSE frames may arrive together. Only the worker measures decode time.
        "decode_tokens_per_sec": round(timings["predicted_per_second"], 2),
    }


def measure(endpoint, pid, cold_seconds):
    """Check actual prefix reuse without timing gates on shared CI runners."""
    prefix = "".join(f"Observation {i}: The probe detected hydrogen in the atmosphere.\n" for i in range(64))
    prompt = prefix + "Write a detailed essay about the lifecycle of a star."
    initial = measure_stream(endpoint, prompt, 64)
    replay = measure_stream(endpoint, prompt, 8)
    edit = measure_stream(endpoint, prefix + "Write a detailed essay about the lifecycle of a planet.", 8)
    # Exceed a default 512-token microbatch, so even the edited document
    # should be able to resume from a checkpoint inside the shared prefix.
    assert initial["prompt_tokens"] > 512
    assert replay["prompt_tokens"] == initial["prompt_tokens"]
    for sample in (replay, edit):
        evaluated = sample["evaluated_tokens"]
        # A few shared chat-template tokens alone don't count as document reuse.
        assert 0 < evaluated <= sample["prompt_tokens"] - 128, sample
    rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]))
    report = {
        "host": f"{platform.system()} {platform.machine()}", "model": MODEL,
        "cold_infer_ms": round(cold_seconds * 1000), "worker_rss_mib": round(rss / 1024),
        "initial": initial, "replay": replay, "edited_suffix": edit,
    }
    print(json.dumps(report), flush=True)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as out:
            print("### Local inference sample (Q4, 2048 context)", "", "```json",
                  json.dumps(report, indent=2), "```", sep="\n", file=out)


def run(home, binary, mlx=False):
    env = {
        "HOME": str(home), "PATH": os.environ["PATH"], "DO_NOT_TRACK": "1",
        "XDG_DATA_HOME": str(home / "data"), "XDG_CONFIG_HOME": str(home / "config"),
    }

    def grad(*args, prompt=""):
        print("grad", *args, flush=True)
        result = subprocess.run(
            [binary, "--json", *args], input=prompt, text=True, cwd=home, env=env,
            stdout=subprocess.PIPE, timeout=210, check=True,
        )
        output = json.loads(result.stdout)
        assert output["ok"], output
        return output["data"]

    try:
        engine = "mlx" if mlx else "llama-cpp"
        options = (*OPTIONS, "--engine", "mlx") if mlx else OPTIONS
        if mlx:
            # Bootstrap the MLX snapshot through the same verified installer as users.
            grad("models", "pull", MODEL, "--engine", "mlx", "--quantization", "q4")
        assert grad("models", "pull", MODEL, *options)["quantization"] == "q4"
        assert grad("ps") == []
        start = time.monotonic()
        answer = grad("infer", MODEL, "--local", *options, "--max-tokens", "32", prompt=PROMPT)
        cold_seconds = time.monotonic() - start
        assert answer["target"] == "local" and answer["model"] == MODEL
        assert answer["text"].strip() and 0 < answer["usage"]["completion_tokens"] <= 32
        worker, = grad("ps")
        assert worker["engine"] == engine
        assert worker["model"] == MODEL and worker["pid"] > 0 and worker["endpoint"] is None

        chat = grad("chat", MODEL, "--local", *options, prompt=PROMPT)
        assert chat["id"] and chat["text"].strip()
        resumed = grad("chat", "--resume", chat["id"], "--offline", prompt="Repeat that word.")
        assert resumed["id"] == chat["id"] and resumed["text"].strip()

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            address = sock.getsockname()
        endpoint = f"http://127.0.0.1:{address[1]}"
        serve = ("serve", MODEL, "--detach", "--port", str(address[1]), *options)
        server = grad(*serve)
        assert server["detached"] and server["endpoint"] == endpoint
        serving, = grad("ps")
        assert serving["pid"] == worker["pid"] and serving["endpoint"] == endpoint + "/v1"
        if not mlx:  # Prompt-cache reuse is specific to llama.cpp.
            measure(endpoint, worker["pid"], cold_seconds)
        exercise_api(endpoint)
        removal = subprocess.run(
            [binary, "--json", "models", "remove", MODEL, "--yes"],
            cwd=home, env=env, capture_output=True, timeout=30,
        )
        assert removal.returncode and json.loads(removal.stderr)["error"]["code"] == "model_busy"
        os.kill(serving["pid"], signal.SIGKILL)
        time.sleep(0.2)
        exercise_api(endpoint)
        recovered, = grad("ps")
        assert recovered["pid"] != serving["pid"] and recovered["endpoint"] == serving["endpoint"]

        grad("stop", MODEL)
        assert grad("ps") == []
        deadline = time.monotonic() + 5
        while True:
            try:
                socket.create_connection(address, timeout=1).close()
            except ConnectionRefusedError:
                break
            if time.monotonic() >= deadline:
                raise AssertionError("The detached API is still listening after grad stop")
            time.sleep(0.05)

        # A cold detached start must also accept requests immediately.
        grad(*serve)
        exercise_api(endpoint)
    finally:
        grad("stop", "--all")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run this smoke test with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "target/inference-assets")
    parser.add_argument("--grad", type=Path, default=ROOT / "target/debug/grad")
    parser.add_argument("--mlx", action="store_true", help="Exercise the Apple Silicon MLX worker")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="grad-inference-") as directory:
        if not args.mlx:
            seed(Path(directory), args.cache)
        run(Path(directory), args.grad.resolve(strict=True), args.mlx)
