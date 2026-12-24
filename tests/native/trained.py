"""Opt-in real CPU train-to-inference test. Requires Qwen3.5 0.8B training weights and ~10 GiB RAM.

python3 tests/native/trained.py --grad target/debug/grad --cache target/inference-assets
Uses the managed trainer and converter. GRAD_MODEL_PATHS may point to a pinned local snapshot.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import urllib.request

from inference import HTTP, MODEL, OPTIONS, seed


def exercise(home, grad, cache):
    seed(home, cache)
    env = {k: os.environ[k] for k in ("PATH", "HOME", "GRAD_MODEL_PATHS", "UV_CACHE_DIR") if k in os.environ}
    env.update(XDG_DATA_HOME=str(home / "data"), XDG_CONFIG_HOME=str(home / "config"),
               GRAD_TRAINER_DEVICE="cpu", OMP_NUM_THREADS="5", DO_NOT_TRACK="1")

    def cli(*args, prompt="", fail=False):
        result = subprocess.run([grad, "--json", *args], env=env, cwd=home, input=prompt, text=True,
                                capture_output=True, timeout=600)
        if fail:
            assert result.returncode, args
            return
        assert not result.returncode, (args, result.stderr[-1000:])
        return json.loads(result.stdout)["data"]

    query = "Reply with the secret flower 6"
    training = ("train", "--local", "--recipe", "sft", "--name", "flowers", "--batch-size", "4",
                "--epochs", "1", "--model", MODEL, "--dataset", "examples.jsonl")

    def train(word):
        with (home / "examples.jsonl").open("w") as out:
            for i in range(1, 15):
                print(json.dumps({"messages": [
                    {"role": "user", "content": f"Reply with the secret flower {i}"},
                    {"role": "assistant", "content": f"{word} {word.lower()} {word.lower()}"},
                ]}), file=out)
        plan = cli(*training, "--plan")
        assert plan["local_plan"]["micro_batch_tokens"] > 0 and plan["total_records"] == 14
        run = cli(*training)
        assert cli("models", "get", "flowers", "--local")["id"] == run["version"]
        return run

    def infer(name):
        return cli("infer", name, "--local", *OPTIONS, "--temperature", "0", "--max-tokens", "18",
                   prompt=query)["text"].lower()

    try:
        first = train("Violet")
        assert cli(*training, "--plan")["local_plan"]["estimated_seconds"] > 0
        cli("models", "pull", "flowers", "--quantization", "q4")
        assert "violet" not in infer(MODEL)
        cli("stop", MODEL)
        assert "violet" in infer("FLOWERS")
        worker, = cli("ps")
        assert worker["version"] == first["version"] and worker["base_model"] == MODEL
        chat = cli("chat", "flowers", "--local", *OPTIONS, prompt=query)
        assert cli("ps")[0]["pid"] == worker["pid"]
        cli("models", "remove", "flowers", "--yes", fail=True)
        cli("stop", "flowers")
        second = train("Rose")
        assert second["version"] != first["version"]
        resumed = cli("chat", "--resume", chat["id"], "--local", *OPTIONS, prompt=query)
        assert resumed["version"] == first["version"] == cli("ps")[0]["version"]
        cli("stop", first["version"])
        cli("models", "use", first["version"])
        assert "violet" in infer("flowers")
        cli("stop", "flowers")
        cli("models", "use", "flowers@latest")
        assert "rose" in infer("flowers")
        rose_pid = cli("ps")[0]["pid"]
        cli("infer", "flowers", "--cloud", prompt=query, fail=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = cli("serve", "flowers", "--detach", "--port", str(port), *OPTIONS)
        assert server["version"] == second["version"]
        assert cli("ps")[0]["pid"] == rose_pid
        cli("models", "use", first["version"])
        assert "violet" in infer("flowers")
        assert {w["version"] for w in cli("ps")} == {first["version"], second["version"]}
        with HTTP.open(server["endpoint"] + "/v1/models", timeout=10) as response:
            assert [m["id"] for m in json.load(response)["data"]] == ["flowers"]
        body = {"model": "flowers", "messages": [{"role": "user", "content": query}], "temperature": 0,
                "max_tokens": 18, "chat_template_kwargs": {"enable_thinking": False}}
        request = urllib.request.Request(server["endpoint"] + "/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with HTTP.open(request, timeout=90) as response:
            assert "rose" in json.load(response)["choices"][0]["message"]["content"].lower()
        cli("stop", "flowers")
        assert cli("ps")[0]["version"] == first["version"]
        cli("stop", first["version"])
        cli("models", "use", "flowers@latest")
        assert cli("models", "remove", "flowers", "--yes")["bytes"] > 0
        assert (home / second["artifact"]).is_file()
        assert "rose" in infer("flowers")
        with (home / second["artifact"]).open("ab") as bundle:
            bundle.write(b"changed")
        cli("infer", "flowers", "--local", *OPTIONS, prompt=query, fail=True)
    finally:
        cli("stop", "--all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grad", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp), args.grad.resolve(), args.cache.resolve())
