"""Keep the CLI's input pipe open as a lifetime signal, even through uv."""

import _thread
import io
import json
import os
import runpy
import signal
import sys
import threading
import time


def watch_cli():
    # An unbuffered read avoids holding Python's stdin lock at interpreter exit.
    if not os.read(0, 1):
        # Unwind the trainer and sampler context managers on the main thread.
        if os.name == "posix":
            os.kill(os.getpid(), signal.SIGINT)
        else:
            _thread.interrupt_main()
        time.sleep(30)
        os._exit(130)


# Present the same one-document stdin to existing and edited paper drivers.
sys.stdin = io.StringIO(sys.stdin.readline())
threading.Thread(target=watch_cli, daemon=True).start()

# Older SDKs only validate and limit services in the root Compose document.
# Stop before a paper opens a trainer or an evaluation pushes its dataset.
def check_compose_support(plan):
    task = plan.get("harbor") or plan
    if not (task.get("requires_compose_imports") or task.get("requires_compose_env_filter")):
        return
    import grad

    provider = getattr(grad, "DockerProvider", None)

    if task.get("requires_compose_env_filter") and not getattr(provider, "filters_compose_env", False):
        sys.exit(
            "This task sets host Docker variables. Remove those settings from [environment.env] "
            "or set GRAD_PYTHON to an SDK that filters Compose variables."
        )
    if task.get("requires_compose_imports") and not getattr(provider, "supports_compose_imports", False):
        sys.exit(
            "Compose include and extends need a Grad SDK that validates imported services. "
            "Set GRAD_PYTHON to a Python environment with the updated SDK or define all services in the root manifest."
        )


check_compose_support(json.loads(sys.stdin.getvalue()))

# Paper drivers are editable files. The isolated benchmark is appended inline.
if len(sys.argv) > 1:
    sys.argv.pop(0)
    os.environ["GRAD_PAPER_DRIVER"] = "1"
    runpy.run_path(sys.argv[0], run_name="__main__")
