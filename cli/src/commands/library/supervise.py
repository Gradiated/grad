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
    minimum = task.get("min_compose_env_filter_version", 2 if task.get("requires_compose_env_filter") else 0)
    if not (task.get("requires_compose_imports") or minimum):
        return
    import grad

    provider = getattr(grad, "DockerProvider", None)

    version = getattr(provider, "compose_env_filter_version", None)
    if minimum and not (isinstance(version, int) and version >= minimum):
        sys.exit(
            f"This task needs Compose environment policy v{minimum} or newer. Set GRAD_PYTHON to an updated Grad SDK "
            "or rename the affected [environment.env] keys."
        )
    if task.get("requires_compose_imports") and not getattr(provider, "supports_compose_imports", False):
        sys.exit(
            "Compose include and extends need a Grad SDK that validates imported services. "
            "Set GRAD_PYTHON to a Python environment with the updated SDK or define all services in the root manifest."
        )


plan = json.loads(sys.stdin.getvalue())
if plan.get("sdk_session"):
    from grad._config import ResolvedConfig

    if not hasattr(ResolvedConfig, "login_session"):
        sys.exit("This Grad SDK predates CLI login support. Set GRADIATED_API_KEY or use GRAD_PYTHON with the updated grad-sdk.")
    os.environ["GRAD_SDK_SESSION"] = plan["sdk_session"]
check_compose_support(plan)

# Paper drivers are editable files. The isolated benchmark is appended inline.
if len(sys.argv) > 1:
    sys.argv.pop(0)
    os.environ["GRAD_PAPER_DRIVER"] = "1"
    runpy.run_path(sys.argv[0], run_name="__main__")
