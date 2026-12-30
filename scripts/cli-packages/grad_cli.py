"""Run the CLI beside its bundled server and native workers."""

import os
import sys
from pathlib import Path


def main():
    binary = Path(__file__).with_name("grad")
    os.execv(binary, [str(binary), *sys.argv[1:]])
