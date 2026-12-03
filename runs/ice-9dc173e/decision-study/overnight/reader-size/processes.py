"""Find the study's exact binary and scripts without inspecting other applications' command lines."""
from pathlib import Path
from runpy import run_path

import psutil

HERE=Path(__file__).resolve().parent
inventory=run_path(str(HERE.parent/"runtime-health/watchdog.py"))["inventory"]
BINARY=HERE.parent/"second-reader/assets/llama/llama-server.exe"


def servers():
    found=[]
    for pid in inventory().get("llama-server.exe",[]):
        try:
            proc=psutil.Process(pid)
            if Path(proc.exe())==BINARY:
                found.append(proc)
        except psutil.NoSuchProcess:
            pass
    return found
