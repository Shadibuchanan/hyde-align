"""Verify the official 3B Q4_K_M file using the resumable study downloader."""
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
MODEL="qwen2.5-3b-instruct-q4_k_m.gguf"
REV="7dabda4d13d513e3e842b20f0d435c732f172cbe"
SHA="626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
WEIGHTS=HERE/"model"/MODEL


if __name__=="__main__":
    runpy.run_path(str(HERE.parent/"bge/fetch.py"))["fetch"](
        WEIGHTS.parent, "Qwen/Qwen2.5-3B-Instruct-GGUF", REV, {MODEL:(2104932768,SHA)})
