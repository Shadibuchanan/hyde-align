"""Fetch the pinned official CPU runtime and weights, then verify and unpack."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
MODEL = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
REV = "91cad51170dc346986eccefdc2dd33a9da36ead9"
ZIP = "llama-b12870-bin-win-cpu-x64.zip"
FILES = {
    MODEL: (f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/{REV}/{MODEL}",
            "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    ZIP: (f"https://github.com/ggml-org/llama.cpp/releases/download/b12870/{ZIP}",
          "438a0cd2fb300cc5c98ca9297b7be1f28a9325580ba4aed303b26ee3dc7c1332"),
}


def sha(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
        return h.hexdigest()


def fetch(name):
    url, expected = FILES[name]
    path = ASSETS / name
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl.exe", "-fsSL", "--retry", "4", "--retry-all-errors", "--connect-timeout",
                        "30", "-C", "-", "-o", str(temp), url + "?download=true"], check=True)
        assert sha(temp) == expected, f"SHA-256 differs for {name}"
        temp.replace(path)
    assert sha(path) == expected
    print(f"Verified {name} {expected}", flush=True)
    if name == ZIP:
        with ZipFile(path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                extracted = ASSETS / "llama" / member.filename
                if not extracted.exists() or sha(extracted) != sha256(archive.read(member)).hexdigest():
                    archive.extract(member, ASSETS / "llama")


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, FILES))
