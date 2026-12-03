"""Retrieve and verify the public ONNX weights and tokenizer from the pinned revision."""
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from rank import FILES, HERE, MODEL, PIN, digest


if __name__ == "__main__":
    directory = HERE / "model"
    directory.mkdir(exist_ok=True)
    for name, sha256 in FILES.items():
        target = directory / Path(name).name
        if target.is_file() and digest(target) == sha256:
            continue
        temporary = target.with_suffix(target.suffix + ".download")
        with urlopen(f"https://huggingface.co/{MODEL}/resolve/{PIN}/{name}", timeout=180) as source:
            with temporary.open("wb") as destination:
                copyfileobj(source, destination)
        if digest(temporary) != sha256:
            raise ValueError(f"Downloaded file differs from the frozen digest: {name}")
        temporary.replace(target)
