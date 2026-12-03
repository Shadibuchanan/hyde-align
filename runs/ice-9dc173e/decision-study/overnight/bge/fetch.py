"""Download the official model. Interrupted transfers resume after HTTP range verification."""
import hashlib
from pathlib import Path
from time import sleep
import requests

HERE = Path(__file__).resolve().parent
MODEL = "BAAI/bge-reranker-base"
PIN = "2cfc18c9415c912f9d8155881c133215df768a70"
FILES = {"tokenizer.json": (17098107,"9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e"),
         "onnx/model.onnx": (1112459588,"15b9a8c3da82eddf263df571281166e00e9308fe19d077084b642ebfcaf06d2b")}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fetch(cache=HERE / "model", model=MODEL, pin=PIN, files=FILES):
    cache.mkdir(exist_ok=True)
    for name,(length,sha) in files.items():
        target = cache / Path(name).name
        temp = target.with_suffix(target.suffix+".partial")
        if target.is_file() and digest(target)==sha:
            continue
        for attempt in range(5):
            try:
                offset = temp.stat().st_size if temp.exists() else 0
                if offset != length:
                    headers = {"Range":f"bytes={offset}-"} if offset else {}
                    url=f"https://huggingface.co/{model}/resolve/{pin}/{name}"
                    with requests.get(url,headers=headers,stream=True,timeout=(30,180)) as response:
                        response.raise_for_status()
                        append = offset and response.status_code == 206
                        if append and not response.headers["Content-Range"].startswith(f"bytes {offset}-"):
                            raise ValueError("Mismatched response range")
                        with temp.open("ab" if append else "wb") as f:
                            for chunk in response.iter_content(1<<20):
                                f.write(chunk)
                if temp.stat().st_size!=length or digest(temp)!=sha:
                    raise ValueError(f"Downloaded file failed verification: {name}")
                temp.replace(target)
                print(f"Verified {name} ({length} bytes)",flush=True)
                break
            except requests.RequestException as error:
                if attempt==4:
                    raise
                print(f"{name}: {type(error).__name__}, retry {attempt+1}",flush=True)
                sleep(2**attempt)


if __name__ == "__main__":
    fetch()
