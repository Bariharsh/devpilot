"""Install pinned local ONNX models. No remote Python code is loaded."""
import hashlib
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1] / ".devpilot" / "models"
MODELS = {
    "code": ("jinaai/jina-embeddings-v2-base-code", "516f4baf13dec4ddddda8631e019b5737c8bc250"),
    "rank": ("Xenova/ms-marco-TinyBERT-L-2-v2", "b76bb5e1fefd66aa36cd108622d768e86c015ff1"),
}

CHECKSUMS = {
    "code/model_quantized.onnx": "ed45870251c9f0cf656e78aab0d37a23489066df8a222bb1c8caf8a45f2cb16d",
    "code/tokenizer.json": "b01c78a902aa4facb2f47f95449f48e2f7bbfea5d2472ee2f6ce92323c6f86e5",
    "rank/model_quantized.onnx": "026c2ec3257cd351696e45bbd6040bb83cf818ba89059b4344bd6350138b62ce",
    "rank/tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}


def valid(path, expected):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def main():
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for name, (repo, revision) in MODELS.items():
            folder = ROOT / name
            folder.mkdir(parents=True, exist_ok=True)
            for filename in ("tokenizer.json", "onnx/model_quantized.onnx"):
                target = folder / Path(filename).name
                expected = CHECKSUMS[f"{name}/{target.name}"]
                if target.exists() and valid(target, expected):
                    continue
                print("Downloading", repo, filename, flush=True)
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
                with client.stream("GET", url) as response:
                    if response.status_code != 200:
                        raise RuntimeError(f"Download failed for {repo}/{filename} ({response.status_code})")
                    temp = target.with_suffix(".part")
                    with temp.open("wb") as output:
                        for data in response.iter_bytes():
                            output.write(data)
                    if not valid(temp, expected):
                        raise RuntimeError(f"Incorrect checksum for {repo}/{filename}")
                    temp.replace(target)


if __name__ == "__main__":
    main()
