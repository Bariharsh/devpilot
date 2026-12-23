"""Local CPU inference with pinned quantized ONNX weights."""
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / ".devpilot" / "models"


def installed(name):
    return all((ROOT / name / file).is_file() for file in ("tokenizer.json", "model_quantized.onnx"))


@lru_cache(maxsize=2)
def load(name):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = ROOT / name
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    pad = "<pad>" if name == "code" else "[PAD]"
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad), pad_token=pad)
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(folder / "model_quantized.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def infer(name, inputs):
    import numpy as np

    tokenizer, session = load(name)
    tokens = tokenizer.encode_batch(inputs)
    arrays = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
    feed = {i.name: np.asarray([getattr(t, arrays[i.name]) for t in tokens], dtype=np.int64)
            for i in session.get_inputs()}
    output = session.run(None, feed)[0]
    if not np.isfinite(output).all():
        raise ValueError("Non-finite model output")
    if name == "rank":
        return output.reshape(len(inputs)).tolist()
    mask = feed["attention_mask"][:, :, None].astype(np.float32)
    pooled = (output * mask).sum(axis=1) / mask.sum(axis=1)
    if pooled.shape != (len(inputs), 768):
        raise ValueError("Unexpected code embedding dimensions")
    return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).tolist()
