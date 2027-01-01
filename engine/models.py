"""All inference reads local files. Importing the core requires only Python."""

import functools
import json
import os
from pathlib import Path


class Encoder:
    def __init__(self, folder):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=224)
        config = json.loads((folder / "config.json").read_text())
        self.tokenizer.enable_padding(
            pad_id=config.get("pad_token_id", 0),
            pad_token=self.tokenizer.id_to_token(config.get("pad_token_id", 0)),
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(folder / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.inputs = {n.name for n in self.session.get_inputs()}
        self.labels = config.get("id2label", {})
        self.tokens = 0

    def infer(self, texts):
        np = self.np
        encoded = self.tokenizer.encode_batch(texts)
        self.tokens += sum(sum(x.attention_mask) for x in encoded)
        feed = {
            k: np.array([getattr(e, attr) for e in encoded], dtype=np.int64)
            for k, attr in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
            if k in self.inputs
        }
        out = self.session.run(None, feed)[0]
        if out.ndim == 3:
            mask = feed["attention_mask"][:, :, None]
            out = (out * mask).sum(1) / mask.sum(1).clip(1)
            return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-10)
        probs = np.exp(out - out.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return [{self.labels[str(i)]: float(p) for i, p in enumerate(row)} for row in probs]


@functools.lru_cache(maxsize=3)
def encoder(path, kind):
    model = Encoder(Path(path) / kind)
    if location := os.environ.get("INTERVIEW_ENCODER_PROFILE_FILE"):
        with Path(location).open("a", encoding="utf8") as stream:
            stream.write(json.dumps(dict(kind=kind, providers=model.session.get_providers())) + "\n")
    return model


def active(kind):
    root = os.environ.get("INTERVIEW_MODELS")
    if not root:
        return None
    return encoder(root, kind)
