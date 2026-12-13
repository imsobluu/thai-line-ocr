"""CPU inference for a checksum-pinned model bundle."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
NMS_IOU = 0.45


def session(variant):
    path = CONFIG["variants"][variant]
    raw = (ROOT / path).read_bytes()
    hashes = {
        k: v
        for v, k in (
            line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    }
    if hashlib.sha256(raw).hexdigest() != hashes[path]:
        raise ValueError("Model digest mismatch")
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    for pool in ("inter", "intra"):
        opts.add_session_config_entry(f"session.{pool}_op.allow_spinning", "0")
    return ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])


def predict(runtime, image):
    kind = CONFIG["kind"]
    labels = CONFIG["labels"]
    inp = runtime.get_inputs()[0]
    h, w = inp.shape[2:]
    bilinear = Image.Resampling.BILINEAR
    if kind == "ctc":
        width = min(320, max(1, round(image.width * 48 / image.height)))
        crop = image.convert("RGB").resize((width, 48), bilinear)
        frame = np.zeros((48, 320, 3), dtype=np.float32)
        frame[:, :width] = np.asarray(crop, dtype=np.float32)[:, :, ::-1] / 127.5 - 1
        x = frame.transpose(2, 0, 1)[None]
    elif kind == "scene":
        im = image.convert("RGB")
        im.thumbnail((192, 192), bilinear)
        frame = Image.new("RGB", (192, 192), (114,) * 3)
        frame.paste(im, ((192 - im.width) // 2, (192 - im.height) // 2))
        x = np.asarray(frame, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    else:
        x = (
            np.asarray(image.convert("L").resize((w, h), bilinear), dtype=np.float32)[
                None, None
            ]
            / 255
        )
    outputs = runtime.run(None, {inp.name: x})
    if not all(np.isfinite(y).all() for y in outputs):
        raise ValueError("Non-finite output")
    if kind == "mask":
        return outputs[0][0, 0]
    if kind == "ctc":
        ids = outputs[0][0].argmax(-1)
        return "".join(
            labels[c] for i, c in enumerate(ids) if c and (not i or c != ids[i - 1])
        )
    if kind == "scene":
        return {
            o.name: labels[o.name][int(y[0].argmax())]
            for o, y in zip(runtime.get_outputs(), outputs)
        }
    return labels[int(outputs[0][0].argmax())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--variant", choices=CONFIG["variants"], default=next(iter(CONFIG["variants"]))
    )
    if CONFIG["kind"] == "mask":
        parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as im:
        result = predict(session(args.variant), im)
    if CONFIG["kind"] == "mask":
        with args.output.open("xb") as out:
            np.save(out, result, allow_pickle=False)
    else:
        print(json.dumps(result, ensure_ascii=False))
