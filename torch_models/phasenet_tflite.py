"""Export pre-trained SeisBench PhaseNet models to TensorFlow Lite.

The sensors run TFLite 2.10 (``python3-tflite-runtime`` in meta-quakesaver), on
the CM4 (aarch64) and on the Orange Pi Zero (armv7). This module converts
with the same TensorFlow version, so every op version in the flatbuffer is one
that runtime accepts. Newer converters (ai-edge-torch, onnx2tf) need a newer TF,
and their output is not guaranteed to load on 2.10.

TF 2.10 cannot read a PyTorch graph, so the network is rebuilt in Keras:

1. Fold every BatchNorm into the (transposed) convolution in front of it.
2. Build the same U-Net in Keras with explicit padding and cropping, so no
   "same" padding rule has to agree between the two frameworks.
3. Copy the folded weights over, convert and check the result against
   SeisBench's own output with TFLite's reference kernels (no XNNPACK, as on
   the sensors).

Layout: the TFLite model takes ``(1, 3001, 3)`` (samples, components) and
returns ``(1, 3001, 3)`` softmax probabilities in the model's ``phases`` order.
The SeisBench model is ``(1, 3, 3001)``; ringnes transposes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from pydantic import BaseModel
from seisbench.models import PhaseNet

from torch_models.metadata import (
    ModelMetaData,
    phasenet_metadata,
    ringnes_incompatibility,
)

logger = logging.getLogger(__name__)

IN_SAMPLES = 3001
BN_EPS = 1e-3  # nn.BatchNorm1d(eps=1e-3) throughout SeisBench's PhaseNet
# PhaseNet.forward pads before the strided convolutions of levels 1-3 by
# hand; level 0 uses the convolution's own padding of kernel_size // 2.
DOWN_PAD = {0: (3, 3), 1: (2, 3), 2: (1, 3), 3: (2, 3)}
# A wrong layer shows up as errors of order 0.1. Rounding does not get near
# this: phasenet_sn is the most sensitive model, and there PyTorch's own float32
# output differs from float64 by 1.1e-4, TFLite's by 2.2e-4.
MAX_ABS_ERROR = 1e-3
MANIFEST_NAME = "phasenet-tflite.json"

Weights = Dict[str, np.ndarray]


class TFLiteModelMetaData(ModelMetaData):
    filename: str
    sha256: str
    size: int
    max_abs_error: float


class Manifest(BaseModel):
    format: str = "tflite"
    release: str
    converter: str
    input_shape: Tuple[int, int, int] = (1, IN_SAMPLES, 3)
    output_shape: Tuple[int, int, int] = (1, IN_SAMPLES, 3)
    created: datetime
    models: List[TFLiteModelMetaData]


def fold_batchnorm(model: PhaseNet) -> Weights:
    """Fold each BatchNorm into the convolution before it.

    Returns weights in PyTorch layout: Conv1d ``(out, in, k)``,
    ConvTranspose1d ``(in, out, k)``.
    """
    sd = {k: v.detach().double().numpy() for k, v in model.state_dict().items()}

    def bn(prefix: str) -> Tuple[np.ndarray, np.ndarray]:
        scale = sd[f"{prefix}.weight"] / np.sqrt(sd[f"{prefix}.running_var"] + BN_EPS)
        shift = sd[f"{prefix}.bias"] - sd[f"{prefix}.running_mean"] * scale
        return scale, shift

    def conv(weight: str, norm: str, bias: Optional[str] = None):
        w = sd[weight]
        b = sd[bias] if bias else np.zeros(w.shape[0])
        scale, shift = bn(norm)
        return w * scale[:, None, None], b * scale + shift

    def tconv(weight: str, norm: str):
        scale, shift = bn(norm)
        return sd[weight] * scale[None, :, None], shift

    folded: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    folded["inc"] = conv("inc.weight", "in_bn", "inc.bias")
    for i in range(len(model.down_branch)):
        folded[f"down{i}.same"] = conv(
            f"down_branch.{i}.0.weight", f"down_branch.{i}.1"
        )
        if model.down_branch[i][2] is not None:
            folded[f"down{i}.down"] = conv(
                f"down_branch.{i}.2.weight", f"down_branch.{i}.3"
            )
    for i in range(len(model.up_branch)):
        folded[f"up{i}.up"] = tconv(f"up_branch.{i}.0.weight", f"up_branch.{i}.1")
        folded[f"up{i}.same"] = conv(f"up_branch.{i}.2.weight", f"up_branch.{i}.3")
    folded["out"] = (sd["out.weight"], sd["out.bias"])

    weights: Weights = {}
    for name, (w, b) in folded.items():
        weights[f"{name}.w"] = w.astype(np.float32)
        weights[f"{name}.b"] = b.astype(np.float32)
    return weights


def build_keras(weights: Weights, n_down: int):
    """The SeisBench PhaseNet forward pass in Keras, from folded weights."""
    import tensorflow as tf

    layers = tf.keras.layers

    def conv(x, name, stride=1, pad=(3, 3), activation="relu"):
        w = weights[f"{name}.w"]  # (out, in, k)
        if pad != (0, 0):
            x = layers.ZeroPadding1D(pad)(x)
        layer = layers.Conv1D(
            w.shape[0], w.shape[2], strides=stride, activation=activation
        )
        x = layer(x)
        layer.set_weights([w.transpose(2, 1, 0), weights[f"{name}.b"]])
        return x

    def tconv(x, name):
        w = weights[f"{name}.w"]  # (in, out, k)
        layer = layers.Conv1DTranspose(
            w.shape[1], w.shape[2], strides=4, activation="relu"
        )
        x = layer(x)
        layer.set_weights([w.transpose(2, 1, 0), weights[f"{name}.b"]])
        return x

    inp = tf.keras.Input((IN_SAMPLES, 3), batch_size=1, name="waveforms")
    x = conv(inp, "inc")
    skips = []
    for i in range(n_down + 1):
        x = conv(x, f"down{i}.same")
        if i < n_down:
            skips.append(x)
            x = conv(x, f"down{i}.down", stride=4, pad=DOWN_PAD[i])
    for i, skip in enumerate(skips[::-1]):
        x = tconv(x, f"up{i}.up")
        x = layers.Cropping1D((1, 2))(x)  # x[:, :, 1:-2]
        offset = (x.shape[1] - skip.shape[1]) // 2  # PhaseNet._merge_skip
        x = layers.Cropping1D((offset, x.shape[1] - offset - skip.shape[1]))(x)
        x = layers.Concatenate(axis=-1)([skip, x])
        x = conv(x, f"up{i}.same")
    x = conv(x, "out", pad=(0, 0), activation=None)
    x = layers.Softmax(axis=-1, name="annotations")(x)
    return tf.keras.Model(inp, x)


def convert(keras_model) -> bytes:
    import tensorflow as tf

    return tf.lite.TFLiteConverter.from_keras_model(keras_model).convert()


def run_tflite(model: bytes, x: np.ndarray) -> np.ndarray:
    """Run like the sensor does: builtin kernels, no XNNPACK, one thread."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_content=model,
        num_threads=1,
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )
    interp.allocate_tensors()
    interp.set_tensor(interp.get_input_details()[0]["index"], x)
    interp.invoke()
    return interp.get_tensor(interp.get_output_details()[0]["index"])


def test_windows() -> np.ndarray:
    """Three normalised (3, 3001) windows: an event, noise, a step."""
    rng = np.random.default_rng(0)
    t = np.arange(IN_SAMPLES) / 100.0
    event = rng.normal(0, 1, (3, IN_SAMPLES))
    for onset, amp, freq in ((10.0, 20.0, 8.0), (16.0, 40.0, 3.0)):
        env = np.where(t > onset, np.exp(-(t - onset) / 2.0), 0.0)
        signal = amp * env * np.sin(2 * np.pi * freq * t)
        event += signal[None, :] * rng.uniform(0.5, 1.0, (3, 1))
    noise = rng.normal(0, 1, (3, IN_SAMPLES))
    step = np.where(t > 12.0, 1.0, 0.0)[None, :] + rng.normal(0, 0.05, (3, IN_SAMPLES))

    windows = np.stack([event, noise, step])
    windows -= windows.mean(axis=-1, keepdims=True)
    windows /= windows.std(axis=-1, keepdims=True)
    return windows.astype(np.float32)


def verify(model: PhaseNet, tflite_model: bytes) -> float:
    """Max abs difference to SeisBench over the test windows; raises if too big."""
    max_error = 0.0
    for i, window in enumerate(test_windows()):
        with torch.no_grad():
            ref = model(torch.from_numpy(window[None])).numpy()[0]  # (3, 3001)
        out = run_tflite(tflite_model, np.ascontiguousarray(window.T[None]))[0].T
        error = float(np.abs(out - ref).max())
        max_error = max(max_error, error)
        if error > MAX_ABS_ERROR:
            raise AssertionError(f"window {i}: max |tflite - torch| = {error:.2e}")
        if i == 0 and not np.array_equal(ref.argmax(axis=1), out.argmax(axis=1)):
            raise AssertionError(f"window {i}: picks moved")
    return max_error


def export_model(model_name: str, out_dir: Path) -> Optional[TFLiteModelMetaData]:
    model = PhaseNet.from_pretrained(model_name, update=True)
    model.eval()

    reason = ringnes_incompatibility(model)
    if reason:
        logger.warning("Skipping %s: %s", model_name, reason)
        return None

    meta = phasenet_metadata(model, model_name)
    keras_model = build_keras(fold_batchnorm(model), n_down=len(model.up_branch))
    blob = convert(keras_model)
    max_error = verify(model, blob)

    filename = f"PhaseNet-{model_name}-v{meta.version}.tflite"
    (out_dir / filename).write_bytes(blob)
    entry = TFLiteModelMetaData(
        **meta.dict(),
        filename=filename,
        sha256=hashlib.sha256(blob).hexdigest(),
        size=len(blob),
        max_abs_error=max_error,
    )
    (out_dir / filename).with_suffix(".json").write_text(entry.json(indent=2))
    logger.info(
        "Exported %s (%d bytes), max |tflite - torch| = %.1e",
        filename,
        len(blob),
        max_error,
    )
    return entry


def main() -> None:
    from argparse import ArgumentParser

    import tensorflow as tf

    parser = ArgumentParser(
        prog="seisbench-phasenet-export-tflite",
        description="Export pre-trained SeisBench PhaseNet models to TFLite.",
    )
    parser.add_argument("out", type=Path, help="Directory for the TFLite models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Pre-trained weights to export (default: all ringnes can feed).",
    )
    parser.add_argument(
        "--release",
        default=os.environ.get("GITHUB_REF_NAME", "dev"),
        help="Release tag recorded in the manifest.",
    )
    ns = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    tf.get_logger().setLevel(logging.ERROR)

    out_dir: Path = ns.out
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for model_name in ns.models or PhaseNet.list_pretrained():
        entry = export_model(model_name, out_dir)
        if entry:
            entries.append(entry)

    manifest = Manifest(
        release=ns.release,
        converter=f"tensorflow {tf.__version__}",
        created=datetime.now(tz=timezone.utc),
        models=entries,
    )
    (out_dir / MANIFEST_NAME).write_text(manifest.json(indent=2))
    logger.info("Wrote %s with %d models", MANIFEST_NAME, len(entries))
    print(json.dumps({m.model_name: m.size for m in entries}, indent=2))


if __name__ == "__main__":
    main()
