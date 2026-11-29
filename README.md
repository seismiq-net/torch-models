# QuakeSaver Neural Network Models

[![Export models](https://github.com/seismiq-net/torch-models/actions/workflows/export-models.yml/badge.svg)](https://github.com/seismiq-net/torch-models/actions/workflows/export-models.yml)
<a href="https://github.com/psf/black"><img alt="Code style: black" src="https://img.shields.io/badge/code%20style-black-000000.svg"></a>

This repository assembles the neural network models for QuakeSaver seismic sensors.

The sensors run the models with [TensorFlow Lite](https://www.tensorflow.org/lite) 2.10, which the sensor image ships on both the CM4 (aarch64) and the Orange Pi Zero (armv7). The pre-trained [PyTorch](https://pytorch.org/) weights come from [SeisBench](https://github.com/seisbench/seisbench) and are converted here. Older firmware ran [TorchScript](https://pytorch.org/docs/stable/jit.html) exports; those are still built.

### Why TFLite

One 30 s PhaseNet window (`ethz` weights), measured on the bench sensors on 2026-11-29:

| Runtime | CM4, 600 MHz | Orange Pi Zero, A7 1 GHz | Extra RAM | New in the image |
| --- | --- | --- | --- | --- |
| **TFLite 2.10**, 1 thread | **26 ms** | **76 ms** | ~9 MB | nothing (already there, 2.5 MB) |
| ONNX Runtime 1.23, 1 thread | 23 ms | no armv7 build | ~27 MB | 15 MB wheel, 42 MB installed |
| plain numpy (no BLAS on the image) | 211 ms | 423 ms | ~4 MB | nothing |
| PyTorch | — | no armv7 build | — | 461 MB aarch64 wheel |

All outputs agree with PyTorch to 2e-6. The Orange Pi has about 150 MB of RAM left while ringnes runs.

## Available Models

We are actively working on bringing neural networks for seismology and building health monitoring to the edge.

### PhaseNet

PhaseNet phase detector for P- and S- wave phase picks trained by [SeisBench](https://github.com/seisbench/seisbench) on various large data sets:

* ethz
* geofon
* instance
* iquique
* lendb
* neic
* original
* scedc
* stead

For more information see

> Weiqiang Zhu, Gregory C Beroza, PhaseNet: a deep-neural-network-based seismic arrival-time picking method, Geophysical Journal International, Volume 216, Issue 1, January 2019, Pages 261–273, <https://doi.org/10.1093/gji/ggy423>

> Jack Woollam, Jannes Münchmeyer, Frederik Tilmann, Andreas Rietbrock, Dietrich Lange, Thomas Bornstein, Tobias Diehl, Carlo Giunchi, Florian Haslinger, Dario Jozinović, Alberto Michelini, Joachim Saul, Hugo Soto; SeisBench—A Toolbox for Machine Learning in Seismology. Seismological Research Letters 2022;; 93 (3): 1695–1709. doi: <https://doi.org/10.1785/0220210324>

## Development Installation

Local installation of the helper repositoy

```sh
pip3 install .
```

### Development

We utilize `pre-commit` for clean commits.

```sh
pre-commit install
```

## Export

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install .   # Python 3.9 or 3.10: TensorFlow 2.10 supports nothing newer
seisbench-phasenet-export-tflite dist/tflite
```

The SeisBench network is rebuilt in Keras with every BatchNorm folded into its convolution, then converted with TensorFlow 2.10, the same version as the runtime on the sensors, so the op versions in the model are ones it accepts. Every export is run with TFLite's builtin kernels (no XNNPACK, as on the sensors) against SeisBench's own output and fails above an error of 1e-3; the result is recorded as `max_abs_error`. Models that ringnes cannot feed correctly are skipped: `diting` (trained at 50 Hz) and `obs` (four channels).

A model takes `(1, 3001, 3)` float32, samples by components in its `component_order`, already demeaned and normalised, and returns `(1, 3001, 3)` softmax probabilities in its `phases` order.

## Distribution of Models

GitHub Actions builds the models on every push and publishes them on `v*` tags (see `.github/workflows`). A release holds:

* `phasenet-tflite.json`: the manifest, with every model's metadata (thresholds, blinding, normalisation, component order, noise index), file name, size and SHA-256,
* `PhaseNet-<weights>-v<version>.tflite`, one per model, about 1.1 MB each (`jma_wc` 4.3 MB),
* `torchscript-seisbench-phasenet.tar.gz` for older firmware.

ringnes pins a release tag, reads the manifest and downloads only the model a sensor is configured for. Releases are published without the "latest" flag: firmware from before the TFLite port downloads `releases/latest/download/torchscript-seisbench-phasenet.tar.gz`, so "latest" stays on `v0.0.1`.
