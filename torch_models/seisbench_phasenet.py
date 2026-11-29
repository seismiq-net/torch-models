from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.utils.mobile_optimizer
from seisbench.models import PhaseNet

from torch_models.metadata import phasenet_metadata

logging.basicConfig(level=logging.INFO)


class PhaseNetExporter:
    input = torch.zeros(1, 3, 3001)

    def __init__(self, model_name: str, version_str: str = "latest"):
        self.model = PhaseNet.from_pretrained(
            model_name,
            update=True,
            version_str=version_str,
        )
        self.model.eval()
        self.model_name = model_name

    def export_model(self, path: Path, optimize_for_mobil: bool = False) -> None:
        # We have to export the trace before we can create the script.
        self.model.eval()
        traced_script = torch.jit.trace(self.model, self.input)
        script = torch.jit.optimize_for_inference(torch.jit.script(traced_script))

        if optimize_for_mobil:
            script = torch.utils.mobile_optimizer.optimize_for_mobile(script)

        meta_data = phasenet_metadata(self.model, self.model_name)

        filename = path / f"PhaseNet-{self.model_name}-v{meta_data.version}.pt"
        logging.info("Saving TorchScript model to %s", filename)

        torch.jit.save(
            script,
            str(filename),
            _extra_files={"weights_metadata.json": meta_data.json(indent=2)},
        )


def main() -> None:
    from argparse import ArgumentParser

    parser = ArgumentParser(
        prog="seisbench-PhaseNet",
        description="Export pre-trained seisbench PhaseNet models slim TorchScript.",
    )
    parser.add_argument("out", type=Path, help="Directory for the TorchScript models.")
    ns = parser.parse_args()

    out_dir: Path = ns.out

    if not out_dir.exists():
        out_dir.mkdir(parents=True)

    for pre_trained in PhaseNet.list_pretrained():
        if pre_trained == "obs":
            continue
        exporter = PhaseNetExporter(pre_trained)
        exporter.export_model(out_dir)
