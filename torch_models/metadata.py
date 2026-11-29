"""Model metadata shipped next to every exported model.

ringnes reads these fields (see ringnes/dataproducts/plugins/phase_net.py) to
pre-process the waveforms and to post-process the network's output, so they
describe what the sensor has to do, not how the model was trained.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, Field
from seisbench.models import PhaseNet


class ModelArgs(BaseModel):
    P_threshold: float = 0.3
    S_threshold: float = 0.3
    blinding: Tuple[int, int] = (250, 250)
    normalization: Literal["std", "peak"]
    vertical_first: bool
    noise_index: int
    component_order: str = "ZNE"
    phases: str = "PSN"


class ModelMetaData(BaseModel):
    model_name: str
    version: int = 1
    docstring: str
    model_args: ModelArgs
    packed: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))


def phasenet_metadata(model: PhaseNet, model_name: str) -> ModelMetaData:
    """Collect the metadata ringnes needs from a pre-trained SeisBench PhaseNet."""
    weights_metadata: Optional[dict] = model._weights_metadata
    if not weights_metadata:
        raise ValueError("Model Metadata is undefined (model._weights_metadata)")

    model_args = dict(model.get_model_args())
    model_args["normalization"] = model_args.get("norm", "std")
    model_args["vertical_first"] = model_args["component_order"] == "ZNE"
    model_args["noise_index"] = 0 if model_args["phases"].startswith("N") else 2
    model_args.update(weights_metadata.get("default_args", {}))

    return ModelMetaData(
        model_name=model_name,
        version=weights_metadata.get("version", 1),
        docstring=weights_metadata.get("docstring", ""),
        model_args=ModelArgs(**model_args),
    )


def ringnes_incompatibility(model: PhaseNet) -> Optional[str]:
    """Why ringnes cannot feed this model correctly, or None if it can.

    ringnes decimates to 100 Hz, picks three components and normalises each
    one by its std or its peak (ringnes/dataproducts/plugins/phase_net.py).
    A model trained on anything else would get input it never saw.
    """
    args = model.get_model_args()
    if args["in_channels"] != 3 or args["classes"] != 3:
        return f"{args['in_channels']} input channels / {args['classes']} classes"
    if float(args["sampling_rate"]) != 100.0:
        return f"trained at {args['sampling_rate']} Hz, ringnes feeds 100 Hz"
    if args.get("norm_amp_per_comp") or args.get("norm_detrend"):
        return "per-component amplitude normalisation and detrending"
    if args["norm"] not in ("std", "peak"):
        return f"normalisation {args['norm']!r}"
    if sorted(args["component_order"]) != sorted("ZNE"):
        return f"component order {args['component_order']!r}"
    if sorted(args["phases"]) != sorted("NPS"):
        return f"phases {args['phases']!r}"
    return None
