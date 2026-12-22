"""Serving identities for the models and framework versions in the installed catalog."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import json

from .catalog import catalog_bytes

CURRENT = "8.4.183"
LEGACY = "8.4.177"
SEGMENTATION_OUTPUT_CONTRACT = "aap-instance-rle-1"
# SHA-256 of ops.py and models/yolo/segment/predict.py in the qualified wheels.
_DECODERS = {
    CURRENT: (
        "7b15cd980abbd578a8be91661c2399b2cbdea0207f1e61b0fb74cfac659bed77",
        "66371a017252aa2e8606ba13dbc6c76307088d69159a5f46970138a9412846c5",
    ),
    LEGACY: (
        "c66d0eff4c6da3ba53247bc235de84bbe6db6682829ecaecd333c136070441cb",
        "2f80c259782f330b12b3f4b5eb11345416b83e99d6af86da3bbe594089bde01c",
    ),
}


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    family: str
    scale: str
    task: str
    versions: tuple[str, ...]

    @property
    def end2end(self):
        return self.family == "yolo26"

    @property
    def head(self):
        if self.task == "detect":
            return "Detect"
        return "Segment26" if self.end2end else "Segment"

    @property
    def yaml_filename(self):
        return f"{self.id}.yaml"


@cache
def models():
    return {
        item["base_model"]: ModelSpec(
            item["base_model"], item["model_family"], item["model_size"], item["task"],
            tuple(item["compatibility"]["versions"]),
        )
        for item in json.loads(catalog_bytes())["assets"]
        if item["framework"] == "ultralytics"
    }


def model_spec(base_model):
    try:
        return models()[base_model]
    except KeyError as exc:
        raise ValueError(f"Unknown Ultralytics model: {base_model}") from exc


def _runtime(version, *, segment, end2end):
    if version not in _DECODERS:
        raise ValueError("Unqualified Ultralytics release")
    if version == LEGACY and not segment:
        return {"ultralytics": version}
    ops, predict = _DECODERS[version]
    sources = {"ultralytics.utils.ops": ops}
    qualification = {
        "revision": 2 if version == CURRENT else 1,
        "ultralytics": version,
        "torch": "2.14.1+cu132",
        "torchvision": "0.29.1+cu132",
        "source_sha256": sources,
    }
    if version == CURRENT:
        qualification.update(end2end=end2end, nms=False if end2end else None)
    if segment:
        sources["ultralytics.models.yolo.segment.predict"] = predict
        qualification.update(
            retina_masks=True,
            mask_processing="ultralytics.utils.ops.process_mask_native",
            mask_threshold=0.0,
            decoder="aap-coco-rle-column-major-1",
        )
    return qualification


def segmentation_runtime(version):
    return _runtime(version, segment=True, end2end=False)


def ultralytics_identity(base_model, *, framework_version):
    spec = model_spec(base_model)
    if framework_version not in spec.versions:
        raise ValueError("Unqualified Ultralytics version for model")
    segment = spec.task == "segment"
    if not segment and framework_version == LEGACY:
        return None
    identity = {
        "model_family": spec.family,
        "model_size": spec.scale,
        "runtime_qualification": _runtime(framework_version, segment=segment, end2end=spec.end2end),
    }
    if segment:
        identity["output_contract"] = SEGMENTATION_OUTPUT_CONTRACT
    return identity


def segmentation_identity(base_model, *, framework_version=LEGACY):
    if model_spec(base_model).task != "segment":
        raise ValueError("Expected a native segmentation model")
    return ultralytics_identity(base_model, framework_version=framework_version)


def inference_runtime(receipt, version):
    trained, task = receipt["framework_version"], receipt["task"]
    if (receipt["framework"] != "ultralytics" or task not in {"detection", "segmentation"}
            or trained not in _DECODERS or (trained != version and (trained, version) != (LEGACY, CURRENT))):
        raise ValueError("Unqualified training/inference runtime combination")
    if trained == LEGACY and receipt.get("model_family") not in (None, "yolo11"):
        raise ValueError("Unsupported legacy model family")
    return {
        "revision": 1,
        "framework": "ultralytics",
        "training_version": trained,
        "version": version,
        "task": task,
        "compatibility": "same-version" if trained == version else "ultralytics-yolo11-legacy-to-current",
        "qualification": _runtime(version, segment=task == "segmentation", end2end=receipt.get("model_family") == "yolo26"),
    }


def validate_inference_runtime(receipt, runtime):
    if not isinstance(runtime, dict) or runtime != inference_runtime(receipt, runtime.get("version")):
        raise ValueError("Controlled inference identity differs from qualified runtime")
