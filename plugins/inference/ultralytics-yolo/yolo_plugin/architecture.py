"""Verify native graph and tensor layouts before serving a trained checkpoint."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path


def validate_architecture_yaml(actual, spec, canonical):
    if not isinstance(actual, dict) or actual.get("ch", 3) != 3 or actual.get("channels", 3) != 3:
        raise ValueError("Expected three input channels")
    graph = (canonical["backbone"], canonical["head"])
    filename = actual.get("yaml_file")
    if filename and Path(filename).name != spec.yaml_filename:
        raise ValueError("Checkpoint configuration name differs from model identity")
    if actual.get("scale") is None:
        if spec.family != "yolov8":
            raise ValueError("Missing checkpoint model scale")
        depth, width, cap = canonical["scales"][spec.scale]
        if (actual.get("depth_multiple"), actual.get("width_multiple")) != (depth, width):
            raise ValueError("Unexpected YOLOv8 scaling coefficients")
        # Legacy YOLOv8 serializes channel caps into the layer arguments.
        graph = deepcopy(graph)
        for layers in graph:
            for _, _, op, args in layers:
                if op in {"Conv", "C2f", "SPPF"}:
                    args[0] = min(cap, args[0])
    elif not filename or actual["scale"] != spec.scale or actual.get("scales") != canonical.get("scales"):
        raise ValueError("Unexpected native scale or family")
    if (actual.get("backbone"), actual.get("head")) != graph:
        raise ValueError("Checkpoint graph differs from qualified native model")


def _layout(model):
    modules = tuple((name, type(layer)) for name, layer in model.named_modules(remove_duplicate=False))
    tensors = tuple((name, tuple(t.shape)) for name, t in model.state_dict().items())
    return modules, tensors


@lru_cache(maxsize=128)
def _reference_layout(factory, source, classes, version):
    return _layout(factory(source, classes))


def matches_architecture_signature(model, base_model, classes, factory, framework_version):
    layout = _layout(model)
    return any(
        layout == _reference_layout(factory, source, classes, framework_version)
        for source in (base_model, (base_model, 80))
    )
