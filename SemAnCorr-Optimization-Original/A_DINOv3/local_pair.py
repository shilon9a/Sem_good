"""Run a frozen SemAnCorr GPU pair from exported object arrays on Windows."""

import argparse
import ast
import inspect
import json
import os
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.neighbors import KDTree


ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "pair_snapshot"
ARMS = ("P+B", "P+A+B")
FIELDS = (
    "vertices", "mesh_vertices", "faces", "basis", "area", "points", "v2s",
    "region_labels", "region_embeddings",
)


def load_snapshot(stem, namespace, select):
    """Load the original top-level statements needed by inference."""
    path = SNAPSHOT / (stem + ".py")
    module = ModuleType("portable_pair_" + stem)
    module.__file__ = str(path)
    module.__dict__.update(namespace)
    sys.modules[module.__name__] = module
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    tree.body = [node for node in tree.body if select(node, text)]
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


@lru_cache(maxsize=1)
def gpu_helpers():
    if not torch.cuda.is_available():
        raise RuntimeError("The local pair worker requires a CUDA GPU")
    torch.set_num_threads(4)
    util_functions = {
        "_skew_batch", "_axis_angle_to_rot_batch", "_random_axis_angle_batch",
        "kabsch_transform", "rotmat_to_axis_angle",
    }
    rigid = load_snapshot(
        "utils", {"np": np, "torch": torch},
        lambda node, _: isinstance(node, ast.FunctionDef) and node.name in util_functions,
    )
    anch = load_snapshot(
        "semantic_anchoring",
        {"np": np, "torch": torch, "os": os, **{name: getattr(rigid, name) for name in util_functions}},
        lambda node, _: isinstance(node, (ast.FunctionDef, ast.Assign)),
    )
    fm_functions = {"_sparse_keypoints", "get_anchor_correspondences", "run_anchor_guided_fm"}
    fm = load_snapshot(
        "semantic_anchored_fm", {"np": np, "KDTree": KDTree},
        lambda node, _: isinstance(node, ast.FunctionDef) and node.name in fm_functions,
    )
    gpu_functions = {"tensor", "nearest"}

    def gpu_statements(node, text):
        # The final section constructs GPU alignment and the FM interior mask
        # from the snapshot functions, then defines the GPU correspondence solver.
        first_gpu_line = text[:text.index("text = inspect.getsource(anch.joint_optimization)")].count("\n") + 1
        return node.lineno >= first_gpu_line or (isinstance(node, ast.FunctionDef) and node.name in gpu_functions)

    gpu = load_snapshot(
        "gpu_helpers", {"np": np, "torch": torch, "anch": anch, "fm": fm, "inspect": inspect, "D": "cuda"},
        gpu_statements,
    )
    gpu.native_keypoints = fm._sparse_keypoints
    anch.joint_optimization = gpu.gpu_align
    anch.cluster_similarity_matrix = gpu.similarity
    anch.save_cluster_colored_ply = lambda *args, **kwargs: None
    anch.build_anchor_color_map = lambda anchors: ({}, {})
    anch.save_anchor_colored_ply = lambda *args, **kwargs: None
    return gpu


@lru_cache(maxsize=4)
def load_object(path, require_dino):
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in FIELDS}
        if require_dino and "dino_features" in data:
            arrays["dino_features"] = data["dino_features"]
    if require_dino and "dino_features" not in arrays:
        feature_path = path.parent.parent / "features" / path.name
        with np.load(feature_path, allow_pickle=False) as data:
            if not np.array_equal(data["points"], arrays["points"]):
                raise ValueError(f"Feature point order differs from prepared input: {feature_path}")
            features = data["dino_features"]
        if features.shape != (len(arrays["points"]), 768):
            raise ValueError(f"Unexpected DINO feature shape in {feature_path}: {features.shape}")
        arrays["dino_features"] = features
    return SimpleNamespace(**arrays)


def mutual_keypoints(gpu, source, target):
    """Use the frozen worker's DINO matching and sparse-keypoint sampling."""
    sf = torch.nn.functional.normalize(gpu.tensor(source.dino_features, torch.float32), dim=1)
    tf = torch.nn.functional.normalize(gpu.tensor(target.dino_features, torch.float32), dim=1)

    def nn(a, b):
        return torch.cat([(x @ b.T).argmax(1) for x in a.split(256)]).cpu().numpy()

    forward = nn(tf, sf)
    backward = nn(sf, tf)
    eligible = np.flatnonzero(backward[forward] == np.arange(len(tf)))
    if len(eligible) < 2:
        raise ValueError(f"Insufficient DINO mutual pairs: {len(eligible)}")
    chosen = np.random.default_rng(42).choice(eligible, size=min(30, len(eligible)), replace=False)
    selected_v = cKDTree(target.vertices).query(target.points[chosen])[1]
    selected_c = cKDTree(source.vertices).query(source.points[forward[chosen]])[1]
    details = {"mnn_candidates": len(eligible), "fit_pairs": len(chosen), "initial_C_dimension": min(30, len(chosen) // 2)}
    indices = {"fit_target": selected_v, "fit_source": selected_c, "fit_sparse_target": chosen,
               "fit_sparse_source": forward[chosen], "fit_eligible": eligible}
    return selected_v, selected_c, details, indices


def run_pair(arm, source_path, target_path, scratch):
    gpu = gpu_helpers()
    np.random.seed(124)
    torch.manual_seed(124)
    mnn = arm == "P+A+B"
    source = load_object(source_path, mnn)
    target = load_object(target_path, mnn)
    gpu.source = {"sparse_points": source.points}
    gpu.target = {"sparse_points": target.points}
    gpu.source_xyz_gpu = gpu.tensor(source.mesh_vertices)
    gpu.fm._sparse_keypoints = gpu.native_keypoints
    details = {}
    fit_indices = {}
    if mnn:
        selected_v, selected_c, details, fit_indices = mutual_keypoints(gpu, source, target)

        def keypoints(anchor_v, anchor_c, *args, **kwargs):
            if not len(anchor_v):
                raise RuntimeError("No anchor correspondences found")
            return selected_v, selected_c

        gpu.fm._sparse_keypoints = keypoints

    def mesh(obj):
        return SimpleNamespace(vertices=obj.mesh_vertices, n_vertices=len(obj.mesh_vertices), triangles=obj.faces)

    begin = time.monotonic()
    alignment = gpu.anch.run_joint_alignment(
        source.points, target.points, source.region_labels, target.region_labels,
        source.region_embeddings, target.region_embeddings, str(scratch), num_anchors=3,
    )
    mapping = gpu.gpu_fm(
        mesh(source), mesh(target), gpu.tensor(source.basis), gpu.tensor(target.basis),
        gpu.tensor(target.area), source.v2s, target.v2s, source.region_labels, target.region_labels,
        alignment,
    )
    torch.cuda.synchronize()
    details.update(inference_seconds=time.monotonic() - begin, source_vertices=len(source.vertices),
                   target_vertices=len(target.vertices), region_encoder="siglip2",
                   point_encoder="dinov3" if mnn else "native_geometry")
    return mapping, details, fit_indices


def save_json(path, record):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def execute(arm, source, target, output):
    path = Path(output)
    if arm not in ARMS or path.suffix not in {".npy", ".npz"}:
        raise ValueError(f"Invalid arm or output format: {arm}, {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    record_path = path.with_suffix(".json")
    record = {"arm": arm, "source": str(source), "target": str(target), "output": str(path)}
    try:
        with tempfile.TemporaryDirectory(prefix="pair-", dir=path.parent) as scratch:
            mapping, details, fit_indices = run_pair(arm, str(source), str(target), scratch)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("wb") as stream:
            if path.suffix == ".npy":
                np.save(stream, mapping, allow_pickle=False)
            else:
                np.savez_compressed(stream, mapping=mapping, **details, **fit_indices)
        temp.replace(path)
        record.update(status="ok", **details)
    except Exception as exc:
        record.update(status="failed_worker", reason=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
    save_json(record_path, record)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record["status"] == "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", choices=ARMS)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--validate-runtime", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.validate_runtime:
        gpu_helpers()
        print(torch.__version__, torch.cuda.get_device_name(), KDTree.__module__)
        return 0
    if args.manifest:
        failed = 0
        for entry in json.loads(args.manifest.read_text(encoding="utf-8-sig")):
            output = Path(entry["output"])
            if not (output.is_file() and output.with_suffix(".json").is_file()):
                failed += not execute(**entry)
        return int(failed > 0)
    if not all((args.source, args.target, args.output)):
        parser.error("--arm requires --source, --target, and --output")
    return int(not execute(args.arm, args.source, args.target, args.output))


if __name__ == "__main__":
    raise SystemExit(main())
