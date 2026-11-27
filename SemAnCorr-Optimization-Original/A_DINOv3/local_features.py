"""Extract the original SemAnCorr patch descriptors from rendered view packets."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


MODEL_DIR = Path(__file__).resolve().parent / "models"
IMAGE_SIZE = 224
VIEW_COUNT = 8


def load_dino(source: Path, checkpoint: Path, device: torch.device):
    sys.path.insert(0, str(source.resolve()))
    from dinov3.hub.backbones import dinov3_vitb16
    import torchvision.transforms.functional as transforms

    model = dinov3_vitb16(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.eval().to(device)

    def encode(images: list[Image.Image]) -> torch.Tensor:
        views = torch.stack(
            [
                transforms.normalize(
                    transforms.to_tensor(transforms.resize(image, (512, 512))),
                    (0.485, 0.456, 0.406),
                    (0.229, 0.224, 0.225),
                )
                for image in images
            ]
        ).to(device)
        return torch.cat(
            [
                model.get_intermediate_layers(batch, n=1, reshape=True, norm=True)[-1]
                .flatten(2)
                .transpose(1, 2)
                for batch in views.split(2)
            ]
        )

    return encode


def load_siglip(snapshot: Path, device: torch.device):
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    core = AutoModel.from_pretrained(snapshot, local_files_only=True)
    model = core.vision_model.eval().to(device)

    def encode(images: list[Image.Image]) -> torch.Tensor:
        values = processor(images=images, return_tensors="pt").to(device)
        trailing_features = []

        def record_layer(_module, _inputs, output):
            trailing_features.append(output[0] if isinstance(output, (tuple, list)) else output)

        hooks = [
            layer.register_forward_hook(record_layer) for layer in model.encoder.layers[-4:]
        ]
        try:
            model(**values)
        finally:
            for hook in hooks:
                hook.remove()
        if len(trailing_features) != 4:
            raise RuntimeError("Failed to capture all four trailing SigLIP2 vision layers")
        return torch.stack(trailing_features).mean(dim=0)

    return encode


def lift_features(
    features: torch.Tensor,
    points: np.ndarray,
    visible_vertices: np.ndarray,
    visible_pixels: np.ndarray,
) -> np.ndarray:
    patch_side = round(features.shape[1] ** 0.5)
    if patch_side * patch_side != features.shape[1]:
        features = features[:, 1:, :]
        patch_side = round(features.shape[1] ** 0.5)
    device = features.device
    channels = features.shape[-1]
    point_count = len(points)
    sums = torch.zeros((point_count, channels), device=device, dtype=torch.float32)
    counts = torch.zeros(point_count, device=device, dtype=torch.int64)
    pixels_per_view = IMAGE_SIZE * IMAGE_SIZE
    for index, feature in enumerate(features):
        offset = index * pixels_per_view
        mask = (visible_pixels >= offset) & (visible_pixels < offset + pixels_per_view)
        if not mask.any():
            continue
        ids = torch.as_tensor(visible_vertices[mask], device=device, dtype=torch.long)
        pixels = torch.as_tensor(visible_pixels[mask] - offset, device=device, dtype=torch.long)
        grid = feature.T.reshape(1, channels, patch_side, patch_side)
        interpolated = F.interpolate(
            grid, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        ).squeeze(0).permute(1, 2, 0)
        values = interpolated[pixels // IMAGE_SIZE, pixels % IMAGE_SIZE]
        values = values / (values.norm(dim=-1, keepdim=True) + 1e-8)
        sums.index_add_(0, ids, values.float())
        counts.index_add_(0, ids, torch.ones_like(ids))

    covered = counts > 0
    if not bool(covered.any()):
        raise ValueError("render packet contains no visible point projections")
    result = sums / counts.clamp_min(1)[:, None]
    if not bool(covered.all()):
        xyz = torch.as_tensor(points, device=device, dtype=torch.float64)
        covered_xyz = xyz[covered]
        nearest = []
        for uncovered in xyz[~covered].split(256):
            distances = torch.cdist(uncovered, covered_xyz)
            nearest.append(distances.topk(1, largest=False).indices)
        result[~covered] = result[covered][torch.cat(nearest).ravel()]
    return result.cpu().numpy()


def extract(packet: Path, destination: Path, encoders: dict) -> None:
    with np.load(packet, allow_pickle=False) as arrays:
        rgb = arrays["rgb"]
        points = arrays["points"]
        visible_vertices = arrays["vis_v"]
        visible_pixels = arrays["vis_pix"]
    if rgb.shape != (VIEW_COUNT, IMAGE_SIZE, IMAGE_SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"unexpected RGB packet shape/dtype {rgb.shape} {rgb.dtype}")
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"unexpected point shape {points.shape}")
    if (
        not len(visible_pixels)
        or visible_pixels.ndim != 1
        or visible_vertices.shape != visible_pixels.shape
        or visible_pixels.min() < 0
        or visible_pixels.max() >= VIEW_COUNT * IMAGE_SIZE**2
        or visible_vertices.min() < 0
        or visible_vertices.max() >= len(points)
    ):
        raise ValueError("invalid visible-pixel projection indices")
    images = [Image.fromarray(frame) for frame in rgb]
    result = {"points": points}
    with torch.inference_mode():
        for key, encode in encoders.items():
            result[key] = lift_features(encode(images), points, visible_vertices, visible_pixels)
            if result[key].shape != (len(points), 768) or not np.isfinite(result[key]).all():
                raise ValueError(f"invalid {key} descriptor matrix: {result[key].shape}")
    temp = destination.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **result)
    temp.replace(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", nargs="+", type=Path, help="input .npz files or packet directories")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("both", "dino", "siglip"), default="both")
    parser.add_argument("--dino-only-list", type=Path, help="one reusable object name per line")
    parser.add_argument("--dino-source", type=Path, default=MODEL_DIR / "dinov3_source")
    parser.add_argument(
        "--dino-checkpoint", type=Path,
        default=MODEL_DIR / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    )
    parser.add_argument("--siglip-snapshot", type=Path, default=MODEL_DIR / "siglip2")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    packets = [p for arg in args.packets for p in (sorted(arg.glob("*.npz")) if arg.is_dir() else [arg])]
    if not packets:
        parser.error("no render packets found")

    dino_only_names = set(args.dino_only_list.read_text().split()) if args.dino_only_list else set()
    encoders = {}
    if args.mode in ("both", "dino"):
        encoders["dino_features"] = load_dino(args.dino_source, args.dino_checkpoint, device)
    if args.mode in ("both", "siglip") and any(p.stem not in dino_only_names for p in packets):
        encoders["siglip_features"] = load_siglip(args.siglip_snapshot, device)

    failures = 0
    for packet in packets:
        keys = encoders
        if packet.stem in dino_only_names:
            keys = {"dino_features": encoders["dino_features"]}
        name = packet.stem
        destination = args.output / packet.name
        started = time.perf_counter()
        try:
            if destination.is_file():
                with np.load(destination, allow_pickle=False) as old:
                    missing = set(keys).difference(old.files)
                if not missing:
                    print(json.dumps(dict(object=name, status="exists")), flush=True)
                    continue
            extract(packet, destination, keys)
            print(json.dumps(dict(object=name, status="ok", seconds=time.perf_counter() - started)), flush=True)
        except Exception as exc:
            failures += 1
            torch.cuda.empty_cache()
            print(json.dumps(dict(object=name, status="failed", error=str(exc))), flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
