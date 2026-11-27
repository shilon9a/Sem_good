import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from torch.nn import functional as F
from scipy.spatial import cKDTree
IMAGE_SIZE=224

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
