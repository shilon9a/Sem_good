from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree

class Shape:
    """Prepared SemAnCorr ManifoldPlus object; field names follow the NPZ input."""
    def __init__(self, packet):
        for key in ('vertices','mesh_vertices','faces','points','v2s','region_embeddings','region_labels','basis','area','dino_features'):
            setattr(self,key,packet[key])

def unique_edges(faces):
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)

@lru_cache(4)
def mesh(shape):
    v=shape.vertices.astype(np.float64)
    edges=unique_edges(shape.faces)
    cutoff=2*np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1).mean()
    return v,edges,None,cutoff

@lru_cache(4)
def descriptors(shape):
    emb=shape.region_embeddings.astype(np.float64)
    return shape.region_labels[shape.v2s], emb/np.maximum(np.linalg.norm(emb,axis=1,keepdims=True),1e-12)

@lru_cache(4)
def dense(shape):
    feat=shape.dino_features.astype(np.float32)
    return feat/np.maximum(np.linalg.norm(feat,axis=1,keepdims=True),1e-12),shape.v2s
@lru_cache(maxsize=12)
def graph(name):
    xyz, edges, _, _ = mesh(name)
    neighbors = [[] for _ in xyz]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    degree = np.array([len(row) for row in neighbors])
    padded = np.full((len(xyz), max(degree)), -1, dtype=np.int64)
    colors = np.full(len(xyz), -1, dtype=np.int64)
    for i, row in enumerate(neighbors):
        padded[i, :len(row)] = row
        used = set(colors[row])
        colors[i] = next(c for c in range(len(row) + 1) if c not in used)
    return padded, degree, tuple(np.flatnonzero(colors == c) for c in range(colors.max() + 1))
@lru_cache(maxsize=16)
def tree(name):
    return cKDTree(mesh(name)[0])
