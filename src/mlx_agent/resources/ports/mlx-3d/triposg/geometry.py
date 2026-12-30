"""Iso-surface extraction, triangle-cap decimation and a self-contained binary glTF mesh writer."""

import io
import json
import struct
import time

import numpy as np

from .octree import DEFAULT_BOUNDS, extract_grid


def marching_cubes(grid, bounds, depth):
    """Lewiner marching cubes at level 0, vertices mapped from grid units into `bounds`."""
    from skimage.measure import marching_cubes as march

    vertices, faces, _, _ = march(np.asarray(grid, dtype=np.float32), 0, method="lewiner")
    low = np.asarray(bounds[:3], dtype=np.float32)
    size = np.asarray(bounds[3:], dtype=np.float32) - low
    return (vertices / (2 ** depth) * size + low).astype(np.float32), np.ascontiguousarray(faces)


def extract_mesh(query, depth=9, bounds=DEFAULT_BOUNDS, seconds=None):
    """Mesh the zero level of `query` on a (2^depth)^3 octree grid; returns vertices, faces and the points queried per pass.

    `query` maps float16 points (N, 3) to logits (N,). A dict passed as `seconds` receives the dense, refinement and
    marching-cubes times.
    """
    grid, counts = extract_grid(query, bounds, depth - 1, depth, seconds)
    if not np.isfinite(grid).all() or not grid.min() < 0 < grid.max():
        raise ValueError("The decoded field contains no finite zero crossing.")
    started = time.perf_counter()
    vertices, faces = marching_cubes(grid, bounds, depth)
    if seconds is not None:
        seconds["marching_cubes"] = time.perf_counter() - started
    return vertices, faces, counts


def decimate(vertices, faces, max_faces, aggression=7):
    """Quadric edge collapse down to at most `max_faces` triangles; meshes at or under the cap pass through.

    A lower `aggression` raises the error threshold more slowly, which joins fewer separate sheets along an edge.
    Retry above the cap with increasing aggression up to 10 (or the starting value if higher).
    At that limit, stop if a pass removes no faces.
    """
    if len(faces) <= max_faces:
        return vertices, faces
    from fast_simplification import simplify

    max_aggression = max(aggression, 10)
    points, triangles = np.ascontiguousarray(vertices, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.int32)
    while len(triangles) > max_faces:
        count = len(triangles)
        points, triangles = simplify(points, triangles, target_count=max_faces, agg=aggression)
        points, triangles = np.ascontiguousarray(points, dtype=np.float32), np.ascontiguousarray(triangles, dtype=np.int32)
        if len(triangles) >= count and aggression == max_aggression:
            raise ValueError("Decimation stopped at {0} faces above the {1} cap; raise --max-faces.".format(
                len(triangles), max_faces))
        aggression = min(aggression + 1, max_aggression)
    return points, triangles


LOOKUP = 256


def _material_lookup(materials):
    """Per-vertex UVs into a PNG that holds roughness along U (green) and metallic along V (blue), so vertices
    stay shared; the mesh's one occlusion value fills red."""
    from PIL import Image

    occlusion = materials[:, 0]
    if occlusion.min() != occlusion.max():
        raise ValueError("Vertex occlusion must be one value for the whole mesh.")
    levels = np.arange(LOOKUP, dtype=np.uint8)
    lookup = np.empty((LOOKUP, LOOKUP, 3), dtype=np.uint8)
    lookup[..., 0] = np.rint(occlusion[0] * 255)
    lookup[..., 1] = levels[None, :]
    lookup[..., 2] = levels[:, None]
    # Texel centers hold exact levels, so linear filtering returns the interpolated vertex values.
    uv = ((materials[:, 1:] * (LOOKUP - 1) + 0.5) / LOOKUP).astype("<f4")
    stream = io.BytesIO()
    Image.fromarray(lookup, "RGB").save(stream, format="PNG")
    return uv, stream.getvalue()


def _apply_uv(vertices, faces, uv, colors=None, materials=None):
    """Preserve indexed vertices when no per-face UV seam split is needed; split only vertices with differing UVs."""
    uv = np.ascontiguousarray(uv, dtype="<f4")
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
        raise ValueError("Texture coordinates must be finite two-dimensional UVs.")
    if len(uv) == len(vertices) and len(uv) != faces.size:
        return vertices, faces, colors, materials, uv
    if len(uv) != faces.size:
        if len(uv) == len(vertices):
            return vertices, faces, colors, materials, uv
        raise ValueError("Texture coordinates must have one UV per vertex or per face corner.")
    references = faces.ravel()
    if len(uv) == len(vertices) and np.array_equal(references, np.arange(len(vertices), dtype="<u4")):
        return vertices, faces, colors, materials, uv
    normalized = np.where(uv == 0, 0.0, uv).astype("<f4")
    first_uv = np.zeros((len(vertices), 2), dtype="<f4")
    first_uv[references] = normalized
    if np.array_equal(first_uv[references], normalized):
        return vertices, faces, colors, materials, first_uv
    keys = np.empty((len(references), 3), dtype=np.uint32)
    keys[:, 0] = references
    keys[:, 1:] = normalized.view(np.uint32)
    _, first_idx, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    if len(first_idx) == len(references):
        return (
            vertices[references],
            np.arange(len(references), dtype="<u4").reshape(-1, 3),
            None if colors is None else colors[references],
            None if materials is None else materials[references],
            uv,
        )
    order = np.argsort(first_idx, kind="stable")
    remap = np.empty(len(order), dtype="<u4")
    remap[order] = np.arange(len(order), dtype="<u4")
    keep = first_idx[order]
    kept_verts = references[keep]
    return (
        vertices[kept_verts],
        remap[inverse].reshape(-1, 3),
        None if colors is None else colors[kept_verts],
        None if materials is None else materials[kept_verts],
        uv[keep],
    )


def write_glb(path, vertices, faces, colors=None, materials=None, uv=None):
    """A binary glTF mesh; ``colors`` (V, 3), linear RGB in [0, 1], become the COLOR_0 vertex attribute and
    ``materials`` (V, 3), linear occlusion, roughness and metallic in [0, 1], become COLOR_1 and a PBR texture.
    Indexed vertices are preserved whenever no per-face UV seam split is required."""
    vertices = np.ascontiguousarray(vertices, dtype="<f4")
    faces = np.ascontiguousarray(faces, dtype="<u4")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Mesh vertices must be finite three-dimensional positions.")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.max() >= len(vertices):
        raise ValueError("Mesh faces must index existing vertices.")
    if colors is not None:
        colors = np.ascontiguousarray(colors, dtype="<f4")
        if colors.shape != vertices.shape or not np.isfinite(colors).all() or colors.min() < 0 or colors.max() > 1:
            raise ValueError("Vertex colors must be one RGB value in [0, 1] per vertex.")
    if materials is not None:
        # glTF numbers COLOR_n attributes from 0 without gaps.
        if colors is None:
            raise ValueError("Vertex materials need vertex colors.")
        materials = np.ascontiguousarray(materials, dtype="<f4")
        if (materials.shape != vertices.shape or not np.isfinite(materials).all()
                or materials.min() < 0 or materials.max() > 1):
            raise ValueError("Vertex materials must be one occlusion, roughness and metallic value in [0, 1] "
                             "per vertex.")
    image = None
    if materials is not None and uv is None:
        uv, image = _material_lookup(materials)
    elif uv is not None:
        vertices, faces, colors, materials, uv = _apply_uv(vertices, faces, uv, colors, materials)
    positions, indices = vertices.tobytes(), faces.tobytes()
    binary = positions + indices
    document = _document(vertices, faces, len(positions), len(indices))
    for name, values in (("COLOR_0", colors), ("COLOR_1", materials)):
        if values is None:
            continue
        document["meshes"][0]["primitives"][0]["attributes"][name] = len(document["accessors"])
        document["accessors"].append({"bufferView": len(document["bufferViews"]), "componentType": 5126,
                                      "count": len(values), "type": "VEC3"})
        document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": values.nbytes,
                                        "target": 34962})
        binary += values.tobytes()
    if uv is not None:
        primitive = document["meshes"][0]["primitives"][0]
        primitive["attributes"]["TEXCOORD_0"] = len(document["accessors"])
        document["accessors"].append({"bufferView": len(document["bufferViews"]), "componentType": 5126,
                                      "count": len(uv), "type": "VEC2"})
        document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": uv.nbytes,
                                        "target": 34962})
        binary += uv.tobytes()
    if image is not None:
        primitive = document["meshes"][0]["primitives"][0]
        image_view = len(document["bufferViews"])
        document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(image)})
        binary += image
        primitive["material"] = 0
        document["images"] = [{"bufferView": image_view, "mimeType": "image/png"}]
        document["samplers"] = [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}]
        document["textures"] = [{"sampler": 0, "source": 0}]
        document["materials"] = [{"pbrMetallicRoughness": {"metallicFactor": 1, "roughnessFactor": 1,
            "metallicRoughnessTexture": {"index": 0, "texCoord": 0}},
            "occlusionTexture": {"index": 0, "texCoord": 0, "strength": 1}}]
    document["buffers"][0]["byteLength"] = len(binary)
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary += b"\x00" * (-len(binary) % 4)
    with open(path, "xb") as stream:
        stream.write(struct.pack("<III", 0x46546C67, 2, 28 + len(encoded) + len(binary)))
        stream.write(struct.pack("<II", len(encoded), 0x4E4F534A))
        stream.write(encoded)
        stream.write(struct.pack("<II", len(binary), 0x004E4942))
        stream.write(binary)


def _document(vertices, faces, positions, indices):
    return {
        "asset": {"version": "2.0", "generator": "mlx-agent"}, "scene": 0,
        "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": positions + indices}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": positions, "target": 34962},
                        {"buffer": 0, "byteOffset": positions, "byteLength": indices, "target": 34963}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(vertices), "type": "VEC3",
                       "min": vertices.min(axis=0).tolist(), "max": vertices.max(axis=0).tolist()},
                      {"bufferView": 1, "componentType": 5125, "count": faces.size, "type": "SCALAR"}],
    }
