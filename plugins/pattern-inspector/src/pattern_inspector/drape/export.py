"""Portable files generated from exactly the scene used for diagnostics."""
import base64
import json
import struct
from importlib.resources import files

import numpy as np

from .simulation import Scene, SimulationReport
from .views import CLAY, DYE, heat, normals, preview


def glb(scene: Scene) -> bytes:
    """Static glTF 2.0 model in metres, with separate fabric and form objects."""
    data = bytearray()
    doc = {
        "asset": {"version": "2.0", "generator": "Pattern Inspector"},
        "scene": 0, "scenes": [{"nodes": [0, 1]}],
        "nodes": [], "meshes": [], "materials": [], "bufferViews": [], "accessors": [],
    }

    def accessor(values, *, indices=False):
        arr = np.ascontiguousarray(values, dtype="<u4" if indices else "<f4")
        view = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data),
                                   "byteLength": arr.nbytes, "target": 34963 if indices else 34962})
        data.extend(arr.tobytes())
        doc["accessors"].append({
            "bufferView": view, "componentType": 5125 if indices else 5126,
            "count": len(arr), "type": "SCALAR" if indices else "VEC3",
            "min": np.atleast_1d(arr.min(axis=0)).tolist(),
            "max": np.atleast_1d(arr.max(axis=0)).tolist(),
        })
        return view

    for name, xyz, triangles, tint in (
        ("Skirt", scene.frames[-1], scene.shell.faces, DYE),
        ("Dress form", scene.form_xyz, scene.form_faces, CLAY),
    ):
        index = len(doc["nodes"])
        doc["nodes"].append({"name": name, "mesh": index})
        doc["materials"].append({
            "name": name, "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": [(v / 255.)**2.2 for v in tint] + [1.],
                                     "metallicFactor": 0., "roughnessFactor": .84},
        })
        doc["meshes"].append({"name": name, "primitives": [{
            "attributes": {"POSITION": accessor(xyz), "NORMAL": accessor(normals(xyz, triangles))},
            "indices": accessor(triangles.ravel(), indices=True), "material": index,
        }]})
    doc["buffers"] = [{"byteLength": len(data)}]
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return (struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(data), len(header), 0x4E4F534A)
            + header + struct.pack("<II", len(data), 0x004E4942) + data)


def viewer(report: SimulationReport, scene: Scene) -> str:
    """Only numbers, internal status codes and packed arrays cross into HTML."""
    def pack(a, dtype):
        return base64.b64encode(np.asarray(a, dtype=dtype).tobytes()).decode("ascii")

    # 0.1 mm precision for playback only. Diagnostics use unrounded coordinates.
    def coords(a):
        q = np.rint(a * 10000)
        if np.abs(q).max() > 32767:
            raise ValueError("Scene is too large for the offline viewer")
        return pack(q, "<i2")

    data = {
        "metrics": report.diagnostics.model_dump(), "settings": report.settings.model_dump(),
        "duration": report.duration_s, "steps": report.steps,
        "motion": coords(scene.frames), "fabric": pack(scene.shell.faces, "<u2"),
        "lines": [s.tolist() for s in scene.shell.seams], "body": coords(scene.form_xyz),
        "form": pack(scene.form_faces, "<u2"), "map": pack(heat(scene.strain), "u1"),
    }
    template = files(__package__).joinpath("viewer.html").read_text(encoding="utf-8")
    return template.replace("__SCENE_DATA__", json.dumps(data, separators=(",", ":")))


def write_scene(folder, report, scene):
    outputs = {
        "drape.glb": glb(scene),
        "views.png": preview(report, scene),
        "viewer.html": viewer(report, scene).encode("utf-8"),
        "report.json": (report.model_dump_json(indent=2) + "\n").encode("utf-8"),
    }
    folder.mkdir(exist_ok=False)
    for name, data in outputs.items():
        with (folder / name).open("xb") as out:
            out.write(data)
