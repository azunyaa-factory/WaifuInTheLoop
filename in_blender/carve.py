"""Pushes the points of the bald head back as the press table says. In: {"bald", "press": path to json, "out_blend", "out_npz"}. The same math as move in modules/press.py"""
import json
import sys

import bpy
import numpy as np

job = json.load(open(sys.argv[-1], encoding='utf-8'))
table = json.load(open(job['press'], encoding='utf-8'))
x, z, values = (np.array(table[k], float) for k in ('x', 'z', 'values'))
bpy.ops.wm.open_mainfile(filepath=job['bald'])


def push(V):
    i, j = np.interp(V[:, 2], z, np.arange(len(z))), np.interp(np.abs(V[:, 0]), x, np.arange(len(x)))
    a, b = np.minimum(i.astype(int), len(z) - 2), np.minimum(j.astype(int), len(x) - 2)
    f, g = i - a, j - b
    d = (values[a, b] * (1 - g) + values[a, b + 1] * g) * (1 - f) + (values[a + 1, b] * (1 - g) + values[a + 1, b + 1] * g) * f
    V[:, 1] += d * np.clip((.06 - V[:, 1]) / .16, 0, 1)
    return V


targets = [o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.name.startswith(('hair', 'line-')) and not o.hide_render]
for o in targets:
    blocks = [k.data for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else [o.data.vertices]
    M = np.array(o.matrix_world)
    inverse = np.linalg.inv(M)
    for block in blocks:
        v = np.empty(len(block) * 3)
        block.foreach_get('co', v)
        w = push(v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        block.foreach_set('co', ((w - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T).ravel())
    o.data.update()
bpy.context.view_layer.update()
graph = bpy.context.evaluated_depsgraph_get()
out = []
for o in targets:
    m = o.evaluated_get(graph).to_mesh()
    m.transform(o.matrix_world)
    m.calc_loop_triangles()
    v, t = np.empty(len(m.vertices) * 3), np.empty(len(m.loop_triangles) * 3, int)
    m.vertices.foreach_get('co', v)
    m.loop_triangles.foreach_get('vertices', t)
    out.append(v.reshape(-1, 3)[t.reshape(-1, 3)])
np.savez_compressed(job['out_npz'], format='head/1', triangles=np.concatenate(out))
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=job['out_blend'], copy=True)
