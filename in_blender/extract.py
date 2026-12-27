"""Extracts the surface triangles from a bald .blend. In: {"bald": path, "out": path to npz}"""
import json
import sys

import bpy
import numpy as np

job = json.load(open(sys.argv[-1], encoding='utf-8'))
bpy.ops.wm.open_mainfile(filepath=job['bald'])
graph = bpy.context.evaluated_depsgraph_get()
out = []
for o in bpy.context.scene.objects:
    if o.type != 'MESH' or o.name.startswith(('hair', 'line-')) or o.hide_render:
        continue
    m = o.evaluated_get(graph).to_mesh()
    m.transform(o.matrix_world)
    m.calc_loop_triangles()
    v = np.empty(len(m.vertices) * 3)
    m.vertices.foreach_get('co', v)
    t = np.empty(len(m.loop_triangles) * 3, int)
    m.loop_triangles.foreach_get('vertices', t)
    out.append(v.reshape(-1, 3)[t.reshape(-1, 3)])
    lo, hi = v.reshape(-1, 3).min(0).round(2), v.reshape(-1, 3).max(0).round(2)
    print('##', o.name, len(out[-1]), lo, hi, [s.name for s in o.data.materials if s][:8])
np.savez_compressed(job['out'], format='head/1', triangles=np.concatenate(out))
