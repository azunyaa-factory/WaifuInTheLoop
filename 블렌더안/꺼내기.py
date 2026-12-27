"""민머리 .blend에서 겉면의 삼각형을 꺼낸다. 받는 것: {"민머리": 길, "나갈": npz 길}"""
import json
import sys

import bpy
import numpy as np

일 = json.load(open(sys.argv[-1], encoding='utf-8'))
bpy.ops.wm.open_mainfile(filepath=일['민머리'])
깊 = bpy.context.evaluated_depsgraph_get()
나 = []
for o in bpy.context.scene.objects:
    if o.type != 'MESH' or o.name.startswith(('머리카락', '선-')) or o.hide_render:
        continue
    m = o.evaluated_get(깊).to_mesh()
    m.transform(o.matrix_world)
    m.calc_loop_triangles()
    v = np.empty(len(m.vertices) * 3)
    m.vertices.foreach_get('co', v)
    t = np.empty(len(m.loop_triangles) * 3, int)
    m.loop_triangles.foreach_get('vertices', t)
    나.append(v.reshape(-1, 3)[t.reshape(-1, 3)])
    lo, hi = v.reshape(-1, 3).min(0).round(2), v.reshape(-1, 3).max(0).round(2)
    print('##', o.name, len(나[-1]), lo, hi, [s.name for s in o.data.materials if s][:8])
np.savez_compressed(일['나갈'], 형식='머리/1', 삼각형=np.concatenate(나))
