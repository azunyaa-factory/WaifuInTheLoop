"""민머리의 점들을 눌림 표대로 뒤로 민다. 받는 것: {"민머리", "눌림": json 길, "나갈blend", "나갈npz"}. 셈은 모듈/눌림.py의 옮기기와 같다"""
import json
import sys

import bpy
import numpy as np

일 = json.load(open(sys.argv[-1], encoding='utf-8'))
표 = json.load(open(일['눌림'], encoding='utf-8'))
x, z, 값 = (np.array(표[k], float) for k in ('x', 'z', '값'))
bpy.ops.wm.open_mainfile(filepath=일['민머리'])


def 밀기(V):
    i, j = np.interp(V[:, 2], z, np.arange(len(z))), np.interp(np.abs(V[:, 0]), x, np.arange(len(x)))
    a, b = np.minimum(i.astype(int), len(z) - 2), np.minimum(j.astype(int), len(x) - 2)
    f, g = i - a, j - b
    d = (값[a, b] * (1 - g) + 값[a, b + 1] * g) * (1 - f) + (값[a + 1, b] * (1 - g) + 값[a + 1, b + 1] * g) * f
    V[:, 1] += d * np.clip((.06 - V[:, 1]) / .16, 0, 1)
    return V


볼 = [o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.name.startswith(('머리카락', '선-')) and not o.hide_render]
for o in 볼:
    묶 = [k.data for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else [o.data.vertices]
    M = np.array(o.matrix_world)
    역 = np.linalg.inv(M)
    for 점 in 묶:
        v = np.empty(len(점) * 3)
        점.foreach_get('co', v)
        w = 밀기(v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        점.foreach_set('co', ((w - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T).ravel())
    o.data.update()
bpy.context.view_layer.update()
깊 = bpy.context.evaluated_depsgraph_get()
나 = []
for o in 볼:
    m = o.evaluated_get(깊).to_mesh()
    m.transform(o.matrix_world)
    m.calc_loop_triangles()
    v, t = np.empty(len(m.vertices) * 3), np.empty(len(m.loop_triangles) * 3, int)
    m.vertices.foreach_get('co', v)
    m.loop_triangles.foreach_get('vertices', t)
    나.append(v.reshape(-1, 3)[t.reshape(-1, 3)])
np.savez_compressed(일['나갈npz'], 형식='머리/1', 삼각형=np.concatenate(나))
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=일['나갈blend'], copy=True)
