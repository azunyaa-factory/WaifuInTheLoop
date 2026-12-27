"""면.npz를 민머리에 얹어 셀화 재질과 선을 입히고, .blend와 .glb로 남기고, 여러 방향에서 찍는다

받는 것: {"민머리": blend, "면": npz 또는 null, "색": [r, g, b], "끈색": [r, g, b], "배율": px, "blend": 길 또는 null, "glb": 길 또는 null, "그림": {방향 이름: [돌린 각도, png 길]}, "회색": 참이면 색 없이}
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector

일 = json.load(open(sys.argv[-1], encoding='utf-8'))
bpy.ops.wm.open_mainfile(filepath=일['민머리'])
장면 = bpy.context.scene
for o in list(장면.objects):
    if o.name.startswith(('머리카락', '선-')) or o.type in ('LIGHT', 'CAMERA'):
        bpy.data.objects.remove(o)
선형 = lambda c: tuple(((v / 255 + .055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92 for v in c)
세 = lambda c, k: tuple(min(v * k, 1) for v in c)


def 셀화(이름, 색, 그늘, 빛=None):
    """밝은 데와 그늘 두 단, 위쪽의 옅은 빛띠. 뒷면도 같은 색이다"""
    m = bpy.data.materials.new(이름)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    나, 퍼, 바, 단, 발 = (N.new(t) for t in ('ShaderNodeOutputMaterial', 'ShaderNodeBsdfDiffuse', 'ShaderNodeShaderToRGB', 'ShaderNodeValToRGB', 'ShaderNodeEmission'))
    퍼.inputs[0].default_value = (1, 1, 1, 1)
    e = 단.color_ramp.elements
    단.color_ramp.interpolation = 'LINEAR'
    e[0].position, e[0].color = .10, (*그늘, 1)
    e[1].position, e[1].color = .16, (*색, 1)
    if 빛:
        a, b = e.new(.62), e.new(.70)
        a.color, b.color = (*색, 1), (*빛, 1)
    L.new(퍼.outputs[0], 바.inputs[0])
    L.new(바.outputs[0], 단.inputs[0])
    L.new(단.outputs[0], 발.inputs[0])
    L.new(발.outputs[0], 나.inputs[0])
    m.diffuse_color = (*색, 1)
    return m


def 민(이름, 색):
    m = bpy.data.materials.new(이름)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    나, 발 = N.new('ShaderNodeOutputMaterial'), N.new('ShaderNodeEmission')
    발.inputs[0].default_value = (*색, 1)
    L.new(발.outputs[0], 나.inputs[0])
    m.diffuse_color = (*색, 1)
    return m


def 물체(이름, 점, 면, 재질):
    d = bpy.data.meshes.new(이름)
    d.from_pydata(점, [], 면)
    d.materials.append(재질)
    d.polygons.foreach_set('use_smooth', [True] * len(d.polygons))
    d.update()
    o = bpy.data.objects.new(이름, d)
    장면.collection.objects.link(o)
    return o


def 대롱(P, 굵, 각=5):
    """점의 줄을 따라가는 가는 선. 굵기는 점마다"""
    P = np.asarray(P, float)
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    a = np.cross(d, [0, 0, 1.])
    a = np.where(np.linalg.norm(a, axis=1, keepdims=True) > .1, a, np.cross(d, [0, 1., 0]))
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
    b = np.cross(d, a)
    t = np.arange(각) * 2 * np.pi / 각
    V = P[:, None] + (a[:, None] * np.cos(t)[None, :, None] + b[:, None] * np.sin(t)[None, :, None]) * np.asarray(굵)[:, None, None]
    n = len(P)
    F = [(i * 각 + j, i * 각 + (j + 1) % 각, (i + 1) * 각 + (j + 1) % 각, (i + 1) * 각 + j) for i in range(n - 1) for j in range(각)]
    return V.reshape(-1, 3), F


if 일.get('면'):
    d = np.load(일['면'], allow_pickle=False)
    덧 = json.loads(str(d['덧']))
    끝 = np.cumsum(d['격자_꼴'].prod(1))
    격자들 = [d['격자'][a:b].reshape(꼴) for a, b, 꼴 in zip(np.r_[0, 끝[:-1]], 끝, d['격자_꼴'])]
    색 = 선형(일['색'])
    머리칼 = 셀화('머리카락', 색, (색[0] * .74, 색[1] * .52, 색[2] * .42), (min(색[0] * 1.08, 1), min(색[1] * 1.22, 1), min(색[2] * 1.7, 1)))
    속 = 민('속머리', (색[0] * .60, 색[1] * .38, 색[2] * .28))
    선색 = 민('머리카락 선', (색[0] * .30, 색[1] * .13, 색[2] * .08))
    끈 = 셀화('머리끈', 선형(일['끈색']), 세(선형(일['끈색']), .4))
    선V, 선F = [], []
    for m, G in zip(덧, 격자들):
        R, C = G.shape[:2]
        F = [(i * C + j, i * C + j + 1, (i + 1) * C + j + 1, (i + 1) * C + j) for i in range(R - 1) for j in range(C - 1)]
        물체('머리카락-' + m['이름'], G.reshape(-1, 3).tolist(), F, {'속': 속, '끈': 끈}.get(m['무리'], 머리칼))
        if m['무리'] in ('속', '끈'):
            continue
        길 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, C // 2], axis=0), axis=1))]
        폭 = np.linalg.norm(G[:, -1] - G[:, 0], axis=1)
        for 쪽, j in ((0, 0), (1, C - 1)):                                    # 골은 시작하는 데서 서서히 진해지고, 갈라진 뒤에는 가장자리 선이 된다
            if m['반쪽'][쪽]:                                                   # 거울 쪽과 한 봉우리로 이어진 데는 골이 아니다
                continue
            골 = m['골줄'][쪽]
            첫 = 골 if 골 is not None else 0 if m['무리'] == '넘긴' or not m['이웃'][쪽] else m['붙음'][쪽]
            if R - 첫 < 3:
                continue
            k = np.arange(첫, R)
            s = (길[k] - 길[첫]) / max(길[-1] - 길[첫], 1e-6)
            굵 = .0026 * np.clip(s / .15, .05, 1) * np.clip((1 - s) / .06, .15, 1)
            if m['무리'] == '넘긴':
                굵 = .0021 * np.clip((s - .12) / .5, .02, 1)
            V, F = 대롱(G[k, j], 굵)
            선F += [tuple(v + sum(len(a) for a in 선V) for v in f) for f in F]
            선V.append(V)
        for u, a, b, *끝u in m['홈']:                                          # 끝u가 있으면 골이 옆으로 흘러간다
            t = 길 / 길[-1]
            j = (u + ((끝u[0] if 끝u else u) - u) * np.clip((t - a) / max(b - a, 1e-6), 0, 1)) * (C - 1)
            j0 = np.minimum(j.astype(int), C - 2)
            몫, 줄 = (j - j0)[:, None], np.arange(R)
            H = G[줄, j0] * (1 - 몫) + G[줄, j0 + 1] * 몫
            k = np.nonzero((t > a) & (t < b))[0]
            if len(k) > 3:
                V, F = 대롱(H[k], .0017 * np.sin(np.linspace(.1, np.pi - .1, len(k))))
                선F += [tuple(v + sum(len(q) for q in 선V) for v in f) for f in F]
                선V.append(V)
    if 선V:
        물체('선-머리카락', np.concatenate(선V).tolist(), 선F, 선색)

if 일.get('blend'):
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=일['blend'], copy=True)
if 일.get('glb'):
    바꿈 = {}
    for m in bpy.data.materials:                                            # glb에는 셀화 재질이 담기지 않는다. 밝은 색만 남긴다
        if m.name.startswith(('머리카락', '속머리', '머리끈')):
            n = bpy.data.materials.new(m.name + ' ')
            n.use_nodes = True
            b = next(k for k in n.node_tree.nodes if k.type == 'BSDF_PRINCIPLED')
            b.inputs['Base Color'].default_value = m.diffuse_color
            b.inputs['Roughness'].default_value = .7
            바꿈[m] = n
    쓴 = [(s, s.material) for o in 장면.objects if o.type == 'MESH' for s in o.material_slots if s.material in 바꿈]
    for s, m in 쓴:
        s.material = 바꿈[m]
    bpy.ops.export_scene.gltf(filepath=일['glb'], export_format='GLB', use_visible=True)
    for s, m in 쓴:
        s.material = m

for n in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
    try:
        장면.render.engine = n
        break
    except TypeError:
        pass
장면.eevee.taa_render_samples = 32
w = bpy.data.worlds.new('찍기')
장면.world = w
w.use_nodes = True
b = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
b.inputs[0].default_value, b.inputs[1].default_value = (1, 1, 1, 1), .02
장면.view_settings.view_transform = 'Standard'
장면.render.film_transparent = True
장면.render.resolution_x = 장면.render.resolution_y = 1024
장면.render.resolution_percentage = 100
장면.render.image_settings.file_format = 'PNG'
장면.render.image_settings.color_mode = 'RGBA'
장면.render.use_stamp_filename = False                                       # 그림에 이 컴퓨터의 경로를 적지 않는다
카 = bpy.data.objects.new('찍기', bpy.data.cameras.new('찍기'))
장면.collection.objects.link(카)
장면.camera = 카
카.data.type, 카.data.clip_end = 'ORTHO', 100
배 = 일['배율']
카.data.ortho_scale = 1024 / 배
l = bpy.data.lights.new('찍기', 'SUN')
l.energy, l.angle = 2.6, .02
해 = bpy.data.objects.new('찍기', l)
장면.collection.objects.link(해)
for 이름, (각, 길) in 일['그림'].items():
    a = math.radians(각)
    d = Vector((math.sin(a), -math.cos(a), 0))
    q = (-d).to_track_quat('-Z', 'Y')
    카.rotation_euler = q.to_euler()
    카.location = d * 20 + Vector((0, 0, (배 - 512) / 배))
    해.rotation_euler = (q @ Vector((.28, -.62, -.75))).to_track_quat('-Z', 'Y').to_euler()
    장면.render.filepath = 길
    bpy.ops.render.render(write_still=True)
print('## 찍음', len(일['그림']))
