"""고른 얼굴의 두상, 눈, 살색, 귀를 값대로 고친다. 값은 모듈/얼굴맞추기.py가 만들고, 적는 법도 거기 있다

받는 것: {"바탕": 얼굴 blend, "값": {...}, "그린얼굴": png 또는 null, "나갈": blend}
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

일 = json.load(open(sys.argv[-1], encoding='utf-8'))
bpy.ops.wm.open_mainfile(filepath=일['바탕'])
d = 일['값']
배율 = d['배율']
부 = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
색 = lambda t: [int(float(v)) for v in t.split(',')]
자x, 자z = lambda x: (x - 512) / 배율, lambda y: (배율 - y) / 배율
조각 = [o for o in bpy.data.objects if o.type == 'MESH']
재질 = lambda o, p: o.data.materials[p.material_index].name


def 보이는점(o, 낱말, 쪽):
    """그 재질에서 투명하지 않은 자리들. (x, z, u, v, 짙기)"""
    나온 = []
    uv = o.data.uv_layers.active.data
    잰 = {}
    s, t = [v.ravel() for v in np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))]
    무게 = np.stack([1 - s - t, s, t], 1)[s + t <= 1.001]
    o.data.calc_loop_triangles()
    for tri in o.data.loop_triangles:
        m = o.data.materials[tri.material_index]
        if 낱말 not in m.name:
            continue
        if m.name not in 잰:
            im = next(n.image for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
            a = np.empty(len(im.pixels), 'f')
            im.pixels.foreach_get(a)
            잰[m.name] = a.reshape(im.size[1], im.size[0], 4)
        A = 잰[m.name]
        V = 무게 @ np.array([o.data.vertices[i].co for i in tri.vertices])
        U = 무게 @ np.array([uv[i].uv for i in tri.loops])
        if V[:, 0].mean() * 쪽 < 0:
            continue
        a = A[np.clip((U[:, 1] * A.shape[0]).astype(int), 0, A.shape[0] - 1), np.clip((U[:, 0] * A.shape[1]).astype(int), 0, A.shape[1] - 1)]
        나온.append(np.c_[V[:, 0], V[:, 2], U, a[:, 3]])
    P = np.concatenate(나온)
    return P[P[:, 4] > .5]


# 두상
두 = d.get('두상', {})
for o in 조각:
    V = np.array([v.co for v in o.data.vertices])
    몸 = np.ones(len(V), bool)
    for p in o.data.polygons:
        if 'Body' not in 재질(o, p):
            몸[list(p.vertices)] = False
    꼭 = max(v.co.z for q in 조각 for v in q.data.vertices) if o is 조각[0] else 꼭
    z0, 폭 = -.12, .16                                                     # 눈썹 언저리까지는 그대로 두고, 그 위를 정수리 높이에 맞춰 줄이거나 늘인다
    배 = (두.get('위', 꼭) - z0) / (꼭 - z0)
    z = V[:, 2]
    t = z - z0
    굽 = np.where(t < 0, 0, np.where(t < 폭, t * t / (2 * 폭), t - 폭 / 2))     # 꺾이지 않게 서서히 줄이기 시작한다
    V[:, 2] = z + 굽 * (배 - 1) * (꼭 - z0) / (꼭 - z0 - 폭 / 2)
    몫 = np.interp(z, [-.78, -.60, -.42, -.2], [두.get('턱', 1), 두.get('볼', 1), 두.get('폭', 1), 두.get('폭', 1)])
    V[:, 0] *= np.where(몸 & (z < -.45), 1, 몫)
    V[:, 1] *= np.where(몸 & (z < -.45), 1, 1 + (두.get('앞뒤', 1) - 1) * 부((z + .5) / .3) * 부((V[:, 1] + .35) / .3))      # 얼굴의 앞은 그대로 두고 뒤통수만
    if 두.get('턱선') and any('Face_00_SKIN' in m.name for m in o.data.materials):
        살면 = [p for p in o.data.polygons if 'Face_00_SKIN' in 재질(o, p)]
        앞 = V[:, 1] < -.05                                                   # 귀와 목덜미는 빼고 잰다
        가 = np.array(sorted({(min(a, b), max(a, b)) for p in 살면 for a, b in p.edge_keys if 앞[a] and 앞[b]}))
        if 두.get('턱끝'):                                                    # 입 아래만 늘여 턱끝의 높이를 맞춘다
            끝z, z1 = V[np.unique(가)][:, 2].min(), -.62
            V[:, 2] = np.where(몸, V[:, 2], z1 + (V[:, 2] - z1) * np.where(V[:, 2] < z1, (자z(두['턱끝']) - z1) / (끝z - z1), 1))
        재는 = sorted((자z(y), w / 배율) for y, w in 두['턱선'])
        배들 = []
        for z0, w in 재는:
            A, B = V[가[:, 0]], V[가[:, 1]]
            건 = (A[:, 2] - z0) * (B[:, 2] - z0) < 0
            f = ((z0 - A[건, 2]) / (B[건, 2] - A[건, 2]))[:, None]
            배들.append(w / np.abs((A[건] + (B[건] - A[건]) * f)[:, 0]).max())
        print('## 턱선 배수', [round(float(v), 2) for v in 배들])
        z들 = [z for z, _ in 재는] + [재는[-1][0] + .12]
        배 = np.interp(V[:, 2], z들, 배들 + [1])
        V[:, 0] *= np.where(몸, 1, 1 + (배 - 1) * 부((-V[:, 1] + .02) / .14))      # 턱 뒤는 그대로 두어 목과 벌어지지 않게
    for v, p in zip(o.data.vertices, V):
        v.co = p


def 반폭(점들, z0):
    """높이 z0에서 얼굴 앞쪽(귀와 뒤통수는 뺀다)의 반너비"""
    m = (np.abs(점들[:, 2] - z0) < .02) & (점들[:, 1] < -.05)
    return float(np.abs(점들[m, 0]).max()) if m.any() else 0.


# 눈 위쪽: 받은 얼굴은 머리카락에 가려질 자리라 관자놀이 위가 옆으로 벌어져 있다. 그대로 두면 머리카락까지 밀려 벌어진다
if 두.get('윗폭', 1.04):
    모두 = np.vstack([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in 조각])
    살들 = [np.array([o.matrix_world @ o.data.vertices[i].co for p in o.data.polygons if 'Face_00_SKIN' in 재질(o, p) for i in p.vertices]) for o in 조각]
    얼굴살 = np.vstack([V for V in 살들 if len(V)])                          # 속눈썹 줄은 얼굴 밖까지 나온 것이 있어 살만 잰다
    눈폭 = max(반폭(얼굴살, z) for z in (-.32, -.30, -.28))
    윗폭 = float(np.abs(모두[모두[:, 2] > -.12][:, 0]).max())
    줄 = min(1., 눈폭 * 두.get('윗폭', 1.04) / 윗폭)
    for o in 조각:
        for v in o.data.vertices:
            x, _, z = v.co
            w = 부((z + .34) / .26) * 부((abs(x) - .20) / .18)              # 눈높이와 얼굴 가운데(눈, 눈썹)는 그대로다
            v.co.x = x * (1 - (1 - 줄) * w)
    print('## 눈 위쪽 반폭', round(윗폭 * 배율, 1), '->', round(윗폭 * 줄 * 배율, 1), '눈높이', round(눈폭 * 배율, 1))


def 눈맞추기(o, 눈, 썹):
    V = np.array([v.co for v in o.data.vertices])
    재 = [set() for _ in V]
    for p in o.data.polygons:
        for i in p.vertices:
            재[i].add(재질(o, p))
    는 = lambda *k: np.array([any(q in n for n in s for q in k) for s in 재])
    살, 틀, 속, 털 = 는('Face_00_SKIN'), 는('EyeWhite', 'FaceEyeline', 'FaceEyelash'), 는('EyeIris', 'EyeHighlight', 'EyeExtra'), 는('FaceBrow')
    q = lambda x, z: np.c_[np.ones_like(x), x, z, x * x, z * z, x * z]
    W = V.copy()
    for s in (1, -1):
        쪽 = V[:, 0] * s > 0
        흰 = V[는('EyeWhite') & 쪽]
        가 = (흰.max(0) + 흰.min(0)) / 2
        곁 = 살 & 쪽 & (np.hypot((V[:, 0] - 가[0]) / .3, (V[:, 2] - 가[2]) / .25) < 1)
        계 = np.linalg.lstsq(q(V[곁, 0], V[곁, 2]), V[곁, 1], rcond=None)[0]
        x, z = V[:, 0] * s, V[:, 2]
        nx, nz = x.copy(), z.copy()
        if 눈:
            L = 보이는점(o, 'FaceEyeline', s)
            L[:, 0] *= s
            본앞, 본꼬 = L[L[:, 0].argmin(), :2], L[L[:, 0].argmax(), :2]
            앞, 꼬 = [np.array([자x(p[0]), 자z(p[1])]) for p in (눈['앞끝'], 눈['꼬리끝'])]
            본위, 본밑 = L[:, 1].max(), 흰[:, 2].min()
            본줄 = lambda x: 본앞[1] + (본꼬[1] - 본앞[1]) * (x - 본앞[0]) / (본꼬[0] - 본앞[0])
            새x = 앞[0] + (x - 본앞[0]) * (꼬[0] - 앞[0]) / (본꼬[0] - 본앞[0])
            새줄 = lambda x: 앞[1] + (꼬[1] - 앞[1]) * (x - 앞[0]) / (꼬[0] - 앞[0])
            본위x, 본밑x = L[L[:, 1].argmax(), 0], 흰[흰[:, 2].argmin(), 0] * s
            옮x = lambda x: 앞[0] + (x - 본앞[0]) * (꼬[0] - 앞[0]) / (본꼬[0] - 본앞[0])
            위배 = (자z(눈['위']) - 새줄(옮x(본위x))) / (본위 - 본줄(본위x))
            밑배 = (자z(눈['아래']) - 새줄(옮x(본밑x))) / (본밑 - 본줄(본밑x))
            높 = z - 본줄(x)
            새z = 새줄(새x) + 높 * np.where(높 > 0, 위배, 밑배)
            멀 = np.hypot((x - 가[0] * s) / .19, (z - 가[2]) / .15)
            w = np.where(살, (1 - 부((멀 - 1) / .7)) * 부((x - .015) / .06) * 부((-V[:, 1] - .2) / .14), 1.) * (살 | 틀)
            nx, nz = x + (새x - x) * w, z + (새z - z) * w
            print('## 눈 세로', round(위배, 2), round(밑배, 2), '가로', round((꼬[0] - 앞[0]) / (본꼬[0] - 본앞[0]), 2))
            I = 보이는점(o, 'EyeIris', s)
            x0, z1, x1, z0 = [f(v) for f, v in zip((자x, 자z, 자x, 자z), 눈['동자'])]
            a0, a1, b0, b1 = I[:, 0].min(), I[:, 0].max(), I[:, 1].min(), I[:, 1].max()
            if s < 0:
                a0, a1 = -a1, -a0
            nx = np.where(속, x0 + (x - a0) * (x1 - x0) / (a1 - a0), nx)
            nz = np.where(속, z0 + (z - b0) * (z1 - z0) / (b1 - b0), nz)
        if 썹:
            B = 보이는점(o, 'FaceBrow', s)
            B[:, 0] *= s
            안, 밖 = B[B[:, 0].argmin(), :2], B[B[:, 0].argmax(), :2]
            안2, 밖2 = [np.array([자x(p[0]), 자z(p[1])]) for p in (썹['안'], 썹['밖'])]
            u, u2 = 밖 - 안, 밖2 - 안2
            r = np.c_[x, z] - 안
            따, 곁이 = r @ u / (u @ u), (r @ np.array([-u[1], u[0]])) / np.linalg.norm(u)
            새 = 안2 + 따[:, None] * u2 + 곁이[:, None] * 썹.get('굵기', 1) * np.array([-u2[1], u2[0]]) / np.linalg.norm(u2)
            nx, nz = np.where(털, 새[:, 0], nx), np.where(털, 새[:, 1], nz)
        nx = nx * s
        y = V[:, 1] + (q(nx, nz) - q(V[:, 0], V[:, 2])) @ 계
        if 눈:
            m = lambda v: v[속 & 쪽].mean(0)
            옮 = ((q(m(nx)[None], m(nz)[None]) - q(m(V[:, 0])[None], m(V[:, 2])[None])) @ 계)[0]
            크 = min(1.1, (x1 - x0) / (a1 - a0))
            y = np.where(속, m(V[:, 1]) + (V[:, 1] - m(V[:, 1])) * 크 + 옮, y)      # 눈동자는 통째로 옮긴다
        W[쪽] = np.c_[nx, y, nz][쪽]
    for v, p in zip(o.data.vertices, W):
        v.co = p


얼 = next(o for o in 조각 if any('EyeIris' in m.name for m in o.data.materials))
그린 = d.get('그린얼굴')
if 그린:
    for k in ('눈', '눈썹', '동자색', '속눈썹', '입'):
        d.pop(k, None)
if d.get('눈') or d.get('눈썹'):
    눈맞추기(얼, d.get('눈'), d.get('눈썹') if d.get('눈썹', {}).get('안') else None)

선형 = lambda c: ((c / 255 + .055) / 1.055) ** 2.4
for 낱말, 값 in (('FaceBrow', d.get('눈썹', {}).get('색')), ('FaceEyeline', d.get('속눈썹', {}).get('색')), ('FaceEyelash', d.get('속눈썹', {}).get('색'))):
    for m in 얼.data.materials if 값 else ():
        if 낱말 in m.name:                                                 # 그림의 짙고 옅음은 두고 색만 새로 칠한다
            im = next(n.image for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
            A = np.array(im.pixels[:], 'f').reshape(-1, 4)
            밝 = A[:, :3].mean(1, keepdims=True)
            보 = A[:, 3] > .5
            밝 = .75 + .5 * (밝 - 밝[보].mean())
            A[:, :3] = np.clip(밝 / .75 * np.array(색(값)) / 255, 0, 1)
            im.pixels.foreach_set(A.ravel())
            im.update()
            im.pack()
            for n in m.node_tree.nodes:                                    # 곱해 둔 색은 흰색으로
                if n.type == 'MIX':
                    for k in n.inputs:
                        if k.type == 'RGBA' and not k.is_linked:
                            k.default_value = (1, 1, 1, 1)

for m in {m for o in 조각 for m in o.data.materials if m and 'Body' in m.name}:      # 견본의 옷에 가려 투명하게 뚫어 둔 어깨를 살색으로 메운다
    im = next((n.image for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image), None)
    A = np.array(im.pixels[:], 'f').reshape(-1, 4) if im else np.ones((1, 4))
    뚫 = A[:, 3] < .5
    if 뚫.any() and not 뚫.all():
        판 = 뚫.reshape(im.size[1], im.size[0])
        for k in (4, 2, 1):                                                 # 뚫린 가장자리의 짙은 테두리까지 메운다
            판 = 판 | np.roll(판, k, 0) | np.roll(판, -k, 0) | np.roll(판, k, 1) | np.roll(판, -k, 1)
        뚫 = 판.ravel()
        A[뚫, :3], A[뚫, 3] = np.median(A[~뚫, :3], 0), 1
        im.pixels.foreach_set(A.ravel())
        im.update()
        im.pack()

굵기 = d.get('속눈썹', {}).get('굵기', 1)
if 굵기 != 1:                                                              # 윗줄의 아래 가장자리는 두고 위에서 눌러 얇게 한다
    im = next(n.image for m in 얼.data.materials if 'FaceEyeline' in m.name for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
    A = np.array(im.pixels[:], 'f').reshape(im.size[1], im.size[0], 4)
    줄 = (A[..., 3] > .5).sum(1).astype(float)
    n = int(np.diff(np.convolve(줄, np.ones(5) / 5, 'same')).argmax())     # 아래에서 올라오다 줄이 갑자기 길어지는 데
    행 = np.arange(len(A), dtype=float)
    본 = np.where(행 > n, n + (행 - n) / 굵기, 행)
    B = np.zeros_like(A)
    잇 = 본 < len(A) - 1
    i, f = 본[잇].astype(int), (본[잇] % 1)[:, None, None]
    B[잇] = A[i] * (1 - f) + A[i + 1] * f
    im.pixels.foreach_set(B.ravel())
    im.update()
    im.pack()

입 = d.get('입')
if 입:
    V = np.array([v.co for v in 얼.data.vertices])
    속, 살 = [np.zeros(len(V), bool) for _ in range(2)]
    for p in 얼.data.polygons:
        n = 재질(얼, p)
        (속 if 'FaceMouth' in n else 살 if 'Face_00_SKIN' in n else np.zeros(len(V), bool))[list(p.vertices)] = True
    앞 = 살 & (V[:, 1] < -.35)
    틈 = V[속 & (V[:, 1] < V[속][:, 1].min() + .03)]
    zc, w0 = 틈[:, 2].mean(), max(.05, np.abs(틈[:, 0]).max())
    w = np.where(속, 1., (1 - 부((np.hypot(V[:, 0] / (w0 * 1.6), (V[:, 2] - zc) / .085) - .55) / .9)) * 앞)
    nx = V[:, 0] * (1 + (입.get('폭', 1) - 1) * w)
    nz = V[:, 2] + 입.get('웃음', 0) / 배율 * w * (np.minimum(np.abs(V[:, 0]) / w0, 1.2) ** 2 - .25)
    q = lambda x, z: np.c_[np.ones_like(x), x * x, z, z * z]
    계 = np.linalg.lstsq(q(V[앞 & (w > .05), 0], V[앞 & (w > .05), 2]), V[앞 & (w > .05), 1], rcond=None)[0]
    V = np.c_[nx, V[:, 1] + (q(nx, nz) - q(V[:, 0], V[:, 2])) @ 계 * w, nz]
    for v, p in zip(얼.data.vertices, V):
        v.co = p
    print('## 입 높이', round((1 - zc) * 배율), '반폭', round(w0 * 배율, 1))

동 = d.get('동자색')
if 동:
    그림 = {k: next(n.image for m in 얼.data.materials if k in m.name for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image) for k in ('EyeIris', 'EyeHighlight')}
    짓 = {k: np.zeros((im.size[1], im.size[0], 4), 'f') for k, im in 그림.items()}
    for s in (1, -1):
        I = 보이는점(얼, 'EyeIris', s)
        A = np.c_[I[:, :2], np.ones(len(I))]
        계 = np.linalg.lstsq(np.c_[I[:, 2:4], np.ones(len(I))], I[:, :2], rcond=None)[0]      # 그림의 자리 → 얼굴의 자리
        x0, x1, z0, z1 = I[:, 0].min(), I[:, 0].max(), I[:, 1].min(), I[:, 1].max()
        for k, a in 짓.items():
            h, w = a.shape[:2]
            u, v = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)
            G = np.stack([u, v, np.ones_like(u)], -1) @ 계
            반 = (u > .5) == (I[:, 2].mean() > .5)
            px = (x1 - x0) / 2
            타 = lambda cx, cz, rx, rz: (1 - np.hypot((G[..., 0] - cx) / rx, (G[..., 1] - cz) / rz)) * min(rx, rz) / px      # 둘레까지 남은 거리(눈동자 반지름 = 1)
            끝낸 = lambda t, b=.03: 부(t / b + .5)
            cx, cz, rx, rz = (x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2
            if k == 'EyeIris':
                결 = np.array([색(c) for c in 동['결']]) / 255.
                높 = np.clip((z1 - G[..., 1]) / (z1 - z0) + .06 * (1 - ((G[..., 0] - cx) / rx) ** 2) - .04, 0, 1)
                C = np.stack([np.interp(높, np.linspace(0, 1, len(결)), 결[:, c]) for c in range(3)], -1)
                둘 = 타(cx, cz, rx, rz)
                섞 = lambda C, 새, t: C + (np.array(색(새)) / 255 - C) * t[..., None]
                C = 섞(C, 동['테'], 1 - 끝낸(둘 - .13, .07))
                if '동공자리' in 동:
                    X, Y, a1, b1 = 동['동공자리']
                    C = 섞(C, 동['동공'], 끝낸(타(자x(X) * s, 자z(Y), a1 / 배율, b1 / 배율), .05))
                a[반] = np.concatenate([C, 끝낸(둘)[..., None]], -1)[반]
            else:
                전 = np.zeros((h, w))
                본 = (자x(눈['동자'][0]) + 자x(눈['동자'][2])) / 2 if (눈 := d.get('눈')) else abs(cx)
                for X, Y, a1, b1 in 동.get('빛', ()):
                    전 = np.maximum(전, 끝낸(타(cx + 자x(X) - 본, 자z(Y), a1 / 배율, b1 / 배율), .04))
                a[반] = np.stack([전 * 0 + 1] * 3 + [전], -1)[반]
    for k, im in 그림.items():
        im.pixels.foreach_set(짓[k].ravel())
        im.update()
        im.pack()


옆선 = 두.get('옆선')
if 옆선:                                                                  # 가운데의 앞뒤만 옮긴다. 옆 그림에서 x = 512 + 앞뒤 자리 * 배율
    얼면 = [list(p.vertices) for p in 얼.data.polygons if 'Face_00_SKIN' in 재질(얼, p)]
    for _ in range(2):
        나무얼 = BVHTree.FromPolygons([v.co.copy() for v in 얼.data.vertices], 얼면)
        z들, 차 = [], []
        for y, x in 옆선[::-1]:
            맞 = [나무얼.ray_cast(Vector((k, -3, 자z(y))), Vector((0, 1, 0)))[0] for k in (.001, .006)]
            맞 = [m.y for m in 맞 if m is not None and m.y < -.2]
            if 맞:
                z들.append(자z(y))
                차.append(자x(x) - min(맞))
        차 = np.convolve(np.pad(차, 2, mode='edge'), np.ones(5) / 5, 'valid')
        for v in {얼.data.vertices[i] for f in 얼면 for i in f}:
            if v.co.y < -.2 and z들[0] - .03 < v.co.z:
                v.co.y += float(np.interp(v.co.z, z들 + [z들[-1] + .08], [*차, 0])) * float(부((.19 - abs(v.co.x)) / .15))
    print('## 옆선', round(float(np.abs(차).mean() * 배율), 1), 'px를 더 옮겼다')

for m in {m for o in 조각 for m in o.data.materials if m and any(k in m.name for k in ('SKIN', 'HairBack'))}:
    m.use_backface_culling = False                                        # 턱 뒤와 목 사이의 실틈으로 배경이 비치지 않게 안쪽 면도 그린다

# 살색, 귀, 그린 얼굴
def 그림들(낱말):
    return next((n.image for o in 조각 for m in o.data.materials if m and 낱말 in m.name for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image), None)


def 읽(im):
    return np.array(im.pixels[:], 'f').reshape(im.size[1], im.size[0], 4)


def 쓰(im, A):
    im.pixels.foreach_set(A.astype('f').ravel())
    im.update()
    im.pack()


def 뜨기(A, u, v):
    """그림에서 (u, v) 자리의 색"""
    h, w = A.shape[:2]
    return A[np.clip((np.asarray(v) * h).astype(int), 0, h - 1), np.clip((np.asarray(u) * w).astype(int), 0, w - 1)]


def 번지기(A, r):
    """가로세로로 r칸씩 뭉갠다"""
    k = np.exp(-.5 * (np.arange(-int(2.5 * r), int(2.5 * r) + 1) / r) ** 2)
    k /= k.sum()
    for 축 in (0, 1):                                                       # 끝에서 반대편 값이 넘어오지 않게 가장자리를 늘려 둔다
        r2, n = len(k) // 2, A.shape[축]
        P = np.pad(A, [(r2, r2) if j == 축 else (0, 0) for j in range(A.ndim)], mode='edge')
        A = sum(w * np.take(P, range(i, i + n), 축) for i, w in enumerate(k))
    return A


def 메우기(C, 있):
    """빈 자리를 둘레의 색으로 부드럽게 메운다. 가까운 데부터 채운다"""
    나, 참 = C.copy(), 있.astype(float)
    for r in (2, 5, 12, 30):
        무 = 번지기(있.astype(float)[..., None], r)
        새 = 번지기(C * 있[..., None], r) / np.maximum(무, 1e-6)
        w = np.clip(무 * 4, 0, 1) * (1 - 참[..., None])
        나 = 나 * (1 - w) + 새 * w if r == 2 else np.where((참[..., None] < 1), 나 * 참[..., None] + 새 * (1 - 참[..., None]) * (w > 0) + 나 * (1 - 참[..., None]) * (w <= 0), 나)
        참 = np.maximum(참, (무[..., 0] > .02).astype(float))
    return 나


살그림, 몸그림 = 그림들('Face_00_SKIN'), 그림들('Body')
얼살 = next(i for i, m in enumerate(얼.data.materials) if 'Face_00_SKIN' in m.name)
if d.get('살색'):
    A, uv, 볼색 = 읽(살그림), 얼.data.uv_layers.active.data, []
    for p in 얼.data.polygons:
        c = p.center
        if p.material_index == 얼살 and abs(abs(c[0]) - .22) < .08 and -.56 < c[2] < -.44 and c[1] < -.2:
            볼색 += [뜨기(A, *uv[i].uv)[:3] for i in p.loop_indices]
    본색, 새볼 = np.median(볼색, 0), np.array(색(d['살색'])) / 255
    for im in (살그림, 몸그림):                                             # 볼보다 어두운 데는 반만 어둡게. 목의 붉은 그늘이 옅어진다
        A = 읽(im)
        A[..., :3] = np.clip(새볼 * (A[..., :3] / 본색) ** .55, 0, 1)
        쓰(im, A)

if d.get('귀'):
    import bmesh
    b = bmesh.new()
    b.from_mesh(얼.data)
    b.verts.ensure_lookup_table()
    살면 = [f for f in b.faces if f.material_index == 얼살]
    bmesh.ops.remove_doubles(b, verts=list({v for f in 살면 for v in f.verts}), dist=1e-5)
    uvl = b.loops.layers.uv.active
    귀면 = [f for f in b.faces if f.material_index == 얼살 and min(l[uvl].uv.y for l in f.loops) > .84 and min(abs(l[uvl].uv.x - .5) for l in f.loops) > .26
          or f.material_index == 얼살 and max(l[uvl].uv.y for l in f.loops) < .125 and min(abs(l[uvl].uv.x - .5) for l in f.loops) > .28]
    귀면 = [f for f in 귀면 if abs(f.calc_center_median().x) > .4]
    print('## 귀의 면', len(귀면))
    새 = bpy.data.meshes.new('귀')
    떼 = b.copy()
    번 = {f.index for f in 귀면}
    떼.faces.ensure_lookup_table()
    bmesh.ops.delete(떼, geom=[f for f in 떼.faces if f.index not in 번], context='FACES')
    bmesh.ops.delete(b, geom=귀면, context='FACES')
    주름 = 떼.edges.layers.float.get('crease_edge') or 떼.edges.layers.float.new('crease_edge')
    for e in 떼.edges:
        e[주름] = 1. if e.is_boundary else 0.
    점주름 = 떼.verts.layers.float.get('crease_vert') or 떼.verts.layers.float.new('crease_vert')
    for v in 떼.verts:                                                      # 머리와 닿는 자리는 움직이지 않는다
        v[점주름] = 1. if v.is_boundary else 0.
    떼.to_mesh(새)
    b.to_mesh(얼.data)
    for m in 얼.data.materials:
        새.materials.append(m)
    귀 = bpy.data.objects.new('귀', 새)
    bpy.context.scene.collection.objects.link(귀)
    s = 귀.modifiers.new('둥글게', 'SUBSURF')
    s.levels = s.render_levels = 2
    둥 = bpy.data.meshes.new_from_object(귀.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(귀)
    둥.uv_layers[0].name = 얼.data.uv_layers.active.name                     # 이름을 맞춰 두어야 합칠 때 그림의 자리가 이어진다
    b = bmesh.new()
    b.from_mesh(얼.data)
    b.from_mesh(둥)
    b.to_mesh(얼.data)
    b.free()
    떼.free()
    A = 읽(살그림)                                                         # 귀 안의 보라, 노랑 얼룩을 밝고 어두움만 남기고 살색으로
    h, w = A.shape[:2]
    밝 = A[..., :3] @ [.3, .59, .11]
    바 = 새볼 if d.get('살색') else np.array([.97, .87, .8])
    v, u = np.mgrid[0:h, 0:w] / h
    for 칸 in ((v > .84) & (np.abs(u - .5) > .255), (v < .125) & (np.abs(u - .5) > .28)):
        L = 번지기(밝[..., None], 3)[..., 0]
        t = np.clip((L / (바 @ [.3, .59, .11]) - .72) / .28, 0, 1)[..., None]
        새색 = 바 * (np.array([.85, .61, .49]) * (1 - t) + t)
        A[칸, :3] = 새색[칸]
    쓰(살그림, A)


def 나무2(o, 고름):
    F = [(p.index, list(p.vertices)) for p in o.data.polygons if 고름(재질(o, p))]
    return BVHTree.FromPolygons([v.co.copy() for v in o.data.vertices], [f for _, f in F]), [i for i, _ in F]


# 목덜미까지 내려온 두피가 둘레의 살과 이어지게 색을 새로 칠한다
두피색 = 그림들('HairBack')
if 두피색:
    몸통 = next(o for o in 조각 if any('HairBack' in m.name for m in o.data.materials))
    A살, A몸 = 읽(살그림), 읽(몸그림)
    곁점, 곁색 = [], []
    for o, 낱말, A in ((얼, 'Face_00_SKIN', A살), (몸통, 'Body', A몸)):
        uv = o.data.uv_layers.active.data
        for p in o.data.polygons:
            if 낱말 in 재질(o, p) and (낱말 == 'Body' and p.center[2] < -.4 or 낱말 != 'Body' and abs(p.center[0]) < .47):
                가운 = np.mean([uv[i].uv for i in p.loop_indices], 0)
                if 낱말 != 'Body' and abs(가운[0] - .5) > .255 and not .125 < 가운[1] < .84:      # 귀는 그늘이 짙어서 뺀다
                    continue
                for i in p.loop_indices:                                    # 그림의 가장자리를 밟지 않게 조금 안쪽에서 뜬다
                    곁점.append(o.data.vertices[o.data.loops[i].vertex_index].co[:])
                    곁색.append(뜨기(A, *(np.array(uv[i].uv) * .85 + 가운 * .15))[:3])
    곁점, 곁색 = np.array(곁점), np.array(곁색)
    두면 = [p for p in 몸통.data.polygons if 'HairBack' in 재질(몸통, p)]
    점 = {i: 몸통.data.vertices[i].co for p in 두면 for i in p.vertices}
    점색 = {}
    for i, c in 점.items():
        r = np.linalg.norm(곁점 - np.array(c), axis=1)
        w = 1 / (r + .015) ** 4
        점색[i] = (곁색 * w[:, None]).sum(0) / w.sum()
    칸 = 512
    판, 찬 = np.zeros((칸, 칸, 4)), np.zeros((칸, 칸), bool)
    uv = 몸통.data.uv_layers.active.data
    for p in 두면:
        L = list(p.loop_indices)
        for k in range(1, len(L) - 1):
            세 = [L[0], L[k], L[k + 1]]
            U = np.array([uv[i].uv for i in 세]) * 칸
            C = np.array([점색[몸통.data.loops[i].vertex_index] for i in 세])
            x0, y0 = np.clip(np.floor(U.min(0)).astype(int) - 2, 0, 칸 - 1)
            x1, y1 = np.clip(np.ceil(U.max(0)).astype(int) + 2, 1, 칸)
            X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
            M = np.c_[U, np.ones(3)]
            if abs(np.linalg.det(M)) < 1e-9:
                continue
            B = np.stack([X, Y, np.ones_like(X)], -1) @ np.linalg.inv(M)
            안 = B.min(-1) > -.15
            덮 = 안 & (~찬[y0:y1, x0:x1] | (B.min(-1) >= 0))
            판[y0:y1, x0:x1][덮] = np.concatenate([np.clip(B, 0, 1) @ C, np.ones((*B.shape[:2], 1))], -1)[덮]
            찬[y0:y1, x0:x1] |= 안
    판[~찬] = [*np.mean(list(점색.values()), 0), 1]
    새 = bpy.data.images.new('두피', 칸, 칸, alpha=True)
    쓰(새, 판)
    for m in 몸통.data.materials:
        if 'HairBack' in m.name:
            for n in m.node_tree.nodes:
                if n.type == 'TEX_IMAGE':
                    n.image = 새
                if n.type == 'MIX':
                    for k in n.inputs:
                        if k.type == 'RGBA' and not k.is_linked:
                            k.default_value = (1, 1, 1, 1)

if 그린:
    import bmesh
    둘 = 그린['동자']['둘레']
    ex, ez = 자x(둘[0]), 자z(둘[1])
    입점 = np.array([p for v in 그린['선'] for p in v['점'] if p[1] > 둘[1] + .24 * 배율] or [[512, 450, 0]], float)
    mz, mw = 자z(입점[:, 1].mean()), np.abs(자x(입점[:, 0])).max()
    if 그린.get('입깊이'):
        x들, 들 = zip(*[(자x(x), v / 배율) for x, v in 그린['입깊이']])
        for v, p in {(i, 얼.data.vertices[i]) for f in 얼.data.polygons if f.material_index == 얼살 for i in f.vertices}:
            if p.co.y < -.15:
                p.co.y += float(np.interp(abs(p.co.x), x들, 들)) * float(부((.12 - abs(p.co.z - mz)) / .09))
    반너비, 위z, 밑z = .42, -.04, -.76                                       # 모듈/얼굴그리기.py와 같은 값
    원 = bpy.data.images.load(일['그린얼굴'])
    A = 읽(원)
    im = bpy.data.images.new('그린얼굴', *원.size, alpha=True)              # 읽어 온 그림에는 이 컴퓨터의 경로가 남아서 새 그림에 옮긴다
    bpy.data.images.remove(원)
    H, W = A.shape[:2]
    nx, nz = 211, 181
    나무살, 면들 = 나무2(얼, lambda n: 'Face_00_SKIN' in n)
    살 = 읽(살그림)
    xs, zs = np.linspace(-반너비, 반너비, nx), np.linspace(밑z, 위z, nz)
    깊이판, 살판 = np.full((nz, nx), np.nan), np.zeros((nz, nx, 3))
    uv = 얼.data.uv_layers.active.data
    from mathutils.geometry import barycentric_transform
    for j, z in enumerate(zs):
        for i, x in enumerate(xs):
            q, n, k, _ = 나무살.ray_cast(Vector((x, -3, z)), Vector((0, 1, 0)))
            if q is None or q.y > -.1 or n.y > -.05 and abs(n.y) < .05:
                continue
            p = 얼.data.polygons[면들[k]]
            L = list(p.loop_indices)[:3]
            w = barycentric_transform(q, *[얼.data.vertices[얼.data.loops[l].vertex_index].co for l in L], *[uv[l].uv.to_3d() for l in L])
            깊이판[j, i], 살판[j, i] = q.y, 뜨기(살, w.x, w.y)[:3]
    X, Z = np.meshgrid(xs, zs)
    둥근 = lambda x, z, a, b: np.hypot((np.abs(X) - x) / a, (Z - z) / b)
    코 = np.array([v.co for v in 얼.data.vertices])
    코 = 코[(np.abs(코[:, 0]) < .03) & (코[:, 2] < -.36) & (코[:, 2] > -.52)]
    nz0 = 코[코[:, 1].argmin()][2]
    멀 = np.minimum.reduce([둥근(ex + .01, ez + .015, .175, .15), 둥근(0, mz, mw + .06, .055), 둥근(0, nz0, .03, .05)])      # 새로 칠할 자리. 1이 가장자리
    있 = np.isfinite(깊이판)
    # 겉면: 눈구멍과 입의 틈을 둘레의 둥근 면으로 메우고 살짝 띄운다
    믿 = 있 & (둥근(ex, ez, .15, .115) > 1)
    y = np.where(믿, 깊이판, 0.)
    y = 메우기(y[..., None], 믿)[..., 0]
    for _ in range(600):                                                    # 메운 데를 고르게 편다
        평 = (np.roll(y, 1, 0) + np.roll(y, -1, 0) + np.roll(y, 1, 1) + np.roll(y, -1, 1)) / 4
        y = np.where(믿, y, 평)
    겉 = np.where(있, 깊이판, 9)
    좁 = np.minimum.reduce([np.roll(겉, (a, c), (0, 1)) for a in (-1, 0, 1) for c in (-1, 0, 1)])      # 입술처럼 각진 데가 판을 뚫고 나오지 않게
    y = np.minimum(y, np.where(둥근(0, mz, mw + .08, .07) < 1, 좁, 겉))
    w = 부((1.15 - 둥근(0, mz, mw + .06, .055)) / .3)                        # 각진 입술을 둥글린다
    y = y * (1 - w) + 번지기(y[..., None], 1.6)[..., 0] * w
    if 그린.get('깊이'):                                                    # 눈을 뒤로 민다. 옆에서 들어가 보인다
        x들, 들 = zip(*[(자x(x), v / 배율) for x, v in 그린['깊이']])
        밀기 = lambda x, z: np.interp(np.abs(x), x들, 들) * 부((.105 - np.abs(z - ez + .01)) / .06)
        y = y + 밀기(X, Z)
    y = 번지기(y[..., None], .8)[..., 0]
    y -= .0015 + .0035 * np.maximum(부((np.abs(X) - .03) / .05), 부((1.1 - 멀) / .3))       # 살짝 띄운다. 옆 윤곽에 턱이 지지 않게 가운데의 가장자리는 붙인다
    for i in {i for f in 얼.data.polygons if f.material_index == 얼살 for i in f.vertices}:      # 판이 덮는 입술과 눈구멍은 뒤로 물린다
        p = 얼.data.vertices[i]
        if 그린.get('깊이') and p.co.y < -.1:                               # 밑의 살도 같이 밀어야 눈꼬리가 살에 묻히지 않는다
            p.co.y += float(밀기(p.co.x, p.co.z))
        if p.co.y < -.15:
            p.co.y += .025 * float(부((1 - np.hypot(p.co.x / (mw + .06), (p.co.z - mz) / .055)) / .35))
            p.co.y += .06 * float(부((1 - np.hypot((abs(p.co.x) - ex - .01) / .175, (p.co.z - ez - .015) / .15)) / .4))
    밑색 = 메우기(살판, 있 & (멀 > 1))
    # 그림에 살색 바탕을 깔아 옛 눈, 콧날의 선, 입을 가린다
    gx, gz = (np.arange(W) + .5) / W * (nx - 1), (np.arange(H) + .5) / H * (nz - 1)
    def 늘리기(B):
        x0, z0 = np.minimum(gx.astype(int), nx - 2), np.minimum(gz.astype(int), nz - 2)
        fx, fz = (gx - x0)[None, :, None], (gz - z0)[:, None, None]
        B = B if B.ndim == 3 else B[..., None]
        가 = B[z0][:, x0] * (1 - fx) + B[z0][:, x0 + 1] * fx
        나2 = B[z0 + 1][:, x0] * (1 - fx) + B[z0 + 1][:, x0 + 1] * fx
        return 가 * (1 - fz) + 나2 * fz
    깔 = 부((1.12 - 늘리기(np.minimum(멀, 3))) / .12)
    바 = 늘리기(밑색)
    a = A[..., 3:]
    전 = a + 깔 * (1 - a)
    A = np.concatenate([np.where(전 > 1e-4, (A[..., :3] * a + 바 * 깔 * (1 - a)) / np.maximum(전, 1e-4), 바), 전], -1)
    쓰(im, A)
    # 옛 눈과 입속을 지우고 새 판을 얹는다
    b = bmesh.new()
    b.from_mesh(얼.data)
    이름들 = [m.name for m in 얼.data.materials]
    bmesh.ops.delete(b, geom=[f for f in b.faces if any(k in 이름들[f.material_index] for k in ('EyeWhite', 'Eyeline', 'Eyelash', 'FaceBrow', 'EyeIris', 'EyeHighlight', 'EyeExtra', 'FaceMouth'))], context='FACES')
    번 = next(i for i, n in enumerate(이름들) if 'FaceEyeline' in n)
    uvl = b.loops.layers.uv.active
    점 = {}
    for j in range(nz - 1):
        for i in range(nx - 1):
            if A[j * H // (nz - 1):(j + 1) * H // (nz - 1) + 1, i * W // (nx - 1):(i + 1) * W // (nx - 1) + 1, 3].max() < .01:
                continue
            네 = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            for q in 네:
                if q not in 점:
                    점[q] = b.verts.new((xs[q[1]], y[q], zs[q[0]]))
            f = b.faces.new([점[q] for q in 네])
            f.material_index, f.smooth = 번, True
            for l, q in zip(f.loops, 네):
                l[uvl].uv = (q[1] / (nx - 1), q[0] / (nz - 1))
    b.to_mesh(얼.data)
    b.free()
    m = 얼.data.materials[번]
    m.surface_render_method = 'DITHERED'
    for n in m.node_tree.nodes:
        if n.type == 'TEX_IMAGE':
            n.image = im
        if n.type == 'MIX':
            for k in n.inputs:
                if k.type == 'RGBA' and not k.is_linked:
                    k.default_value = (1, 1, 1, 1)

if 두.get('관자'):                                                        # 눈을 다 그린 뒤에 살과 눈을 함께 누른다. 먼저 누르면 눈 그림이 옆면을 따라 찢어진다
    zs, 누름, 시작 = zip(*sorted((자z(y), v / 배율, (옆x - 512) / 배율) for y, v, 옆x in 두['관자']))
    for o in {o for o in bpy.data.objects if o.type == 'MESH'}:
        몸점 = {i for p in o.data.polygons if 'Body' in 재질(o, p) for i in p.vertices}
        for v in o.data.vertices:
            if v.index not in 몸점:
                x, y, z = v.co
                창 = float(부((y - np.interp(z, zs, 시작)) / .055) * 부((-.02 - y) / .18) * 부((abs(x) - .15) / .12))      # 귀 앞에서 끝난다
                v.co.x -= math.copysign(float(np.interp(z, zs, 누름)) * 창, x)

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=일['나갈'], compress=True)
print('## 정수리', round(max(v.co.z for o in 조각 for v in o.data.vertices), 3))
