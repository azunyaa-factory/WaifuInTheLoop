"""Edits the head, eyes, skin color and ears of the chosen face as the values say. modules/fit_face.py makes the values, and explains how to write them

In: {"base": face blend, "values": {...}, "drawn_face": png or null, "out": blend}
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

job = json.load(open(sys.argv[-1], encoding='utf-8'))
bpy.ops.wm.open_mainfile(filepath=job['base'])
d = job['values']
scale = d['scale']
ease = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
color = lambda t: [int(float(v)) for v in t.split(',')]
to_x, to_z = lambda x: (x - 512) / scale, lambda y: (scale - y) / scale
meshes = [o for o in bpy.data.objects if o.type == 'MESH']
material_name = lambda o, p: o.data.materials[p.material_index].name


def visible_points(o, word, which):
    """Places with that material that are not transparent. (x, z, u, v, opacity)"""
    found = []
    uv = o.data.uv_layers.active.data
    loaded = {}
    s, t = [v.ravel() for v in np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))]
    weights = np.stack([1 - s - t, s, t], 1)[s + t <= 1.001]
    o.data.calc_loop_triangles()
    for tri in o.data.loop_triangles:
        m = o.data.materials[tri.material_index]
        if word not in m.name:
            continue
        if m.name not in loaded:
            im = next(n.image for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
            a = np.empty(len(im.pixels), 'f')
            im.pixels.foreach_get(a)
            loaded[m.name] = a.reshape(im.size[1], im.size[0], 4)
        A = loaded[m.name]
        V = weights @ np.array([o.data.vertices[i].co for i in tri.vertices])
        U = weights @ np.array([uv[i].uv for i in tri.loops])
        if V[:, 0].mean() * which < 0:
            continue
        a = A[np.clip((U[:, 1] * A.shape[0]).astype(int), 0, A.shape[0] - 1), np.clip((U[:, 0] * A.shape[1]).astype(int), 0, A.shape[1] - 1)]
        found.append(np.c_[V[:, 0], V[:, 2], U, a[:, 3]])
    P = np.concatenate(found)
    return P[P[:, 4] > .5]


# head
head = d.get('head', {})
for o in meshes:
    V = np.array([v.co for v in o.data.vertices])
    body = np.ones(len(V), bool)
    for p in o.data.polygons:
        if 'Body' not in material_name(o, p):
            body[list(p.vertices)] = False
    crest = max(v.co.z for q in meshes for v in q.data.vertices) if o is meshes[0] else crest
    z0, width = -.12, .16  # leave everything up to the brows, and shrink or stretch what is above to the height of the crown
    ratio = (head.get('top', crest) - z0) / (crest - z0)
    z = V[:, 2]
    t = z - z0
    curve = np.where(t < 0, 0, np.where(t < width, t * t / (2 * width), t - width / 2))  # start shrinking slowly so that there is no kink
    V[:, 2] = z + curve * (ratio - 1) * (crest - z0) / (crest - z0 - width / 2)
    share = np.interp(z, [-.78, -.60, -.42, -.2], [head.get('jaw', 1), head.get('cheek', 1), head.get('width', 1), head.get('width', 1)])
    V[:, 0] *= np.where(body & (z < -.45), 1, share)
    V[:, 1] *= np.where(body & (z < -.45), 1, 1 + (head.get('front_back', 1) - 1) * ease((z + .5) / .3) * ease((V[:, 1] + .35) / .3))  # only the back of the head, the front of the face stays
    if head.get('jawline') and any('Face_00_SKIN' in m.name for m in o.data.materials):
        skin_faces = [p for p in o.data.polygons if 'Face_00_SKIN' in material_name(o, p)]
        front = V[:, 1] < -.05  # measured without the ears and nape
        rim_edges = np.array(sorted({(min(a, b), max(a, b)) for p in skin_faces for a, b in p.edge_keys if front[a] and front[b]}))
        if head.get('chin'):  # stretch only below the mouth to reach the height of the chin
            chin_z, z1 = V[np.unique(rim_edges)][:, 2].min(), -.62
            V[:, 2] = np.where(body, V[:, 2], z1 + (V[:, 2] - z1) * np.where(V[:, 2] < z1, (to_z(head['chin']) - z1) / (chin_z - z1), 1))
        measured = sorted((to_z(y), w / scale) for y, w in head['jawline'])
        ratios = []
        for z0, w in measured:
            A, B = V[rim_edges[:, 0]], V[rim_edges[:, 1]]
            crossing = (A[:, 2] - z0) * (B[:, 2] - z0) < 0
            f = ((z0 - A[crossing, 2]) / (B[crossing, 2] - A[crossing, 2]))[:, None]
            ratios.append(w / np.abs((A[crossing] + (B[crossing] - A[crossing]) * f)[:, 0]).max())
        print('## jawline multipliers', [round(float(v), 2) for v in ratios])
        z_list = [z for z, _ in measured] + [measured[-1][0] + .12]
        ratio = np.interp(V[:, 2], z_list, ratios + [1])
        V[:, 0] *= np.where(body, 1, 1 + (ratio - 1) * ease((-V[:, 1] + .02) / .14))  # leave everything behind the jaw so that it does not separate from the neck
    for v, p in zip(o.data.vertices, V):
        v.co = p


def half_breadth(point_set, z0):
    """Half width at height z0 of the front of the face (without the ears and back of the head)"""
    m = (np.abs(point_set[:, 2] - z0) < .02) & (point_set[:, 1] < -.05)
    return float(np.abs(point_set[m, 0]).max()) if m.any() else 0.


# above the eyes: the source faces flare out above the temples because hair was meant to hide that part. Left alone, it pushes the hair outward too
if head.get('upper_width', 1.04):
    all_points = np.vstack([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in meshes])
    skin_sets = [np.array([o.matrix_world @ o.data.vertices[i].co for p in o.data.polygons if 'Face_00_SKIN' in material_name(o, p) for i in p.vertices]) for o in meshes]
    face_skin = np.vstack([V for V in skin_sets if len(V)])  # some lash lines reach beyond the face, so measure only the skin
    eye_width = max(half_breadth(face_skin, z) for z in (-.32, -.30, -.28))
    upper_width = float(np.abs(all_points[all_points[:, 2] > -.12][:, 0]).max())
    row = min(1., eye_width * head.get('upper_width', 1.04) / upper_width)
    for o in meshes:
        for v in o.data.vertices:
            x, _, z = v.co
            w = ease((z + .34) / .26) * ease((abs(x) - .20) / .18)  # eye level and the middle of the face (eyes, brows) stay the same
            v.co.x = x * (1 - (1 - row) * w)
    print('## half width above the eyes', round(upper_width * scale, 1), '->', round(upper_width * row * scale, 1), 'eye level', round(eye_width * scale, 1))


def fit_eyes(o, eye, brow):
    V = np.array([v.co for v in o.data.vertices])
    slots = [set() for _ in V]
    for p in o.data.polygons:
        for i in p.vertices:
            slots[i].add(material_name(o, p))
    has = lambda *k: np.array([any(q in n for n in s for q in k) for s in slots])
    skin, frame, inner, brow_mask = has('Face_00_SKIN'), has('EyeWhite', 'FaceEyeline', 'FaceEyelash'), has('EyeIris', 'EyeHighlight', 'EyeExtra'), has('FaceBrow')
    q = lambda x, z: np.c_[np.ones_like(x), x, z, x * x, z * z, x * z]
    W = V.copy()
    for s in (1, -1):
        which = V[:, 0] * s > 0
        white = V[has('EyeWhite') & which]
        mid = (white.max(0) + white.min(0)) / 2
        by_name = skin & which & (np.hypot((V[:, 0] - mid[0]) / .3, (V[:, 2] - mid[2]) / .25) < 1)
        coef = np.linalg.lstsq(q(V[by_name, 0], V[by_name, 2]), V[by_name, 1], rcond=None)[0]
        x, z = V[:, 0] * s, V[:, 2]
        nx, nz = x.copy(), z.copy()
        if eye:
            L = visible_points(o, 'FaceEyeline', s)
            L[:, 0] *= s
            old_inner, old_outer = L[L[:, 0].argmin(), :2], L[L[:, 0].argmax(), :2]
            front, outer_end = [np.array([to_x(p[0]), to_z(p[1])]) for p in (eye['inner_end'], eye['outer_end'])]
            old_high, old_low = L[:, 1].max(), white[:, 2].min()
            old_line = lambda x: old_inner[1] + (old_outer[1] - old_inner[1]) * (x - old_inner[0]) / (old_outer[0] - old_inner[0])
            new_x = front[0] + (x - old_inner[0]) * (outer_end[0] - front[0]) / (old_outer[0] - old_inner[0])
            new_line = lambda x: front[1] + (outer_end[1] - front[1]) * (x - front[0]) / (outer_end[0] - front[0])
            old_high_x, old_low_x = L[L[:, 1].argmax(), 0], white[white[:, 2].argmin(), 0] * s
            shift_x = lambda x: front[0] + (x - old_inner[0]) * (outer_end[0] - front[0]) / (old_outer[0] - old_inner[0])
            upper_k = (to_z(eye['top']) - new_line(shift_x(old_high_x))) / (old_high - old_line(old_high_x))
            lower_k = (to_z(eye['bottom']) - new_line(shift_x(old_low_x))) / (old_low - old_line(old_low_x))
            height = z - old_line(x)
            new_z = new_line(new_x) + height * np.where(height > 0, upper_k, lower_k)
            away = np.hypot((x - mid[0] * s) / .19, (z - mid[2]) / .15)
            w = np.where(skin, (1 - ease((away - 1) / .7)) * ease((x - .015) / .06) * ease((-V[:, 1] - .2) / .14), 1.) * (skin | frame)
            nx, nz = x + (new_x - x) * w, z + (new_z - z) * w
            print('## eye height', round(upper_k, 2), round(lower_k, 2), 'width', round((outer_end[0] - front[0]) / (old_outer[0] - old_inner[0]), 2))
            I = visible_points(o, 'EyeIris', s)
            x0, z1, x1, z0 = [f(v) for f, v in zip((to_x, to_z, to_x, to_z), eye['iris'])]
            a0, a1, b0, b1 = I[:, 0].min(), I[:, 0].max(), I[:, 1].min(), I[:, 1].max()
            if s < 0:
                a0, a1 = -a1, -a0
            nx = np.where(inner, x0 + (x - a0) * (x1 - x0) / (a1 - a0), nx)
            nz = np.where(inner, z0 + (z - b0) * (z1 - z0) / (b1 - b0), nz)
        if brow:
            B = visible_points(o, 'FaceBrow', s)
            B[:, 0] *= s
            inside, brow_out = B[B[:, 0].argmin(), :2], B[B[:, 0].argmax(), :2]
            new_in, new_out = [np.array([to_x(p[0]), to_z(p[1])]) for p in (brow['inner'], brow['outer'])]
            u, u2 = brow_out - inside, new_out - new_in
            r = np.c_[x, z] - inside
            along, offset = r @ u / (u @ u), (r @ np.array([-u[1], u[0]])) / np.linalg.norm(u)
            new = new_in + along[:, None] * u2 + offset[:, None] * brow.get('thickness', 1) * np.array([-u2[1], u2[0]]) / np.linalg.norm(u2)
            nx, nz = np.where(brow_mask, new[:, 0], nx), np.where(brow_mask, new[:, 1], nz)
        nx = nx * s
        y = V[:, 1] + (q(nx, nz) - q(V[:, 0], V[:, 2])) @ coef
        if eye:
            m = lambda v: v[inner & which].mean(0)
            shift = ((q(m(nx)[None], m(nz)[None]) - q(m(V[:, 0])[None], m(V[:, 2])[None])) @ coef)[0]
            grow_k = min(1.1, (x1 - x0) / (a1 - a0))
            y = np.where(inner, m(V[:, 1]) + (V[:, 1] - m(V[:, 1])) * grow_k + shift, y)  # the iris moves as a whole
        W[which] = np.c_[nx, y, nz][which]
    for v, p in zip(o.data.vertices, W):
        v.co = p


face_obj = next(o for o in meshes if any('EyeIris' in m.name for m in o.data.materials))
drawn = d.get('drawn_face')
if drawn:
    for k in ('eye', 'brow', 'iris_color', 'lash', 'mouth'):
        d.pop(k, None)
if d.get('eye') or d.get('brow'):
    fit_eyes(face_obj, d.get('eye'), d.get('brow') if d.get('brow', {}).get('inner') else None)

linear = lambda c: ((c / 255 + .055) / 1.055) ** 2.4
for word, values in (('FaceBrow', d.get('brow', {}).get('color')), ('FaceEyeline', d.get('lash', {}).get('color')), ('FaceEyelash', d.get('lash', {}).get('color'))):
    for m in face_obj.data.materials if values else ():
        if word in m.name:  # keep the light and dark of the picture and change only the color
            im = next(n.image for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
            A = np.array(im.pixels[:], 'f').reshape(-1, 4)
            bright = A[:, :3].mean(1, keepdims=True)
            usable = A[:, 3] > .5
            bright = .75 + .5 * (bright - bright[usable].mean())
            A[:, :3] = np.clip(bright / .75 * np.array(color(values)) / 255, 0, 1)
            im.pixels.foreach_set(A.ravel())
            im.update()
            im.pack()
            for n in m.node_tree.nodes:  # multiplied colors become white
                if n.type == 'MIX':
                    for k in n.inputs:
                        if k.type == 'RGBA' and not k.is_linked:
                            k.default_value = (1, 1, 1, 1)

for m in {m for o in meshes for m in o.data.materials if m and 'Body' in m.name}:  # fill the shoulders with skin color where the sample made them transparent under its clothes
    im = next((n.image for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image), None)
    A = np.array(im.pixels[:], 'f').reshape(-1, 4) if im else np.ones((1, 4))
    holes = A[:, 3] < .5
    if holes.any() and not holes.all():
        canvas = holes.reshape(im.size[1], im.size[0])
        for k in (4, 2, 1):  # fill the dark rim around the holes too
            canvas = canvas | np.roll(canvas, k, 0) | np.roll(canvas, -k, 0) | np.roll(canvas, k, 1) | np.roll(canvas, -k, 1)
        holes = canvas.ravel()
        A[holes, :3], A[holes, 3] = np.median(A[~holes, :3], 0), 1
        im.pixels.foreach_set(A.ravel())
        im.update()
        im.pack()

lash_scale = d.get('lash', {}).get('thickness', 1)
if lash_scale != 1:  # keep the lower edge of the upper line and press it thinner from above
    im = next(n.image for m in face_obj.data.materials if 'FaceEyeline' in m.name for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
    A = np.array(im.pixels[:], 'f').reshape(im.size[1], im.size[0], 4)
    row = (A[..., 3] > .5).sum(1).astype(float)
    n = int(np.diff(np.convolve(row, np.ones(5) / 5, 'same')).argmax())  # going up from below, the place where the rows suddenly get long
    row_idx = np.arange(len(A), dtype=float)
    source = np.where(row_idx > n, n + (row_idx - n) / lash_scale, row_idx)
    B = np.zeros_like(A)
    keep = source < len(A) - 1
    i, f = source[keep].astype(int), (source[keep] % 1)[:, None, None]
    B[keep] = A[i] * (1 - f) + A[i + 1] * f
    im.pixels.foreach_set(B.ravel())
    im.update()
    im.pack()

mouth = d.get('mouth')
if mouth:
    V = np.array([v.co for v in face_obj.data.vertices])
    inner, skin = [np.zeros(len(V), bool) for _ in range(2)]
    for p in face_obj.data.polygons:
        n = material_name(face_obj, p)
        (inner if 'FaceMouth' in n else skin if 'Face_00_SKIN' in n else np.zeros(len(V), bool))[list(p.vertices)] = True
    front = skin & (V[:, 1] < -.35)
    clearance = V[inner & (V[:, 1] < V[inner][:, 1].min() + .03)]
    zc, w0 = clearance[:, 2].mean(), max(.05, np.abs(clearance[:, 0]).max())
    w = np.where(inner, 1., (1 - ease((np.hypot(V[:, 0] / (w0 * 1.6), (V[:, 2] - zc) / .085) - .55) / .9)) * front)
    nx = V[:, 0] * (1 + (mouth.get('width', 1) - 1) * w)
    nz = V[:, 2] + mouth.get('smile', 0) / scale * w * (np.minimum(np.abs(V[:, 0]) / w0, 1.2) ** 2 - .25)
    q = lambda x, z: np.c_[np.ones_like(x), x * x, z, z * z]
    coef = np.linalg.lstsq(q(V[front & (w > .05), 0], V[front & (w > .05), 2]), V[front & (w > .05), 1], rcond=None)[0]
    V = np.c_[nx, V[:, 1] + (q(nx, nz) - q(V[:, 0], V[:, 2])) @ coef * w, nz]
    for v, p in zip(face_obj.data.vertices, V):
        v.co = p
    print('## mouth height', round((1 - zc) * scale), 'half width', round(w0 * scale, 1))

iris = d.get('iris_color')
if iris:
    iris_images = {k: next(n.image for m in face_obj.data.materials if k in m.name for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image) for k in ('EyeIris', 'EyeHighlight')}
    painted = {k: np.zeros((im.size[1], im.size[0], 4), 'f') for k, im in iris_images.items()}
    for s in (1, -1):
        I = visible_points(face_obj, 'EyeIris', s)
        A = np.c_[I[:, :2], np.ones(len(I))]
        coef = np.linalg.lstsq(np.c_[I[:, 2:4], np.ones(len(I))], I[:, :2], rcond=None)[0]  # place in the picture → place on the face
        x0, x1, z0, z1 = I[:, 0].min(), I[:, 0].max(), I[:, 1].min(), I[:, 1].max()
        for k, a in painted.items():
            h, w = a.shape[:2]
            u, v = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)
            G = np.stack([u, v, np.ones_like(u)], -1) @ coef
            half = (u > .5) == (I[:, 2].mean() > .5)
            px = (x1 - x0) / 2
            to_rim = lambda cx, cz, rx, rz: (1 - np.hypot((G[..., 0] - cx) / rx, (G[..., 1] - cz) / rz)) * min(rx, rz) / px  # distance left to the rim (iris radius = 1)
            soft_edge = lambda t, b=.03: ease(t / b + .5)
            cx, cz, rx, rz = (x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2
            if k == 'EyeIris':
                grain = np.array([color(c) for c in iris['gradient']]) / 255.
                height = np.clip((z1 - G[..., 1]) / (z1 - z0) + .06 * (1 - ((G[..., 0] - cx) / rx) ** 2) - .04, 0, 1)
                C = np.stack([np.interp(height, np.linspace(0, 1, len(grain)), grain[:, c]) for c in range(3)], -1)
                contour = to_rim(cx, cz, rx, rz)
                mix = lambda C, new, t: C + (np.array(color(new)) / 255 - C) * t[..., None]
                C = mix(C, iris['rim'], 1 - soft_edge(contour - .13, .07))
                if 'pupil_place' in iris:
                    X, Y, a1, b1 = iris['pupil_place']
                    C = mix(C, iris['pupil'], soft_edge(to_rim(to_x(X) * s, to_z(Y), a1 / scale, b1 / scale), .05))
                a[half] = np.concatenate([C, soft_edge(contour)[..., None]], -1)[half]
            else:
                alpha = np.zeros((h, w))
                source = (to_x(eye['iris'][0]) + to_x(eye['iris'][2])) / 2 if (eye := d.get('eye')) else abs(cx)
                for X, Y, a1, b1 in iris.get('highlights', ()):
                    alpha = np.maximum(alpha, soft_edge(to_rim(cx + to_x(X) - source, to_z(Y), a1 / scale, b1 / scale), .04))
                a[half] = np.stack([alpha * 0 + 1] * 3 + [alpha], -1)[half]
    for k, im in iris_images.items():
        im.pixels.foreach_set(painted[k].ravel())
        im.update()
        im.pack()


profile = head.get('profile')
if profile:  # moves only the middle, front to back. In the side picture x = 512 + front-back place * scale
    face_polys = [list(p.vertices) for p in face_obj.data.polygons if 'Face_00_SKIN' in material_name(face_obj, p)]
    for _ in range(2):
        face_tree = BVHTree.FromPolygons([v.co.copy() for v in face_obj.data.vertices], face_polys)
        z_list, diff = [], []
        for y, x in profile[::-1]:
            hit = [face_tree.ray_cast(Vector((k, -3, to_z(y))), Vector((0, 1, 0)))[0] for k in (.001, .006)]
            hit = [m.y for m in hit if m is not None and m.y < -.2]
            if hit:
                z_list.append(to_z(y))
                diff.append(to_x(x) - min(hit))
        diff = np.convolve(np.pad(diff, 2, mode='edge'), np.ones(5) / 5, 'valid')
        for v in {face_obj.data.vertices[i] for f in face_polys for i in f}:
            if v.co.y < -.2 and z_list[0] - .03 < v.co.z:
                v.co.y += float(np.interp(v.co.z, z_list + [z_list[-1] + .08], [*diff, 0])) * float(ease((.19 - abs(v.co.x)) / .15))
    print('## profile', round(float(np.abs(diff).mean() * scale), 1), 'px left to move')

for m in {m for o in meshes for m in o.data.materials if m and any(k in m.name for k in ('SKIN', 'HairBack'))}:
    m.use_backface_culling = False  # draw the inner faces too, so that no background shows through the thin gap between jaw and neck

# skin color, ears, drawn face
def find_image(word):
    return next((n.image for o in meshes for m in o.data.materials if m and word in m.name for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image), None)


def read_pixels(im):
    return np.array(im.pixels[:], 'f').reshape(im.size[1], im.size[0], 4)


def store(im, A):
    im.pixels.foreach_set(A.astype('f').ravel())
    im.update()
    im.pack()


def sample(A, u, v):
    """Color of the picture at (u, v)"""
    h, w = A.shape[:2]
    return A[np.clip((np.asarray(v) * h).astype(int), 0, h - 1), np.clip((np.asarray(u) * w).astype(int), 0, w - 1)]


def blur(A, r):
    """Blurs by r cells in both directions"""
    k = np.exp(-.5 * (np.arange(-int(2.5 * r), int(2.5 * r) + 1) / r) ** 2)
    k /= k.sum()
    for axis in (0, 1):  # extend the edge so that values from the opposite side do not come in
        r2, n = len(k) // 2, A.shape[axis]
        P = np.pad(A, [(r2, r2) if j == axis else (0, 0) for j in range(A.ndim)], mode='edge')
        A = sum(w * np.take(P, range(i, i + n), axis) for i, w in enumerate(k))
    return A


def fill(C, present):
    """Fills empty places smoothly with the colors around them, nearest first"""
    out, done = C.copy(), present.astype(float)
    for r in (2, 5, 12, 30):
        density = blur(present.astype(float)[..., None], r)
        new = blur(C * present[..., None], r) / np.maximum(density, 1e-6)
        w = np.clip(density * 4, 0, 1) * (1 - done[..., None])
        out = out * (1 - w) + new * w if r == 2 else np.where((done[..., None] < 1), out * done[..., None] + new * (1 - done[..., None]) * (w > 0) + out * (1 - done[..., None]) * (w <= 0), out)
        done = np.maximum(done, (density[..., 0] > .02).astype(float))
    return out


skin_image, body_image = find_image('Face_00_SKIN'), find_image('Body')
skin_slot = next(i for i, m in enumerate(face_obj.data.materials) if 'Face_00_SKIN' in m.name)
if d.get('skin'):
    A, uv, cheek_colors = read_pixels(skin_image), face_obj.data.uv_layers.active.data, []
    for p in face_obj.data.polygons:
        c = p.center
        if p.material_index == skin_slot and abs(abs(c[0]) - .22) < .08 and -.56 < c[2] < -.44 and c[1] < -.2:
            cheek_colors += [sample(A, *uv[i].uv)[:3] for i in p.loop_indices]
    old_tone, new_cheek = np.median(cheek_colors, 0), np.array(color(d['skin'])) / 255
    for im in (skin_image, body_image):  # places darker than the cheeks get only half as dark. The red shade on the neck becomes lighter
        A = read_pixels(im)
        A[..., :3] = np.clip(new_cheek * (A[..., :3] / old_tone) ** .55, 0, 1)
        store(im, A)

if d.get('ears'):
    import bmesh
    b = bmesh.new()
    b.from_mesh(face_obj.data)
    b.verts.ensure_lookup_table()
    skin_faces = [f for f in b.faces if f.material_index == skin_slot]
    bmesh.ops.remove_doubles(b, verts=list({v for f in skin_faces for v in f.verts}), dist=1e-5)
    uvl = b.loops.layers.uv.active
    ear_faces = [f for f in b.faces if f.material_index == skin_slot and min(l[uvl].uv.y for l in f.loops) > .84 and min(abs(l[uvl].uv.x - .5) for l in f.loops) > .26
          or f.material_index == skin_slot and max(l[uvl].uv.y for l in f.loops) < .125 and min(abs(l[uvl].uv.x - .5) for l in f.loops) > .28]
    ear_faces = [f for f in ear_faces if abs(f.calc_center_median().x) > .4]
    print('## ear faces', len(ear_faces))
    new = bpy.data.meshes.new('ears')
    ear_mesh = b.copy()
    slot = {f.index for f in ear_faces}
    ear_mesh.faces.ensure_lookup_table()
    bmesh.ops.delete(ear_mesh, geom=[f for f in ear_mesh.faces if f.index not in slot], context='FACES')
    bmesh.ops.delete(b, geom=ear_faces, context='FACES')
    crease = ear_mesh.edges.layers.float.get('crease_edge') or ear_mesh.edges.layers.float.new('crease_edge')
    for e in ear_mesh.edges:
        e[crease] = 1. if e.is_boundary else 0.
    vert_crease = ear_mesh.verts.layers.float.get('crease_vert') or ear_mesh.verts.layers.float.new('crease_vert')
    for v in ear_mesh.verts:  # places that touch the head do not move
        v[vert_crease] = 1. if v.is_boundary else 0.
    ear_mesh.to_mesh(new)
    b.to_mesh(face_obj.data)
    for m in face_obj.data.materials:
        new.materials.append(m)
    ears = bpy.data.objects.new('ears', new)
    bpy.context.scene.collection.objects.link(ears)
    s = ears.modifiers.new('round', 'SUBSURF')
    s.levels = s.render_levels = 2
    rounded = bpy.data.meshes.new_from_object(ears.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ears)
    rounded.uv_layers[0].name = face_obj.data.uv_layers.active.name  # the names must match, or the picture coordinates are lost when joining
    b = bmesh.new()
    b.from_mesh(face_obj.data)
    b.from_mesh(rounded)
    b.to_mesh(face_obj.data)
    b.free()
    ear_mesh.free()
    A = read_pixels(skin_image)  # keep only the light and dark of the purple and yellow blotches inside the ears, in skin color
    h, w = A.shape[:2]
    bright = A[..., :3] @ [.3, .59, .11]
    tone = new_cheek if d.get('skin') else np.array([.97, .87, .8])
    v, u = np.mgrid[0:h, 0:w] / h
    for patch in ((v > .84) & (np.abs(u - .5) > .255), (v < .125) & (np.abs(u - .5) > .28)):
        L = blur(bright[..., None], 3)[..., 0]
        t = np.clip((L / (tone @ [.3, .59, .11]) - .72) / .28, 0, 1)[..., None]
        new_colors = tone * (np.array([.85, .61, .49]) * (1 - t) + t)
        A[patch, :3] = new_colors[patch]
    store(skin_image, A)


def make_tree(o, picks):
    F = [(p.index, list(p.vertices)) for p in o.data.polygons if picks(material_name(o, p))]
    return BVHTree.FromPolygons([v.co.copy() for v in o.data.vertices], [f for _, f in F]), [i for i, _ in F]


# repaint the scalp that reaches down to the nape so that it blends with the skin around it
scalp_image = find_image('HairBack')
if scalp_image:
    torso = next(o for o in meshes if any('HairBack' in m.name for m in o.data.materials))
    skin_px, body_px = read_pixels(skin_image), read_pixels(body_image)
    near_points, near_colors = [], []
    for o, word, A in ((face_obj, 'Face_00_SKIN', skin_px), (torso, 'Body', body_px)):
        uv = o.data.uv_layers.active.data
        for p in o.data.polygons:
            if word in material_name(o, p) and (word == 'Body' and p.center[2] < -.4 or word != 'Body' and abs(p.center[0]) < .47):
                uv_mid = np.mean([uv[i].uv for i in p.loop_indices], 0)
                if word != 'Body' and abs(uv_mid[0] - .5) > .255 and not .125 < uv_mid[1] < .84:  # leave out the ears because their shade is dark
                    continue
                for i in p.loop_indices:  # sample a little inside, so as not to touch the edge of the picture
                    near_points.append(o.data.vertices[o.data.loops[i].vertex_index].co[:])
                    near_colors.append(sample(A, *(np.array(uv[i].uv) * .85 + uv_mid * .15))[:3])
    near_points, near_colors = np.array(near_points), np.array(near_colors)
    scalp_faces = [p for p in torso.data.polygons if 'HairBack' in material_name(torso, p)]
    points = {i: torso.data.vertices[i].co for p in scalp_faces for i in p.vertices}
    point_colors = {}
    for i, c in points.items():
        r = np.linalg.norm(near_points - np.array(c), axis=1)
        w = 1 / (r + .015) ** 4
        point_colors[i] = (near_colors * w[:, None]).sum(0) / w.sum()
    patch = 512
    canvas, filled = np.zeros((patch, patch, 4)), np.zeros((patch, patch), bool)
    uv = torso.data.uv_layers.active.data
    for p in scalp_faces:
        L = list(p.loop_indices)
        for k in range(1, len(L) - 1):
            tri3 = [L[0], L[k], L[k + 1]]
            U = np.array([uv[i].uv for i in tri3]) * patch
            C = np.array([point_colors[torso.data.loops[i].vertex_index] for i in tri3])
            x0, y0 = np.clip(np.floor(U.min(0)).astype(int) - 2, 0, patch - 1)
            x1, y1 = np.clip(np.ceil(U.max(0)).astype(int) + 2, 1, patch)
            X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
            M = np.c_[U, np.ones(3)]
            if abs(np.linalg.det(M)) < 1e-9:
                continue
            B = np.stack([X, Y, np.ones_like(X)], -1) @ np.linalg.inv(M)
            inside = B.min(-1) > -.15
            covered = inside & (~filled[y0:y1, x0:x1] | (B.min(-1) >= 0))
            canvas[y0:y1, x0:x1][covered] = np.concatenate([np.clip(B, 0, 1) @ C, np.ones((*B.shape[:2], 1))], -1)[covered]
            filled[y0:y1, x0:x1] |= inside
    canvas[~filled] = [*np.mean(list(point_colors.values()), 0), 1]
    new = bpy.data.images.new('scalp', patch, patch, alpha=True)
    store(new, canvas)
    for m in torso.data.materials:
        if 'HairBack' in m.name:
            for n in m.node_tree.nodes:
                if n.type == 'TEX_IMAGE':
                    n.image = new
                if n.type == 'MIX':
                    for k in n.inputs:
                        if k.type == 'RGBA' and not k.is_linked:
                            k.default_value = (1, 1, 1, 1)

if drawn:
    import bmesh
    contour = drawn['iris']['contour']
    ex, ez = to_x(contour[0]), to_z(contour[1])
    mouth_points = np.array([p for v in drawn['lines'] for p in v['points'] if p[1] > contour[1] + .24 * scale] or [[512, 450, 0]], float)
    mz, mw = to_z(mouth_points[:, 1].mean()), np.abs(to_x(mouth_points[:, 0])).max()
    if drawn.get('mouth_depth'):
        x_list, items = zip(*[(to_x(x), v / scale) for x, v in drawn['mouth_depth']])
        for v, p in {(i, face_obj.data.vertices[i]) for f in face_obj.data.polygons if f.material_index == skin_slot for i in f.vertices}:
            if p.co.y < -.15:
                p.co.y += float(np.interp(abs(p.co.x), x_list, items)) * float(ease((.12 - abs(p.co.z - mz)) / .09))
    half_width, upper_z, lower_z = .42, -.04, -.76  # the same values as in modules/draw_face.py
    art = bpy.data.images.load(job['drawn_face'])
    A = read_pixels(art)
    im = bpy.data.images.new('drawn_face', *art.size, alpha=True)  # a loaded picture keeps this computer's path, so copy it into a new one
    bpy.data.images.remove(art)
    H, W = A.shape[:2]
    nx, nz = 211, 181
    skin_tree, face_ids = make_tree(face_obj, lambda n: 'Face_00_SKIN' in n)
    skin = read_pixels(skin_image)
    xs, zs = np.linspace(-half_width, half_width, nx), np.linspace(lower_z, upper_z, nz)
    depth_grid, skin_grid = np.full((nz, nx), np.nan), np.zeros((nz, nx, 3))
    uv = face_obj.data.uv_layers.active.data
    from mathutils.geometry import barycentric_transform
    for j, z in enumerate(zs):
        for i, x in enumerate(xs):
            q, n, k, _ = skin_tree.ray_cast(Vector((x, -3, z)), Vector((0, 1, 0)))
            if q is None or q.y > -.1 or n.y > -.05 and abs(n.y) < .05:
                continue
            p = face_obj.data.polygons[face_ids[k]]
            L = list(p.loop_indices)[:3]
            w = barycentric_transform(q, *[face_obj.data.vertices[face_obj.data.loops[l].vertex_index].co for l in L], *[uv[l].uv.to_3d() for l in L])
            depth_grid[j, i], skin_grid[j, i] = q.y, sample(skin, w.x, w.y)[:3]
    X, Z = np.meshgrid(xs, zs)
    ellipse = lambda x, z, a, b: np.hypot((np.abs(X) - x) / a, (Z - z) / b)
    nose = np.array([v.co for v in face_obj.data.vertices])
    nose = nose[(np.abs(nose[:, 0]) < .03) & (nose[:, 2] < -.36) & (nose[:, 2] > -.52)]
    nz0 = nose[nose[:, 1].argmin()][2]
    away = np.minimum.reduce([ellipse(ex + .01, ez + .015, .175, .15), ellipse(0, mz, mw + .06, .055), ellipse(0, nz0, .03, .05)])  # where to repaint. 1 is the edge
    present = np.isfinite(depth_grid)
    # outer surface: fill the eye sockets and the gap of the mouth with the round surface around them, and lift it slightly
    trusted = present & (ellipse(ex, ez, .15, .115) > 1)
    y = np.where(trusted, depth_grid, 0.)
    y = fill(y[..., None], trusted)[..., 0]
    for _ in range(600):  # smooth the filled places
        averaged = (np.roll(y, 1, 0) + np.roll(y, -1, 0) + np.roll(y, 1, 1) + np.roll(y, -1, 1)) / 4
        y = np.where(trusted, y, averaged)
    outer = np.where(present, depth_grid, 9)
    narrowed = np.minimum.reduce([np.roll(outer, (a, c), (0, 1)) for a in (-1, 0, 1) for c in (-1, 0, 1)])  # so that angular parts such as the lips do not poke through the sheet
    y = np.minimum(y, np.where(ellipse(0, mz, mw + .08, .07) < 1, narrowed, outer))
    w = ease((1.15 - ellipse(0, mz, mw + .06, .055)) / .3)  # round off angular lips
    y = y * (1 - w) + blur(y[..., None], 1.6)[..., 0] * w
    if drawn.get('depth'):  # push the eyes back, so that they look set in from the side
        x_list, items = zip(*[(to_x(x), v / scale) for x, v in drawn['depth']])
        push = lambda x, z: np.interp(np.abs(x), x_list, items) * ease((.105 - np.abs(z - ez + .01)) / .06)
        y = y + push(X, Z)
    y = blur(y[..., None], .8)[..., 0]
    y -= .0015 + .0035 * np.maximum(ease((np.abs(X) - .03) / .05), ease((1.1 - away) / .3))  # lift it slightly. Its edge in the middle stays attached, so that no step shows in the profile
    for i in {i for f in face_obj.data.polygons if f.material_index == skin_slot for i in f.vertices}:  # move back the lips and eye sockets that the sheet covers
        p = face_obj.data.vertices[i]
        if drawn.get('depth') and p.co.y < -.1:  # push the skin underneath too, or the outer corners of the eyes sink into it
            p.co.y += float(push(p.co.x, p.co.z))
        if p.co.y < -.15:
            p.co.y += .025 * float(ease((1 - np.hypot(p.co.x / (mw + .06), (p.co.z - mz) / .055)) / .35))
            p.co.y += .06 * float(ease((1 - np.hypot((abs(p.co.x) - ex - .01) / .175, (p.co.z - ez - .015) / .15)) / .4))
    base_color = fill(skin_grid, present & (away > 1))
    # lay skin color under the picture to hide the old eyes, the nose line and the mouth
    gx, gz = (np.arange(W) + .5) / W * (nx - 1), (np.arange(H) + .5) / H * (nz - 1)
    def upscale(B):
        x0, z0 = np.minimum(gx.astype(int), nx - 2), np.minimum(gz.astype(int), nz - 2)
        fx, fz = (gx - x0)[None, :, None], (gz - z0)[:, None, None]
        B = B if B.ndim == 3 else B[..., None]
        mid = B[z0][:, x0] * (1 - fx) + B[z0][:, x0 + 1] * fx
        upper = B[z0 + 1][:, x0] * (1 - fx) + B[z0 + 1][:, x0 + 1] * fx
        return mid * (1 - fz) + upper * fz
    cover = ease((1.12 - upscale(np.minimum(away, 3))) / .12)
    tone = upscale(base_color)
    a = A[..., 3:]
    alpha = a + cover * (1 - a)
    A = np.concatenate([np.where(alpha > 1e-4, (A[..., :3] * a + tone * cover * (1 - a)) / np.maximum(alpha, 1e-4), tone), alpha], -1)
    store(im, A)
    # remove the old eyes and the inside of the mouth, and put the new sheet on
    b = bmesh.new()
    b.from_mesh(face_obj.data)
    names = [m.name for m in face_obj.data.materials]
    bmesh.ops.delete(b, geom=[f for f in b.faces if any(k in names[f.material_index] for k in ('EyeWhite', 'Eyeline', 'Eyelash', 'FaceBrow', 'EyeIris', 'EyeHighlight', 'EyeExtra', 'FaceMouth'))], context='FACES')
    slot = next(i for i, n in enumerate(names) if 'FaceEyeline' in n)
    uvl = b.loops.layers.uv.active
    points = {}
    for j in range(nz - 1):
        for i in range(nx - 1):
            if A[j * H // (nz - 1):(j + 1) * H // (nz - 1) + 1, i * W // (nx - 1):(i + 1) * W // (nx - 1) + 1, 3].max() < .01:
                continue
            quad = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            for q in quad:
                if q not in points:
                    points[q] = b.verts.new((xs[q[1]], y[q], zs[q[0]]))
            f = b.faces.new([points[q] for q in quad])
            f.material_index, f.smooth = slot, True
            for l, q in zip(f.loops, quad):
                l[uvl].uv = (q[1] / (nx - 1), q[0] / (nz - 1))
    b.to_mesh(face_obj.data)
    b.free()
    m = face_obj.data.materials[slot]
    m.surface_render_method = 'DITHERED'
    for n in m.node_tree.nodes:
        if n.type == 'TEX_IMAGE':
            n.image = im
        if n.type == 'MIX':
            for k in n.inputs:
                if k.type == 'RGBA' and not k.is_linked:
                    k.default_value = (1, 1, 1, 1)

if head.get('temples'):  # press skin and eyes together after the eyes are drawn. If pressed first, the eye picture tears along the side of the face
    zs, press_in, starts = zip(*sorted((to_z(y), v / scale, (side_x - 512) / scale) for y, v, side_x in head['temples']))
    for o in {o for o in bpy.data.objects if o.type == 'MESH'}:
        body_ids = {i for p in o.data.polygons if 'Body' in material_name(o, p) for i in p.vertices}
        for v in o.data.vertices:
            if v.index not in body_ids:
                x, y, z = v.co
                window = float(ease((y - np.interp(z, zs, starts)) / .055) * ease((-.02 - y) / .18) * ease((abs(x) - .15) / .12))  # ends in front of the ear
                v.co.x -= math.copysign(float(np.interp(z, zs, press_in)) * window, x)

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=job['out'], compress=True)
print('## crown', round(max(v.co.z for o in meshes for v in o.data.vertices), 3))
