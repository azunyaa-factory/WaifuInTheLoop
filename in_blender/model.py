"""Puts surfaces.npz on the bald head, adds cel materials and lines, saves .blend and .glb, and renders it from several directions

In: {"bald": blend, "surfaces": npz or null, "color": [r, g, b], "tie_color": [r, g, b], "scale": px, "blend": path or null, "glb": path or null, "pictures": {view name: [angle, path to png]}}
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector

job = json.load(open(sys.argv[-1], encoding='utf-8'))
bpy.ops.wm.open_mainfile(filepath=job['bald'])
scene = bpy.context.scene
for o in list(scene.objects):
    if o.name.startswith(('hair', 'line-')) or o.type in ('LIGHT', 'CAMERA'):
        bpy.data.objects.remove(o)
linear = lambda c: tuple(((v / 255 + .055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92 for v in c)
dim = lambda c, k: tuple(min(v * k, 1) for v in c)


def cel(name, color, shade, glow=None):
    """Two steps, light and shade, with a pale band of light near the top. The back side has the same color"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    out, diffuse, to_rgb, ramp, emission = (N.new(t) for t in ('ShaderNodeOutputMaterial', 'ShaderNodeBsdfDiffuse', 'ShaderNodeShaderToRGB', 'ShaderNodeValToRGB', 'ShaderNodeEmission'))
    diffuse.inputs[0].default_value = (1, 1, 1, 1)
    e = ramp.color_ramp.elements
    ramp.color_ramp.interpolation = 'LINEAR'
    e[0].position, e[0].color = .10, (*shade, 1)
    e[1].position, e[1].color = .16, (*color, 1)
    if glow:
        a, b = e.new(.62), e.new(.70)
        a.color, b.color = (*color, 1), (*glow, 1)
    L.new(diffuse.outputs[0], to_rgb.inputs[0])
    L.new(to_rgb.outputs[0], ramp.inputs[0])
    L.new(ramp.outputs[0], emission.inputs[0])
    L.new(emission.outputs[0], out.inputs[0])
    m.diffuse_color = (*color, 1)
    return m


def flat_material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    out, emission = N.new('ShaderNodeOutputMaterial'), N.new('ShaderNodeEmission')
    emission.inputs[0].default_value = (*color, 1)
    L.new(emission.outputs[0], out.inputs[0])
    m.diffuse_color = (*color, 1)
    return m


def add_object(name, points, faces, material):
    d = bpy.data.meshes.new(name)
    d.from_pydata(points, [], faces)
    d.materials.append(material)
    d.polygons.foreach_set('use_smooth', [True] * len(d.polygons))
    d.update()
    o = bpy.data.objects.new(name, d)
    scene.collection.objects.link(o)
    return o


def tube(P, radii, angle=5):
    """A thin tube along a row of points, with a radius for each point"""
    P = np.asarray(P, float)
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    a = np.cross(d, [0, 0, 1.])
    a = np.where(np.linalg.norm(a, axis=1, keepdims=True) > .1, a, np.cross(d, [0, 1., 0]))
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
    b = np.cross(d, a)
    t = np.arange(angle) * 2 * np.pi / angle
    V = P[:, None] + (a[:, None] * np.cos(t)[None, :, None] + b[:, None] * np.sin(t)[None, :, None]) * np.asarray(radii)[:, None, None]
    n = len(P)
    F = [(i * angle + j, i * angle + (j + 1) % angle, (i + 1) * angle + (j + 1) % angle, (i + 1) * angle + j) for i in range(n - 1) for j in range(angle)]
    return V.reshape(-1, 3), F


if job.get('surfaces'):
    d = np.load(job['surfaces'], allow_pickle=False)
    meta = json.loads(str(d['meta']))
    end = np.cumsum(d['grid_shape'].prod(1))
    grids = [d['grid'][a:b].reshape(shape) for a, b, shape in zip(np.r_[0, end[:-1]], end, d['grid_shape'])]
    color = linear(job['color'])
    warm = color[0] > color[2] * 1.3  # yellow and brown hair turns red in the shade. Other colors only get darker

    def hair_cel(name, c, warm):
        return cel(name, c, tuple(v * k for v, k in zip(c, (.74, .52, .42) if warm else (.62, .57, .68))), tuple(min(v * k, 1) for v, k in zip(c, (1.08, 1.22, 1.7) if warm else (1.12, 1.12, 1.12))))
    hair_mat = hair_cel('hair', color, warm)
    other_mats = {c: hair_cel(f'hair-{i + 2}', linear(c), linear(c)[0] > linear(c)[2] * 1.3) for i, c in enumerate(sorted({tuple(m['color']) for m in meta if m.get('color')}))}
    under_mat = flat_material('undercap', tuple(v * k for v, k in zip(color, (.60, .38, .28) if warm else (.46, .40, .48))))
    line_mat = flat_material('hair_line', tuple(v * k for v, k in zip(color, (.30, .13, .08) if warm else (.17, .13, .18))))
    tie_mat = cel('hair_tie', linear(job['tie_color']), dim(linear(job['tie_color']), .4))
    line_verts, line_faces = [], []
    for m, G in zip(meta, grids):
        R, C = G.shape[:2]
        F = [(i * C + j, i * C + j + 1, (i + 1) * C + j + 1, (i + 1) * C + j) for i in range(R - 1) for j in range(C - 1)]
        add_object('hair-' + m['name'], G.reshape(-1, 3).tolist(), F, {'under': under_mat, 'tie': tie_mat}.get(m['kind'], other_mats[tuple(m['color'])] if m.get('color') else hair_mat))
        if m['kind'] in ('under', 'tie'):
            continue
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, C // 2], axis=0), axis=1))]
        width = np.linalg.norm(G[:, -1] - G[:, 0], axis=1)
        for which, j in ((0, 0), (1, C - 1)):  # a groove line grows darker from where it starts, and after the fork it becomes the edge line
            if m['on_center'][which]:  # joined with the mirrored half as one ridge, so there is no groove
                continue
            groove = m['groove_rows'][which]
            initial = groove if groove is not None else 0 if m['kind'] == 'swept' or not m['neighbors'][which] else m['joined'][which]
            if R - initial < 3:
                continue
            k = np.arange(initial, R)
            s = (length[k] - length[initial]) / max(length[-1] - length[initial], 1e-6)
            radii = .0026 * np.clip(s / .15, .05, 1) * np.clip((1 - s) / .06, .15, 1)
            if m['kind'] == 'swept':
                radii = .0021 * np.clip((s - .12) / .5, .02, 1)
            V, F = tube(G[k, j], radii)
            line_faces += [tuple(v + sum(len(a) for a in line_verts) for v in f) for f in F]
            line_verts.append(V)
        for u, a, b, *end_u in m['carved']:  # with end_u the groove drifts sideways
            t = length / length[-1]
            j = (u + ((end_u[0] if end_u else u) - u) * np.clip((t - a) / max(b - a, 1e-6), 0, 1)) * (C - 1)
            j0 = np.minimum(j.astype(int), C - 2)
            share, row = (j - j0)[:, None], np.arange(R)
            H = G[row, j0] * (1 - share) + G[row, j0 + 1] * share
            k = np.nonzero((t > a) & (t < b))[0]
            if len(k) > 3:
                V, F = tube(H[k], .0017 * np.sin(np.linspace(.1, np.pi - .1, len(k))))
                line_faces += [tuple(v + sum(len(q) for q in line_verts) for v in f) for f in F]
                line_verts.append(V)
    if line_verts:
        add_object('line-hair', np.concatenate(line_verts).tolist(), line_faces, line_mat)

if job.get('blend'):
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=job['blend'], copy=True)
if job.get('glb'):
    swapped = {}
    for m in bpy.data.materials:  # glb cannot hold cel materials, so only the light color is kept
        if m.name.startswith(('hair', 'undercap', 'hair_tie')):
            n = bpy.data.materials.new(m.name + ' ')
            n.use_nodes = True
            b = next(k for k in n.node_tree.nodes if k.type == 'BSDF_PRINCIPLED')
            b.inputs['Base Color'].default_value = m.diffuse_color
            b.inputs['Roughness'].default_value = .7
            swapped[m] = n
    in_use = [(s, s.material) for o in scene.objects if o.type == 'MESH' for s in o.material_slots if s.material in swapped]
    for s, m in in_use:
        s.material = swapped[m]
    bpy.ops.export_scene.gltf(filepath=job['glb'], export_format='GLB', use_visible=True)
    for s, m in in_use:
        s.material = m

for n in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
    try:
        scene.render.engine = n
        break
    except TypeError:
        pass
scene.eevee.taa_render_samples = 32
w = bpy.data.worlds.new('camera')
scene.world = w
w.use_nodes = True
b = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
b.inputs[0].default_value, b.inputs[1].default_value = (1, 1, 1, 1), .02
scene.view_settings.view_transform = 'Standard'
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = 1024
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.use_stamp_filename = False  # do not write this computer's path into the picture
cam = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
scene.collection.objects.link(cam)
scene.camera = cam
cam.data.type, cam.data.clip_end = 'ORTHO', 100
scale = job['scale']
cam.data.ortho_scale = 1024 / scale
l = bpy.data.lights.new('camera', 'SUN')
l.energy, l.angle = 2.6, .02
sun = bpy.data.objects.new('camera', l)
scene.collection.objects.link(sun)
for name, (angle, path) in job['pictures'].items():
    a = math.radians(angle)
    d = Vector((math.sin(a), -math.cos(a), 0))
    q = (-d).to_track_quat('-Z', 'Y')
    cam.rotation_euler = q.to_euler()
    cam.location = d * 20 + Vector((0, 0, (scale - 512) / scale))
    sun.rotation_euler = (q @ Vector((.28, -.62, -.75))).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
print('## rendered', len(job['pictures']))
