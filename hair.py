"""Fits a face to an anime picture and builds 3D hair for it. This is the only command you use

  python hair.py FOLDER                    tell which stage you are on and what to do next
  python hair.py FOLDER next               run the next stage
  python hair.py FOLDER redo STAGE         run that stage again
  python hair.py FOLDER page               open the page where the person clicks to mark corrections, and wait until they press done
  python hair.py FOLDER ok STAGE "the person's words"
  python hair.py FOLDER bald               build the bald head from face.json, next to original.jpg if there is one. Use it before there is a figure
  python hair.py FOLDER request KIND       prepare the pictures and prompt for an image model (angles, figure, colormap, underlayer). Add --six for six views
  python hair.py FOLDER new [--test]       create a new character folder

Modules never call each other. Only this file links them, and only files pass between stages
"""
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import geometry, stages, surfaces, formats  # noqa: E402
from common.stages import Blocked  # noqa: E402
from modules import compare, grain, rules, pictures, press, locks, fit, support, request, blender, colormap, lines, face, draw_face, fit_face, face_match, order, match, build, width, page  # noqa: E402

crop_boxes = {'front': (330, 120, 740, 860), 'side': (330, 120, 770, 860), 'back': (220, 120, 540, 860), '45': (330, 120, 800, 860)}
crop_boxes |= {v + '-right': (1024 - x1, y0, 1024 - x0, y1) for v, (x0, y0, x1, y1) in crop_boxes.items() if v in ('side', '45')}
whole_head = (270, 90, 754, 660)  # with six views the two sides differ, so every view shows all of the hair
build_inputs = ['lines.json', 'locks.json', 'order.json', 'face/head.npz']
stage_list = [  # name, input files, needs the person's ok
    ('figure', ['figure.jpg'], False),
    ('colormap', ['colormap.jpg', 'pictures/pictures.json'], False),
    ('lines', ['points.json', 'pictures/pictures.json', 'colormap.npz'], False),
    ('face', ['bald.blend', 'face.json'], True),
    ('first_pass', ['lines.json', 'locks.json', 'face/head.npz'], False),
    ('split', build_inputs, False),
    ('fit', build_inputs, False),
    ('feedback', ['feedback.json'], True),
    ('bundle', [*build_inputs, 'fit.json'], False),
    ('finish', [*build_inputs, 'fit.json', 'bundle_fit.json'], False),
]
todo = {
    'figure': 'Put figure.jpg (front, 45°, side, back in a 2×2 sheet) in the folder. If the hair differs on the left and right, use a 3×2 sheet: front, 45°, side, back, right side, right 45°. If there is none, choose a face in face.json, match it to the original art with "bald", get the person\'s ok, make the prompts with "request angles" and "request figure", and send them to an image model once the person agrees',
    'colormap': 'Put colormap.jpg (the same sheet as the figure, every lock painted its own color) in the folder. If there is none, make the prompt with "request colormap" and send it to an image model once the person agrees',
    'lines': 'Look at pictures/ruler-*.jpg and at pictures/colormap-*.jpg, which has the color borders drawn on it. In points.json, mark both edges of every lock from root to tip with 4 to 8 points. Describe the locks in locks.json. Follow the examples in templates/',
    'face': 'Read the positions in pictures/ruler-face.jpg, write the head and eyes in face.json, and run this (the top of modules/fit_face.py explains how). If you add your own bald.blend, it is used as is. Show face/compare.jpg to the person and get their ok',
    'first_pass': 'Check that the shape stands up with large surfaces only. If it is off, fix the outer edges in points.json',
    'split': 'Split in detail along the grooves. Write the order you read from the figure in order.json (who: AI)',
    'fit': 'Run until the match score stops rising',
    'feedback': 'Open "page" and take the person\'s corrections. Change points.json or order.json as they say. When the person is happy, record it with "ok feedback"',
    'bundle': 'Join the split locks down to where a gap really shows, and fit again. It passes only when nothing is too thick and nothing is in the wrong order',
    'finish': 'Save the .blend and the .glb',
}


class Workshop:
    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        self.gate = stages.Gate(self.folder, stage_list)
        self._cache = {}

    def path(self, *p):
        return os.path.join(self.folder, *p)

    def images(self):
        if 'pictures' not in self._cache:
            self._cache['pictures'] = pictures.load(self.path('pictures'))
        return self._cache['pictures']

    def plan(self):
        return formats.read('locks', self.path('locks.json'))

    # ── one method per stage ──
    def figure(self):
        if not os.path.exists(self.path('figure.jpg')):
            raise Blocked(todo['figure'])
        d = pictures.cut_sheet(self.path('figure.jpg'), self.path('pictures'), more_colors=self.plan().get('hair_colors', []))
        self._cache.clear()
        _, pics, _ = self.images()
        for v in pics:
            pictures.ruler(pics[v], whole_head if len(pics) == 6 else crop_boxes[v], self.path('pictures', f'ruler-{v}.jpg'))
        fit_face.ruler(pics, d['scale'], self.path('pictures', 'ruler-face.jpg'))
        return True, [f'scale {d["scale"]}. Look at: pictures/ruler-*.jpg']

    def colormap(self):
        if not os.path.exists(self.path('colormap.jpg')):
            raise Blocked(todo['colormap'])
        scale, pics, _ = self.images()
        painted = Image.open(self.path('colormap.jpg')).convert('RGB')
        layout = formats.read('pictures', self.path('pictures', 'pictures.json'))['layout']
        painted = {v: pictures.unfold(painted, i, layout) for i, v in enumerate(geometry.sheet(layout)[1])}
        if self.plan().get('hair_colors'):  # several colors in the hair: read where the hair is from the color map
            cells = pictures.find_painted(pics, painted, scale)
            pictures.save_cells(cells, self.path('pictures'))
            self._cache.clear()
            painted = {v: Image.composite(g, Image.new('RGB', g.size, (200, 200, 200)), Image.fromarray(cells[v][0])) for v, g in painted.items()}
        d = colormap.read(painted)
        formats.write('colormap', self.path('colormap.npz'), d)
        for v in pics:
            colormap.draw(d, pics, v, whole_head if len(pics) == 6 else crop_boxes[v], self.path('pictures', f'colormap-{v}.jpg'))
        hit = colormap.align(d, {v: t for v, (t, _) in self.images()[2].items()})
        notes = [f'{v}: {n} pieces, {px_off}px off the figure' for v, (n, px_off) in hit.items()]
        far = [v for v, (_, px_off) in hit.items() if px_off > 5]
        return not far, notes + ([f'✗ the color map does not line up with the figure ({", ".join(far)}). Get a new one'] if far else []) + ['Look at: pictures/colormap-*.jpg']

    def lines(self):
        scale, pics, cells = self.images()
        painted = formats.read('colormap', self.path('colormap.npz'))
        d = formats.write('lines', self.path('lines.json'), lines.extract(formats.read('points', self.path('points.json')), pics, cells, {v: colormap.borders(painted, v) for v in pics}))
        for v in d['lines']:
            lines.draw(d, pics, v, (180, 110, 850, 860), 2).save(self.path('pictures', f'lines-{v}.jpg'), quality=88)
        in_use = {d2[k] for group in self.plan()['groups'] for d2 in group['locks'] for k in ('left', 'right')}
        absent = sorted(in_use - {n for items in d['lines'].values() for n in items})
        far = {n: x for n, x in d['off_groove'].items() if x > 9}
        notes = [f'missing lines: {", ".join(absent)}. Mark them in points.json'] if absent else []
        notes += [f'{n}: {x}px off the groove. Split the lock or mark the points again so that it is a single C or S' for n, x in far.items()]
        return not notes, notes + ['Look at: pictures/lines-*.jpg']

    def face(self):
        scale, pics, cells = self.images()
        os.makedirs(self.path('face'), exist_ok=True)
        bald_path = self.path('bald.blend')
        if not os.path.exists(bald_path):
            bald_path = self.build_face(scale, pics, 'fitted')
        blender.run_job('extract', {'bald': bald_path, 'out': self.path('face', 'start.npz')})
        spec = self.plan()
        T = formats.read('head', self.path('face', 'start.npz'))['triangles']
        bases = support.make(T, spec, scale)
        builder = locks.Builder(spec, formats.read('lines', self.path('lines.json')), bases, scale, raw_lines=True)
        edges = [builder.edge(d[k], group.get('support', 'scalp'), group) for group in spec['groups'] if group['kind'] in ('bangs', 'side_lock') for d in group['locks'] for k in ('left', 'right')]
        table = press.measure(edges, bases['scalp'], at_most=spec.get('press_limit', .17))
        with open(self.path('face', 'press.json'), 'w', encoding='utf-8') as f:
            json.dump(table, f)
        blender.run_job('carve', {'bald': bald_path, 'press': self.path('face', 'press.json'), 'out_blend': self.path('face', 'head.blend'), 'out_npz': self.path('face', 'head.npz')})
        shots = self.render(None, 'face')
        board = self.board(1.)
        values = face.measure(board.face, pics)
        formats.write('face_values', self.path('face', 'values.json'), {'bald': formats.signature(bald_path), **values})
        face.compare(pics, shots, values, self.path('face', 'compare.jpg'))
        rate, mismatches = face_match.measure(pics, {v: Image.open(self.path('face', v + '.png')).convert('RGBA') for v in pics}, scale, self.path('face', 'match.jpg'))
        return True, [f'pressed the head under the hair back by up to {np.max(table["values"]) * scale:.0f}px. The face seen from the front is unchanged', f'the profile is {values["profile_diff"]}px off the figure', f'head and eyes match {rate:.0%}', *mismatches, 'Look at: face/compare.jpg, face/match.jpg. Show them to the person and get their ok']

    def first_pass(self):
        meshes, _ = self.build('groups', None, relations=[])
        table = match.measure(meshes, self.board())
        self.render_and_compare(meshes, 'first_pass')
        weak = table['face_area'] < .60 or table['back'] < .70 or table['side'] < .70
        return not weak, [self.match_text(table), *(['The shape does not stand up with large surfaces only. Fix the outer edges in points.json and the outline in locks.json'] if weak else []), 'Look at: passes/first_pass.jpg']

    def split(self):
        if not os.path.exists(self.path('order.json')):
            raise Blocked('There is no order.json. ' + todo['split'])
        meshes, rels = self.build('split', None)
        notes, _ = self.check(meshes, rels, 'split')
        self.render_and_compare(meshes, 'split')
        return not any(m.startswith('✗ order') for m in notes), [*notes, 'Look at: passes/split.jpg']  # thickness is enforced after the fit

    def fit(self):
        return self._fit('split', 'fit.json')

    def feedback(self):
        if not os.path.exists(self.path('feedback.json')):
            if not self.gate.state.get('test'):
                raise Blocked('No feedback from the person yet. Open "page"')
            formats.write('feedback', self.path('feedback.json'), {'flows': [], 'words': '', 'order': [], 'none': 'test folder, passed without feedback from the person'})
        return True, ['Show the person that their corrections are in, and get their ok' if not self.gate.state.get('test') else 'test folder, going on without feedback from the person']

    def bundle(self):
        return self._fit('bundle', 'bundle_fit.json', formats.read('fit', self.path('fit.json'))['shifts'])

    def finish(self):
        meshes, rels = self.build('bundle', formats.read('fit', self.path('bundle_fit.json'))['shifts'])
        notes, passes = self.check(meshes, rels, 'finish', 'bundle')
        os.makedirs(self.path('output'), exist_ok=True)
        is_draft = self.gate.state.get('test')
        name = 'draft' if is_draft else 'hair'
        shots = self.render(meshes, 'output', blend=self.path('output', name + '.blend'), glb=self.path('output', name + '.glb'))
        _, pics, _ = self.images()
        compare.side_by_side([('figure', pics), ('built hair' + (" (draft: before the person's ok)" if is_draft else ''), shots)], self.path('output', 'compare.jpg'))
        return passes, [*notes, f'output/{name}.blend, {name}.glb, compare.jpg', *(['test folder, saved only as a draft'] if is_draft else [])]

    # ── shared by several stages ──
    def build_face(self, scale, pics, name):
        """Edits the face chosen from faces/ as face.json says and saves it as face/NAME.blend. pics: the figure views, or None if there is no figure yet"""
        values = fit_face.values(formats.read('face', self.path('face.json')), scale, pictures.not_background(pics['side']) if pics else None)
        os.makedirs(self.path('face'), exist_ok=True)
        drawn = self.path('face', 'drawn_face.png') if values.get('drawn_face') else None
        if drawn:
            draw_face.draw(values['drawn_face'], scale, drawn)
        out_path = self.path('face', name + '.blend')
        blender.run_job('fit_face', {'base': fit_face.base_path(values['base']), 'values': values, 'drawn_face': drawn, 'out': out_path})
        return out_path

    def bald(self):
        """Matches the original art before there is a figure. The "request angles" command uses the bald head made here"""
        given = formats.read('face', self.path('face.json'))
        scale, eye = given.get('scale', 280), (given.get('original') or {}).get('eye')
        art = next((Image.open(self.path('original' + e)) for e in ('.jpg', '.png') if os.path.exists(self.path('original' + e))), None)
        bald_path = self.build_face(scale, None, 'first')
        pics = {v: [geometry.views[v], self.path('face', f'first-{v}.png')] for v in ('front', '45')}
        blender.run_job('model', {'bald': bald_path, 'surfaces': None, 'scale': scale, 'pictures': pics})
        fit_face.first_face(art, eye, scale, {v: compare.load(p) for v, (_, p) in pics.items()}, self.path('face', 'first_face.jpg'))
        if art is not None and eye:
            fit_face.original_ruler(art, eye, scale, self.path('face', 'original_ruler.png'))
            print('Read positions from: face/original_ruler.png')
        elif art is not None:
            print('Write the centers of the two irises of the original art under "original" in face.json to get them side by side with a ruler')
        print('Look at: face/first_face.jpg. Show it to the person, get their ok, then "request angles"')

    def board(self, zoom=.5):
        if ('board', zoom) not in self._cache:
            scale, _, cells = self.images()
            self._cache['board', zoom] = match.Board(formats.read('head', self.path('face', 'head.npz'))['triangles'], cells, scale, zoom)
        return self._cache['board', zoom]

    def line_sets(self, level):
        """Tails are held to a C or S only as large pieces in the first pass and are released from the split on, because some hair separates along its waves. Bangs and side locks stay a single C or S to the end"""
        d = formats.read('lines', self.path('lines.json'))
        return d if level == 'groups' else lines.with_waves(d)

    def supports(self, spec):
        path = self.path('face', 'support.npz')
        table = [formats.signature(self.path('face', 'head.npz')) or '', json.dumps([spec.get('outline'), spec.get('tail_volume')], ensure_ascii=False)]
        old = formats.read('support', path, {}) if os.path.exists(path) else {}
        if 'made_from' not in old or [str(x) for x in old['made_from']] != table:
            bases = support.make(formats.read('head', self.path('face', 'head.npz'))['triangles'], spec, self.images()[0])
            formats.write('support', path, {**surfaces.pack(bases), 'made_from': np.array(table)})
            return bases
        return surfaces.unpack({k: v for k, v in old.items() if k != 'made_from'})

    def build(self, level, shifts, relations=None, heights=None):
        """(surfaces, expanded relations). If heights are given, the order is not solved again"""
        scale, _, _ = self.images()
        spec, line_sets = self.plan(), self.line_sets(level)
        bases = self.supports(spec)
        builder = locks.Builder(spec, line_sets, bases, scale, {'shifts': shifts or {}})
        ribbons = grain.add(builder.build(level), spec, scale)  # no grain is carved while fitting, so the outline stays the same
        extras = [build.undercap(spec['undercap'], bases, scale, spec.get('undercap_lift', .004))] if spec.get('undercap') else []
        for n in spec.get('ties', {}):
            tie = build.hair_tie(n, builder.knot(n))
            opposite = abs(spec['ties'][n]['place'][0] - 512) / scale > .05  # a single tie in the middle, as on a ponytail, is not mirrored onto itself
            extras += tie + [{**m, 'name': m['name'] + '-mirror', 'mirror': True, 'grid': m['grid'][:, ::-1] * [-1, 1, 1]} for m in tie if opposite]
        make_surfaces = lambda h: build.build(ribbons, bases, h)
        if relations is None:
            relations = formats.read('order', self.path('order.json'))['relations']
        expanded, unknown = order.expand(relations, ribbons)
        if unknown:
            raise Blocked('order.json has unknown names: ' + ', '.join(unknown))
        loops = order.loops(expanded)
        if loops:
            raise Blocked('These cannot all be true. Ask the person: ' + '; '.join(' > '.join(g) for g in loops[:3]))
        if heights is None:
            heights, meshes = order.solve(make_surfaces, self.board(), expanded, {r['name']: len(r['left']) for r in ribbons}, bases['scalp']) if expanded else ({}, make_surfaces({}))
        else:
            meshes = make_surfaces(heights)
        self.heights = heights
        return meshes + extras, expanded

    def match_text(self, table):
        return 'match: ' + ', '.join(f'{k} {v * 100:.1f}' for k, v in table.items())

    def check(self, meshes, rels, name, level='split'):
        """(notes, passed). Fails if a middle is too thick or a stated order is reversed"""
        scale, _, _ = self.images()
        board = self.board()
        owner = {v: board.stack([board.piece(m, v) for m in meshes], v)[1] for v in board.cells}
        table = board.measure(owner)
        painted = colormap.color_shares(formats.read('colormap', self.path('colormap.npz')), {v: owner[v] for v in geometry.scored_on(board)}, [m['name'] for m in meshes])
        straying = [r for r in painted if r['share'] < .6 and meshes[[m['name'] for m in meshes].index(r['name'])]['kind'] not in ('under', 'tie')]
        row = width.measure(meshes, self.line_sets(level), scale)
        head = width.violations(row)
        flipped = order.find_flipped(meshes, self.board(), rels)
        broken = rules.check_all(meshes, scale, () if level == 'groups' else ('tail',))
        pierced = order.pierced_pairs(order.current(meshes, self.board(), rels))
        formats.write('check', self.path('passes', name + '-check.json'), {'rows': row, 'match': table, 'flipped': flipped, 'rules': broken, 'pierced': pierced, 'colormap': painted})
        notes = [self.match_text(table)]
        notes += ['✗ thickness: ' + t for t in head] or ['thickness: no lock is too thick in the middle']
        notes += [f"✗ order: {r['top']} should be over {r['bottom']} but is reversed at {r['view']} {r['place']} (said by: {r['who']})" for r in flipped] or [f'order: all {len(rels)} stated pairs hold']
        share = sum(r['share'] * r['cells'] for r in painted) / max(sum(r['cells'] for r in painted), 1)
        notes += [f'color map: {share * 100:.0f}% of the locks stay inside their own color'] + [f"△ color map: {r['name']}: crosses a color border in {r['view']} (only {r['share'] * 100:.0f}% in its own color)" for r in straying]
        notes += [f'△ rules: {n}: {", ".join(t)}' for n, t in broken.items()]
        notes += [f"? ask the person: which is on top, {r['a']} or {r['b']} ({r['view']})" for r in pierced]
        return notes, not head and not flipped

    def _fit(self, level, out_path, shifts=None):
        spec = self.plan()
        line_sets = self.line_sets(level)['lines']
        scale, _, _ = self.images()
        bases = self.supports(spec)
        group_lines = {group['name']: [(v, n) for v in geometry.scored for n in dict.fromkeys(d[k] for d in group['locks'] for k in ('left', 'right')) if n in line_sets.get(v, {})] for group in spec['groups'] if group['kind'] != 'swept' and not group.get('shell')}  # moving the inner grooves of a shell barely changes the score, so they would drift. Keep them as read from the figure
        this = 'fit' if level == 'split' else 'bundle'
        if self.gate.status_of(this) == 'failed' and os.path.exists(self.path(out_path)):  # if the inputs are unchanged, go on from where it stopped
            shifts = formats.read('fit', self.path(out_path))['shifts']
        meshes, rels = self.build(level, shifts)
        shifts, notes, first, resting = shifts or {}, [], match.score(match.measure(meshes, self.board())), set()
        amount = 1.
        thick_penalty = lambda items: amount * width.penalty(width.measure(items, {'lines': line_sets}, scale))
        allowed = lambda v, n, k: geometry.bend_count(locks.shifted_line(line_sets[v][n], k), 7) <= max(1, geometry.bend_count(line_sets[v][n], 7))
        for round_no in range(5):
            heights = self.heights

            def make_surfaces(name, shift):
                only = {**spec, 'groups': [d for d in spec['groups'] if d['name'] == name]}
                builder = locks.Builder(only, {'lines': line_sets}, bases, scale, {'shifts': shift})
                builder.depth_map = depth
                return build.build(builder.build(level), bases, heights)
            depth = locks.Builder(spec, {'lines': line_sets}, bases, scale, {'shifts': shifts}).depth_map
            all_group_lines = {**group_lines, **{d['name']: [] for d in spec['groups'] if d['name'] not in group_lines}}
            shifts, before, after = fit.one_round(make_surfaces, all_group_lines, self.board(), match.score, thick_penalty, allowed, shifts, 2. if round_no < 3 else 1., resting)
            meshes, rels = self.build(level, shifts)
            notes.append(f'round {round_no + 1}: {before * 100:.1f} → {after * 100:.1f}')
            print(notes[-1], flush=True)
            if after - before < .002:
                if not width.violations(width.measure(meshes, {'lines': line_sets}, scale)):
                    break
                amount *= 4  # the score has stopped rising but some lock is still thick: give up some match to make it thinner
                resting.clear()
        rising = after - before >= .002
        formats.write('fit', self.path(out_path), {'shifts': shifts, 'score': match.score(match.measure(meshes, self.board())), 'first': first, 'rounds': notes})
        findings, passes = self.check(meshes, rels, level + '-fit', level)
        self.render_and_compare(meshes, level + '-fit')
        if rising:
            findings.append('✗ still rising. Run it once more')
        return passes and not rising, [*findings, f'Look at: passes/{level}-fit.jpg']

    def render(self, meshes, place, **more):
        scale, figure, _ = self.images()
        os.makedirs(self.path(place), exist_ok=True)
        if meshes is not None:
            formats.write('surfaces', self.path(place, 'surfaces.npz'), formats.pack_ragged(meshes, ['grid']))
        spec = self.plan()
        pics = {v: [geometry.views[v], self.path(place, f'{v}.png')] for v in figure}
        blender.run_job('model', {'bald': self.path('face', 'head.blend'), 'surfaces': self.path(place, 'surfaces.npz') if meshes is not None else None, 'color': spec.get('color', [250, 186, 104]), 'tie_color': spec.get('tie_color', [38, 36, 40]),
                         'scale': scale, 'blend': more.get('blend'), 'glb': more.get('glb'), 'pictures': pics})
        return {v: compare.load(p[1]) for v, p in pics.items()}

    def render_and_compare(self, meshes, name):
        shots = self.render(meshes, os.path.join('passes', name))
        _, pics, _ = self.images()
        compare.side_by_side([('figure', pics), (name, shots)], self.path('passes', name + '.jpg'))

    def page(self, show=True, port=0):
        _, pics, _ = self.images()
        name = 'bundle-fit' if os.path.exists(self.path('passes', 'bundle-fit', 'surfaces.npz')) and self.gate.status_of('bundle') in ('done', 'failed') else 'split-fit'
        if not os.path.exists(self.path('passes', name, 'surfaces.npz')):
            raise Blocked('Run up to "fit" first')
        meshes = formats.unpack_ragged(formats.read('surfaces', self.path('passes', name, 'surfaces.npz')), ['grid'])
        relations = formats.read('order', self.path('order.json'), {'relations': []})['relations']
        expanded, _ = order.expand(relations, meshes)
        board = self.board()
        owner = {v: board.stack([board.piece(m, v) for m in meshes], v)[1] for v in board.cells}
        current = order.current(meshes, board, expanded)
        d = page.data(os.path.basename(self.folder), meshes, owner, {v: compare.load(self.path('passes', name, v + '.png')) for v in pics}, pics, current, order.find_flipped(meshes, board, expanded), relations)
        d['questions'] = order.pierced_pairs(current)
        reply = page.serve(page.page_html(d), lambda x: formats.write('feedback', self.path('feedback.json'), {'flows': [], 'words': '', **x}), port, show, lambda *a: print(*a, flush=True))
        formats.write('order', self.path('order.json'), {'relations': page.merge(reply, relations)})
        print(f"From the person: order {len(reply.get('order', []))}, flows {len(reply.get('flows', []))}, words {reply.get('words', '')!r}")
        print('The order is now in order.json. For flows and words, read feedback.json and fix points.json and locks.json. Then "next"')

    def request(self, kind, six=False):
        figure = self.path('figure.jpg')
        six = six or os.path.exists(figure) and pictures.layout(Image.open(figure)) == 'six'
        if kind not in request.texts:
            raise Blocked('kinds: ' + ', '.join(request.texts))
        path = request.write(kind, self.path('request'), six)
        if kind == 'angles':
            bald_path = next((p for p in (self.path('bald.blend'), self.path('face', 'first.blend')) if os.path.exists(p)), None)
            if not bald_path:
                raise Blocked('Run "bald" first')
            blender.run_job('model', {'bald': bald_path, 'surfaces': None, 'scale': 280, 'pictures': {v: [a, self.path('request', f'bald-{v}.png')] for v, a in geometry.views.items() if six or v in geometry.four}})
            request.gather([self.path('request', f'bald-{v}.png') for v in geometry.views if six or v in geometry.four], self.path('request', 'angles-upload.png'))
            uploads = 'the original art and request/angles-upload.png'
        else:
            uploads = {'figure': 'the picture you got from "angles" (in a new chat)', 'colormap': 'figure.jpg', 'underlayer': 'figure.jpg and the color map'}[kind]
        print(f'Prompt: {path}\nUpload with it: {uploads}\nSend it only after the person agrees')

    # ── running stages ──
    def run(self, name):
        self.gate.check_before(name)
        passes, notes = getattr(self, name)()
        self.gate.record(name, passes, notes)
        print(f'[{name}] ' + ('passed' if passes else 'did not pass'))
        for m in notes:
            print('  ' + m)

    def report(self):
        marks = {'done': '●', 'not yet': '○', 'redo': '↻', 'failed': '✗', 'waiting for ok': '?'}
        print(("test folder (goes on without the person's ok, but only as far as a draft)\n" if self.gate.state.get('test') else '') + '  '.join(marks[self.gate.status_of(n)] + n for n, *_ in stage_list))
        n, status = self.gate.current()
        if n is None:
            print('all done')
        elif status == 'waiting for ok':
            print(f'"{n}": waiting for the person\'s ok. Once you have it: ok {n} "the person\'s words"')
        else:
            print(f'Next is "{n}" ({status}): {todo[n]}')
            for m in self.gate.state['stages'].get(n, {}).get('words', []) if status == 'failed' else []:
                print('  ' + m)


def new_folder(folder, is_test):
    if os.path.exists(os.path.join(folder, 'state.json')):
        raise Blocked('This is already a character folder')
    os.makedirs(folder, exist_ok=True)
    formats.write('state', os.path.join(folder, 'state.json'), {'stages': {}, 'test': is_test})
    for n in ('face.json', 'points.json', 'locks.json', 'order.json'):
        if not os.path.exists(os.path.join(folder, n)):
            shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates', n), os.path.join(folder, n))


def main(notes):
    if not notes or notes[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    folder, command, more = notes[0], (notes[1] if len(notes) > 1 else 'status'), notes[2:]
    try:
        if command == 'new':
            new_folder(folder, '--test' in more)
        elif not os.path.exists(os.path.join(folder, 'state.json')):
            raise Blocked(f'Not a character folder. First run: python hair.py {folder} new')
        shop = Workshop(folder)
        if command == 'next':
            n, status = shop.gate.current()
            if n and status != 'waiting for ok':
                shop.run(n)
        elif command == 'redo' and more:
            shop.run(more[0])
        elif command == 'ok' and len(more) >= 2:
            shop.gate.ok(more[0], ' '.join(more[1:]))
        elif command == 'page':
            shop.page('--no-open' not in more)
        elif command == 'bald':
            shop.bald()
        elif command == 'request' and more:
            shop.request(more[0], '--six' in more)
        elif command not in ('status', 'new'):
            raise Blocked('Unknown command. Run python hair.py to see how to use it')
        shop.report()
        return 0
    except (Blocked, formats.FormatError, blender.Stopped, fit_face.CannotFit, KeyError) as e:
        print('stopped:', e.args[0] if e.args else e)
        return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
