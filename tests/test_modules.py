import threading
import unittest
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

from common import geometry, surfaces
from modules import compare, grain, rules, pictures, press, locks, fit, support, request, colormap, lines, face, order, match, build, width, page
from tests import helpers

empty_cells = {v: (np.zeros((1024, 1024), bool), np.ones((1024, 1024), bool)) for v in geometry.views}


def board(cells=empty_cells):
    return match.Board(np.zeros((1, 3, 3)) + [0, 0, -5.], cells, 280)


class LinesTest(unittest.TestCase):
    def test_follows_the_groove(self):
        g = Image.new('RGB', (1024, 1024), (240, 180, 100))
        for x in range(20, 1024, 40):
            ImageDraw.Draw(g).line([(x, 0), (x, 1023)], fill=(90, 50, 20), width=3)
        hair = np.ones((1024, 1024), bool)
        d = lines.extract({'lines': {'front': {'groove': [[504, 200], [505, 300], [504, 400]], 'hidden*': [[504, 200], [504, 400]]}}}, {'front': g}, {'front': (hair, hair)})
        self.assertAlmostEqual(d['lines']['front']['groove'][30][0], 500, delta=1.6)
        self.assertAlmostEqual(d['lines']['front']['hidden'][30][0], 504, delta=.1)

    def test_tail_waves_live_from_the_split_stage(self):
        y = np.linspace(100, 900, 17)
        wavy = np.stack([500 + 30 * np.sin((y - 100) / 800 * 5 * np.pi), y], 1).tolist()
        hair = np.ones((1024, 1024), bool)
        d = lines.extract({'smooth_at': {'t': []}, 'lines': {'front': {'ta*': wavy, 'front*': wavy}}}, {'front': Image.new('RGB', (1024, 1024), 'white')}, {'front': (hair, hair)})
        post = lines.with_waves(d)['lines']['front']
        bends = lambda p: geometry.bend_count(np.array(p), 7)
        self.assertGreater(bends(post['ta']), bends(d['lines']['front']['ta']))
        self.assertEqual(post['front'], d['lines']['front']['front'])
        self.assertLessEqual(bends(post['front']), 1)


class ColormapTest(unittest.TestCase):
    def test_pieces_borders_and_shares(self):
        g = Image.new('RGB', (1024, 1024), (200, 200, 200))
        d = ImageDraw.Draw(g)
        for k, color in enumerate(((240, 40, 40), (250, 200, 30), (40, 160, 60))):
            d.rectangle([400 + 60 * k, 200, 459 + 60 * k, 400], fill=color, outline=(20, 20, 20), width=2)
        painted = colormap.read({'front': g})
        L = painted['cells-front']
        self.assertEqual(len({L[300, 430], L[300, 490], L[300, 550]}), 3)
        self.assertEqual(L[300, 700], 0)
        b = colormap.borders(painted, 'front')
        self.assertGreater(b[300, 458:463].max(), .9)
        self.assertLess(b[300, 430], .1)
        owner = np.full((512, 512), -1)
        owner[100:200, 202:228] = 0
        owner[100:200, 215:245] = 1
        r = {x['name']: x['share'] for x in colormap.color_shares(painted, {'front': owner}, ['inside', 'astride'])}
        self.assertGreater(r['inside'], .95)
        self.assertLess(r['astride'], .8)

    def test_follows_color_borders_too(self):
        g = Image.new('RGB', (1024, 1024), (240, 180, 100))
        hair = np.ones((1024, 1024), bool)
        cells = np.where(np.arange(1024)[None] < 500, 1, 2) * np.ones((1024, 1), int)
        d = lines.extract({'lines': {'front': {'groove': [[504, 200], [505, 300], [504, 400]]}}}, {'front': g}, {'front': (hair, hair)}, {'front': colormap.borders({'cells-front': cells}, 'front')})
        self.assertLess(d['lines']['front']['groove'][30][0], 502.5)


class LocksTest(unittest.TestCase):
    def setUp(self):
        self.builder = locks.Builder(helpers.plan(), helpers.lines(), helpers.support(), 280)

    def test_one_sheet_above_the_fork(self):
        a, b = self.builder.build('bundle')
        k = a['joined'][1]
        self.assertGreater(k, 3)
        np.testing.assert_allclose(a['right'][:k + 1], b['left'][:k + 1], atol=1e-9)
        self.assertGreater(np.linalg.norm(a['right'][-1] - b['left'][-1]), .2)

    def test_split_level_separates_earlier_at_the_groove(self):
        self.assertLess(self.builder.build('split')[0]['joined'][1], self.builder.build('bundle')[0]['joined'][1])

    def test_first_pass_is_one_sheet_on_top_and_splits_below(self):
        a, b = self.builder.build('groups')
        self.assertGreater(a['joined'][1], 3)
        self.assertGreater(np.linalg.norm(a['right'][-1] - b['left'][-1]), .2)

    def test_tips_continue_the_flow_to_their_own_end(self):
        spec = helpers.plan()
        spec['groups'][0]['locks'] = [{'name': 'lock', 'left': 'p', 'right': 'r', 'tips': [{'share': [0, .5], 'start': .6, 'tip': [470, 330, 340]}, {'share': [.5, 1], 'start': .7, 'tip': [540, 330, 330]}]}]
        a, b = locks.Builder(spec, helpers.lines(), helpers.support(), 280).build('bundle')
        self.assertEqual([a['name'], b['name']], ['lock1', 'lock2'])
        np.testing.assert_allclose(a['left'][-1], [(470 - 512) / 280, (330 - 512) / 280, 1 - 340 / 280], atol=1e-6)
        k = a['joined'][1]
        np.testing.assert_allclose(a['right'][:k + 1], b['left'][:k + 1], atol=1e-9)

    def test_shell_keeps_its_edge_and_swells_inside(self):
        spec = helpers.plan()
        plain = build.build(locks.Builder(spec, helpers.lines(), helpers.support(), 280).build('bundle'), helpers.support())
        spec['groups'][0]['shell'] = [{'locks': [d['name'] for d in spec['groups'][0]['locks']], 'bulge': 12}]
        ribbons = locks.Builder(spec, helpers.lines(), helpers.support(), 280).build('bundle')
        puffed = build.build(ribbons, helpers.support())
        dist = [np.linalg.norm(a['grid'] - b['grid'], axis=-1) for a, b in zip(plain, puffed)]
        self.assertLess(max(dist[0][:, 0].max(), dist[1][:, -1].max()), .004)  # outer edges of the shell
        self.assertLess(max(d[-1].max() for d in dist), .004)  # tips
        self.assertGreater(dist[0].max() * 280, 6)
        k = ribbons[0]['joined'][1]
        np.testing.assert_allclose(puffed[0]['grid'][:k, -1], puffed[1]['grid'][:k, 0], atol=.004)  # shared grooves do not open

    def test_raising_the_shell_peak_swells_the_upper_part(self):
        def swell_row(**more):
            spec = helpers.plan()
            this = [d['name'] for d in spec['groups'][0]['locks']]
            G = []
            for bulge in (0, 12):
                spec['groups'][0]['shell'] = [{'locks': this, 'bulge': bulge, **more}]
                G.append(build.build(locks.Builder(spec, helpers.lines(), helpers.support(), 280).build('bundle'), helpers.support())[0]['grid'])
            return np.linalg.norm(G[1] - G[0], axis=-1).max(1).argmax()
        self.assertLess(swell_row(peak=.25), swell_row())
        self.assertEqual(swell_row(peak=.42), swell_row())

    def test_shell_lift_starts_after_the_fork(self):
        spec = helpers.plan()
        this = [d['name'] for d in spec['groups'][0]['locks']]
        sheet = spec['groups'][0]['shell'] = [{'locks': this, 'bulge': 0}]
        plain = build.build(locks.Builder(spec, helpers.lines(), helpers.support(), 280).build('bundle'), helpers.support())[0]['grid']
        sheet[0]['lift'] = {this[0]: 3}
        m = build.build(locks.Builder(spec, helpers.lines(), helpers.support(), 280).build('bundle'), helpers.support())[0]
        diff = (m['grid'] - plain) * 280
        k = m['joined'][1]
        self.assertLess(np.abs(diff[:k + 1]).max(), .01)  # the shared upper part stays
        self.assertAlmostEqual(-diff[-1, 0, 1], 3, delta=.3)  # 3px forward all the way to the tip
        self.assertLess(np.abs(diff[..., 0]).max(), .6)  # the place in the front view stays

    def test_hair_sits_on_the_scalp_and_is_raw_only_for_pressing(self):
        spec, sup = helpers.plan(), helpers.support()
        lines = helpers.lines()
        scalp_ball = helpers.support()['scalp']
        P = scalp_ball.lay(np.array([[x, -.4, z] for x, z in zip(np.linspace(-.1, -.3, 160), np.linspace(.25, -.1, 160))]), np.full(160, -.03))
        Q = locks.above_scalp(P, scalp_ball, .014)
        self.assertGreater(scalp_ball.gap(Q).min(), .010)
        np.testing.assert_allclose(Q[:, [0, 2]], P[:, [0, 2]], atol=1e-9)  # bangs keep their place in the front view
        self.assertLess(np.abs(np.diff(Q[:, 1] - P[:, 1], 2)).max(), .002)  # points that collide do not stick out on their own
        group = spec['groups'][0]
        this = group['locks'][0]['left']
        unmoved, shift = (locks.Builder(spec, lines, sup, 280, raw_lines=t).edge(this, 'scalp', group) for t in (True, False))
        self.assertLessEqual((shift - unmoved)[:, 1].max(), 1e-9)

    def test_both_grooves_meet_at_a_given_tip(self):
        spec = helpers.plan()
        spec['groups'][0]['locks'][0]['tip'] = [480, 330, 390]
        a = locks.Builder(spec, helpers.lines(), helpers.support(), 280).build('bundle')[0]
        np.testing.assert_allclose(a['left'][-1], [(480 - 512) / 280, (330 - 512) / 280, 1 - 390 / 280], atol=1e-6)

    def test_grain_carves_the_middle_and_keeps_the_edges(self):
        spec = helpers.plan()
        ribbons = self.builder.build('bundle')
        new = grain.add(ribbons, spec, 280)
        self.assertTrue(any(o['height'] < 0 for r in new for o in r['grain']))
        self.assertEqual([r['grain'] for r in new], [r['grain'] for r in grain.add(ribbons, spec, 280)])
        pre, post = build.build([{**r, 'grain': [{**o, 'height': 0.} for o in r['grain']]} for r in new], helpers.support()), build.build(new, helpers.support())
        d = np.linalg.norm(pre[0]['grid'] - post[0]['grid'], axis=-1)
        self.assertGreater(d.max(), .002)
        self.assertLess(d[:, [0, -1]].max(), 1e-3)
        spec['groups'][0]['grain'] = 0
        self.assertEqual(grain.add(ribbons, spec, 280)[0]['grain'], [])

    def test_center_line_joins_the_mirrored_half_as_one_ridge(self):
        def built(**more):
            spec = helpers.plan(mirror=True, **more)
            spec['groups'][0]['kind'] = 'swept'
            spec['groups'][0]['locks'] = [{'name': 'lock', 'left': 'p', 'right': 'r'}]
            return {m['name']: m for m in build.build(locks.Builder(spec, helpers.lines(), helpers.support(), 280).build('bundle'), helpers.support())}
        items = built(center_line='r')
        a, b = items['lock'], items['lock-mirror']
        self.assertLess(np.abs(a['grid'][:-1, -1, 0]).max(), .002)  # it is in the middle
        np.testing.assert_allclose(a['grid'][:-1, -1], b['grid'][:-1, 0], atol=.004)  # no gap opens
        self.assertEqual((a['on_center'], b['on_center']), ([False, True], [True, False]))
        k, pos = 10, helpers.support()['scalp'].gap(a['grid'])
        self.assertGreater(pos[k, -1], pos[k, 0] + .003)  # the middle is a peak, not a groove
        self.assertEqual(built()['lock']['on_center'], [False, False])

    def test_tip_is_one_point_and_mirror_is_flipped(self):
        builder = locks.Builder(helpers.plan(mirror=True), helpers.lines(), helpers.support(), 280)
        a, b, c, d = builder.build('bundle')
        np.testing.assert_allclose(a['left'][-1], a['right'][-1])
        np.testing.assert_allclose(c['left'], a['right'] * [-1, 1, 1])

    def test_joined_points_stay_equal_after_building(self):
        surfaces = build.build(self.builder.build('bundle'), helpers.support())
        k = surfaces[0]['joined'][1]
        np.testing.assert_allclose(surfaces[0]['grid'][1:k, -1], surfaces[1]['grid'][1:k, 0], atol=.006)

    def test_tail_rising_over_the_tie_follows_the_side_line(self):
        sup = {**helpers.support(), 'tail_volume-p': support.TubeSurface(support.tube_table([[150, 660, 700, 490, 534], [300, 670, 760, 456, 568], [700, 680, 760, 466, 560]], 280))}
        line_sets = {'lines': {'side': {'t': [[650, 200], [680, 155], [730, 180], [758, 300], [750, 700]]}, 'back': {'t': [[500, 170], [488, 300], [500, 700]]}}}
        P = locks.Builder(helpers.plan(), line_sets, sup, 280).edge('t', 'tail_volume-p', {'kind': 'tail', 'support': 'tail_volume-p'})
        crest = int(P[:, 2].argmax())
        self.assertGreater(P[crest, 2] - P[0, 2], .14)  # rises from the root
        self.assertGreater(P[-1, 1], P[0, 1] + .3)  # and falls over to the back
        self.assertAlmostEqual(P[crest, 0], 12 / 280, delta=.01)  # the back line gives the horizontal place

    def test_never_goes_through_the_scalp(self):
        for m in build.build(self.builder.build('bundle'), helpers.support(), {'left': np.full((30, 3), -.05), 'right': np.full((30, 3), -.05)}):
            self.assertGreater(helpers.ball(.5).gap(m['grid']).min(), -.001)


class OrderTest(unittest.TestCase):
    def make_surfaces(self, heights):
        """Two strips that overlap sideways. b is in front"""
        out = [helpers.strip(-.15, .05, -.60, name='a'), helpers.strip(-.05, .15, -.61, name='b')]
        for m in out:
            h = heights.get(m['name'])
            if h is not None:
                u = np.linspace(0, 2, 11)
                m['grid'][..., 1] -= np.array([np.interp(u, [0, 1, 2], q) for q in h])
        return out

    def solve_with(self, relations):
        expanded, need = order.expand(relations, self.make_surfaces({}))
        self.assertEqual(need, [])
        return expanded, order.solve(self.make_surfaces, board(), expanded, {'a': 20, 'b': 20}, helpers.ball(.3))[1]

    def test_flips_as_the_person_says(self):
        notes = [{'top': 'a', 'bottom': 'b', 'range': None, 'view': None, 'who': 'person'}]
        self.assertTrue(order.find_flipped(self.make_surfaces({}), board(), notes))
        expanded, surfaces = self.solve_with(notes)
        self.assertEqual(order.find_flipped(surfaces, board(), expanded), [])

    def test_covers_above_and_tucks_under_below(self):
        notes = [{'top': 'a', 'bottom': 'b', 'range': [0, 265], 'who': 'person'}, {'top': 'b', 'bottom': 'a', 'range': [295, 1024], 'who': 'person'}]
        expanded, surfaces = self.solve_with(notes)
        self.assertEqual(order.find_flipped(surfaces, board(), expanded), [])

    def test_person_outranks_the_ai(self):
        expanded, _ = order.expand([{'top': 'b', 'bottom': 'a', 'who': 'AI'}, {'top': 'a', 'bottom': 'b', 'who': 'person'}], self.make_surfaces({}))
        self.assertEqual([r['who'] for r in expanded], ['person'])

    def test_ai_keeps_the_heights_the_person_left_out(self):
        expanded, _ = order.expand([{'top': 'b', 'bottom': 'a', 'range': None, 'who': 'AI'}, {'top': 'a', 'bottom': 'b', 'range': [280, 1024], 'who': 'person'}], self.make_surfaces({}))
        self.assertEqual([(r['top'], list(r['range'])) for r in expanded], [('a', [280, 1024]), ('b', [0, 280])])
        self.assertFalse(order.loops(expanded))

    def test_finds_loops(self):
        self.assertTrue(order.loops([{'top': a, 'bottom': b} for a, b in ('pq', 'qr', 'rp')]))
        self.assertFalse(order.loops([{'top': 'p', 'bottom': 'q', 'range': [0, 300]}, {'top': 'q', 'bottom': 'p', 'range': [305, 900]}]))

    def test_current(self):
        r, = [r for r in order.current(self.make_surfaces({}), board()) if r['view'] == 'front']
        self.assertEqual((r['a'], r['b'], r['a_over']), ('a', 'b', 0))


class MeasureTest(unittest.TestCase):
    line_sets = {'lines': {'front': {'k': [[484, 196], [484, 280], [484, 364]], 'n': [[540, 196], [540, 280], [540, 364]]}}}

    def strip(self, breadth):
        m = helpers.strip(-breadth / 2, breadth / 2)
        return {**m, 'line_names': ['k', 'n'], 'open_tip': False}

    def test_catches_a_thick_middle(self):
        self.assertEqual([r['verdict'] for r in width.measure([self.strip(.2)], self.line_sets, 280)], ['fine'])
        row = width.measure([self.strip(.3)], self.line_sets, 280)
        self.assertEqual([r['verdict'] for r in row], ['thick'])
        self.assertAlmostEqual(row[0]['ratio'], 1.5, delta=.03)
        self.assertGreater(width.penalty(row), 0)

    def test_rules(self):
        self.assertEqual(rules.look({**helpers.strip(-.1, .1, end=.05), 'open_tip': False}, 280), [])
        self.assertIn('tip is not pointed', rules.look({**helpers.strip(-.1, .1), 'open_tip': False}, 280))
        blunt = helpers.strip(-.1, .1)
        blunt['grid'][-1] = blunt['grid'][-1].mean(0)  # a tip that closes only on the last row
        self.assertIn('tip is blunt like a chisel', rules.look({**blunt, 'open_tip': False}, 280))

    def test_match_and_fit(self):
        hair = np.zeros((1024, 1024), bool)
        hair[196:364, 490:546] = True  # a figure 6px to the right of the strip
        cells = {v: (hair if v == 'front' else np.zeros_like(hair), np.ones_like(hair) if v == 'front' else np.zeros_like(hair)) for v in geometry.views}
        score_of = lambda table: table['front']

        def make_surfaces(name, shift):
            k = np.interp(np.linspace(0, 1, 20), [0, .3, .6, .85, 1], [0, *shift.get('front', {}).get('k', [0, 0, 0]), 0]) / 280
            m = helpers.strip(-.1, .1)
            m['grid'][..., 0] += k[:, None]
            return [m]
        shift, before, after = fit.one_round(make_surfaces, {'strip': [('front', 'k')]}, board(cells), score_of, lambda surfaces: 0, lambda v, n, k: True, {})
        self.assertGreater(after, before + .02)
        self.assertGreater(shift['front']['k'][1], 0)
        shift, _, _ = fit.one_round(make_surfaces, {'strip': [('front', 'k')]}, board(cells), score_of, lambda surfaces: 0, lambda v, n, k: False, {})
        self.assertEqual(shift['front'], {})


class FaceTest(unittest.TestCase):
    def test_press_does_not_change_the_front(self):
        cap = helpers.ball(.5)
        lines = cap.lay(np.stack([np.full(40, .30), np.full(40, -.35), np.linspace(.2, -.05, 40)], 1), -.06)
        table = press.measure([lines], cap)
        self.assertGreater(np.max(table['values']), .04)
        V = np.array([[.3, -.4, .05], [.23, -.3, -.31]])
        W = press.move(V, table)
        np.testing.assert_allclose(W[:, [0, 2]], V[:, [0, 2]])
        self.assertGreater(W[0, 1], V[0, 1] + .03)
        self.assertAlmostEqual(W[1, 1], V[1, 1], places=3)  # the eye stays

    def test_profile(self):
        g = Image.new('RGB', (1024, 1024), (200, 200, 200))
        ImageDraw.Draw(g).rectangle([360, 0, 700, 1023], fill=(240, 200, 180))
        depth = np.full((1024, 1024), np.inf)
        depth[:, 363:] = 0
        values = face.measure({'side': depth}, {'side': g})
        self.assertEqual(values['profile_diff'], 3)


class PicturesTest(unittest.TestCase):
    def test_painted_hair_is_found_by_the_difference_and_not_by_color(self):
        figure = Image.new('RGB', (1024, 1024), (90, 108, 140))
        d = ImageDraw.Draw(figure)
        d.rectangle((300, 600, 700, 1000), fill=(25, 25, 28))  # black clothes
        painted = figure.copy()
        for g, up, low in ((figure, (216, 207, 214), (30, 155, 150)), (painted, (230, 40, 40), (250, 200, 30))):
            d = ImageDraw.Draw(g)
            d.rectangle((400, 150, 620, 400), fill=up)
            d.rectangle((400, 400, 620, 560), fill=low)
        hair, _ = pictures.find_painted({'front': figure}, {'front': painted}, 280)['front']
        self.assertTrue(hair[200:350, 420:600].all() and hair[420:540, 420:600].all())
        self.assertFalse(hair[620:].any() or hair[:, :380].any())

    def test_a_strand_that_falls_over_is_not_measured_by_height(self):
        arch = [[500, 160], [480, 130], [440, 115], [400, 130], [360, 180]]
        surface = {'name': 'a', 'line_names': ['l', 'r'], 'mirror': False, 'open_tip': False, 'joined': [0, 0], 'grid': np.zeros((30, 21, 3))}
        self.assertEqual(width.measure([surface], {'lines': {'front': {'l': arch, 'r': [[x + 8, y + 8] for x, y in arch]}}}, 280), [])

    def test_requested_sheet_unfolds_to_the_same_place(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = {}
            for v in geometry.views:
                g = Image.new('RGB', (1024, 1024), (200, 200, 200))
                ImageDraw.Draw(g).rectangle([500, 268, 524, 292], fill=(200, 30, 30))
                path[v] = os.path.join(d, v + '.png')
                g.save(path[v])
            for name, last in (('tall', 3), ('six', 5)):
                request.gather([path[v] for v in geometry.sheet(name)[1]], os.path.join(d, 'sheet.png'))
                whole = Image.open(os.path.join(d, 'sheet.png'))
                self.assertEqual(pictures.layout(whole), name)
                for i in (2, last):
                    a = np.asarray(pictures.unfold(whole, i, name)).astype(int)
                    y, x = np.nonzero(a[..., 0] - a[..., 1] > 90)
                    self.assertAlmostEqual(x.mean(), 512, delta=1.5)
                    self.assertAlmostEqual(y.mean(), 280, delta=1.5)

    def test_a_lock_on_the_right_side_goes_to_the_right(self):
        support_surfaces = {'scalp': surfaces.RoundSurface(np.full((120, 61), .5)), 'hair': surfaces.RoundSurface(np.full((120, 61), .56))}
        plan = {'groups': [{'name': 'g', 'kind': 'swept', 'locks': [{'name': 'g', 'left': 'a', 'right': 'b'}]}]}
        line = [[470, 250], [460, 300], [450, 340]]
        for v, sign in (('side', 1), ('side-right', -1)):
            P = locks.Builder(plan, {'lines': {v: {'a': line, 'b': line}}}, support_surfaces, 280).edge('a', 'scalp', plan['groups'][0])
            self.assertTrue((P[:, 0] * sign > .2).all())
            np.testing.assert_allclose(geometry.project(P, v, 280)[[0, -1], 0], [470, 450], atol=2)

    def test_support_leaves_out_ears_and_shoulders(self):
        D = support.directions()
        self.assertEqual(D.shape[2], 3)
        t = support.tube_table([[200, 600, 700, 640, 720], [400, 620, 700, 650, 730]], 280)
        self.assertAlmostEqual(t[0, 4], 50 / 280)

    def test_compare_writes_a_file(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            compare.side_by_side([('k', {'front': Image.new('RGB', (1024, 1024))})], os.path.join(d, 'a.jpg'))
            self.assertTrue(os.path.getsize(os.path.join(d, 'a.jpg')))


class PageTest(unittest.TestCase):
    def test_reply_becomes_relations(self):
        old = [{'top': 'p', 'bottom': 'q', 'range': None, 'who': 'person'}, {'top': 'q', 'bottom': 'r', 'range': None, 'who': 'AI'}]
        new = page.merge({'order': [{'top': 'q', 'bottom': 'p', 'range': [400.4, 300], 'words': 'from here'}]}, old)
        self.assertEqual([(r['top'], r['range']) for r in new], [('q', None), ('q', [300, 400])])

    def test_serves_this_computer_only(self):
        received, address = [], []
        row = threading.Thread(target=lambda: page.serve('<b>text</b>', received.append, show=False, notify=lambda *a: address.append(a[1])), daemon=True)
        row.start()
        while not address:
            row.join(.02)
        self.assertIn('127.0.0.1', address[0])
        self.assertIn('text', urllib.request.urlopen(address[0]).read().decode('utf-8'))
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(urllib.request.Request(address[0], b'{}', {'Origin': 'http://example.com'}))
        urllib.request.urlopen(address[0], '{"order": [], "all_done": true}'.encode('utf-8')).read()
        row.join(5)
        self.assertFalse(row.is_alive())
        self.assertEqual(len(received), 1)


if __name__ == '__main__':
    unittest.main()
