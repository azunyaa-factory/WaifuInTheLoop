"""Contracts between modules: they never call each other, bpy appears only in in_blender, data formats are checked"""
import ast
import glob
import os
import tempfile
import unittest

import numpy as np

from common import stages, formats

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def imported(p):
    with open(p, encoding='utf-8') as f:
        text = f.read()
    for n in ast.walk(ast.parse(text)):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            yield ('.' * n.level) + (n.module or '')


class ContractsTest(unittest.TestCase):
    def test_modules_never_call_each_other(self):
        names = {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(root, 'modules', '*.py'))}
        for p in glob.glob(os.path.join(root, 'modules', '*.py')) + glob.glob(os.path.join(root, 'common', '*.py')):
            for n in imported(p):
                self.assertNotEqual(n.split('.')[0], 'modules', p)
                if os.sep + 'modules' + os.sep in p:
                    self.assertFalse(n.startswith('.') or n in names, f'{p}: {n}')

    def test_bpy_only_in_blender_folder(self):
        for p in glob.glob(os.path.join(root, '**', '*.py'), recursive=True):
            present = any(n.split('.')[0] in ('bpy', 'mathutils', 'bmesh') for n in imported(p))
            self.assertFalse(present and os.sep + 'in_blender' + os.sep not in p, p)

    def test_formats(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'order.json')
            formats.write('order', p, {'relations': []})
            self.assertEqual(formats.read('order', p)['relations'], [])
            with open(p, 'w', encoding='utf-8') as f:
                f.write('{"format": "order/0", "relations": []}')
            with self.assertRaisesRegex(formats.FormatError, 'feedback'):
                formats.read('order', p)
            with self.assertRaises(formats.FormatError):
                formats.write('order', p, {})

    def test_pack_ragged(self):
        items = [{'name': 'k', 'grid': np.random.rand(4, 3, 3), 'x': 1}, {'name': 'n', 'grid': np.random.rand(7, 5, 3), 'x': 2}]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'surfaces.npz')
            formats.write('surfaces', p, formats.pack_ragged(items, ['grid']))
            out = formats.unpack_ragged(formats.read('surfaces', p), ['grid'])
        self.assertEqual([m['x'] for m in out], [1, 2])
        np.testing.assert_allclose(out[1]['grid'], items[1]['grid'])

    def test_gate(self):
        with tempfile.TemporaryDirectory() as d:
            def put(t):
                with open(os.path.join(d, 'a.json'), 'w') as f:
                    f.write(t)
            put('1')
            fresh = lambda: stages.Gate(d, [('one', ['a.json'], True), ('two', [], False)])
            gate = fresh()
            with self.assertRaises(stages.Blocked):
                gate.check_before('two')
            with self.assertRaises(stages.Blocked):
                gate.ok('one', 'fine by me')  # an ok cannot be recorded before the stage has run
            gate.record('one', True)
            self.assertEqual(gate.current(), ('one', 'waiting for ok'))
            with self.assertRaises(stages.Blocked):
                gate.check_before('two')
            with self.assertRaises(stages.Blocked):
                gate.ok('one', ' ')
            gate.ok('one', 'fine by me')
            fresh().check_before('two')
            put('2')  # when an input changes, the stage must run again and the ok is gone
            self.assertEqual(fresh().status_of('one'), 'redo')
            gate = fresh()
            gate.record('one', True)
            self.assertEqual(gate.status_of('one'), 'waiting for ok')

    def test_redoing_a_stage_makes_later_ones_stale(self):
        with tempfile.TemporaryDirectory() as d:
            gate = stages.Gate(d, [('one', [], False), ('two', [], False)])
            gate.record('one', True)
            gate.record('two', True)
            self.assertEqual(gate.current()[0], None)
            gate.record('one', True)
            self.assertEqual(gate.current(), ('two', 'redo'))

if __name__ == '__main__':
    unittest.main()
