"""The order of the stages and their gates. state.json alone tells how far we are and what changed and must run again

Each stage stores the signatures of its input files. When a file changes, the work starts again from that stage
A stage does not run until the one before it passes. The person's ok counts only when their own words are recorded
A test folder (new --test) goes on without the person's ok, but it never becomes final
"""
import os
import time

from . import formats


class Blocked(Exception):
    """Cannot go on yet. The message says what to do"""


class Gate:
    def __init__(self, folder, stage_list):
        """stage_list: [(name, [input files], needs the person's ok)]"""
        self.folder, self.stage_list = folder, stage_list
        self.path = os.path.join(folder, 'state.json')
        self.state = formats.read('state', self.path, {'stages': {}, 'test': False})

    def _signatures(self, name):
        return {p: formats.signature(os.path.join(self.folder, p)) for p in next(d[1] for d in self.stage_list if d[0] == name)}

    def status_of(self, name):
        """'done', 'redo' (an input changed), 'failed' (ran but did not pass), 'waiting for ok' or 'not yet'"""
        r = self.state['stages'].get(name)
        if not r:
            return 'not yet'
        if r['signature'] != self._signatures(name) or r.get('stale'):
            return 'redo'
        if not r['passed']:
            return 'failed'
        needs_ok = next(d[2] for d in self.stage_list if d[0] == name)
        if needs_ok and not r.get('ok') and not self.state.get('test'):
            return 'waiting for ok'
        return 'done'

    def current(self):
        for name, *_ in self.stage_list:
            status = self.status_of(name)
            if status != 'done':
                return name, status
        return None, 'done'

    def check_before(self, name):
        for n, *_ in self.stage_list:
            if n == name:
                return
            status = self.status_of(n)
            if status != 'done':
                raise Blocked(f'"{name}" cannot run yet. "{n}" before it is: {status}')

    def record(self, name, passed, notes=(), **values):
        old = self.state['stages'].get(name, {})
        r = {'signature': self._signatures(name), 'passed': bool(passed), 'when': time.strftime('%Y-%m-%d %H:%M'), 'words': list(notes), **values}
        if old.get('ok') and old.get('signature') == r['signature']:
            r['ok'] = old['ok']
        self.state['stages'][name] = r
        sequence = [d[0] for d in self.stage_list]
        for n in sequence[sequence.index(name) + 1:]:  # once an earlier stage runs again, the later ones are out of date
            if n in self.state['stages']:
                self.state['stages'][n]['stale'] = True
        self.state = formats.write('state', self.path, {k: v for k, v in self.state.items() if k != 'format'})

    def ok(self, name, notes):
        if not next((d[2] for d in self.stage_list if d[0] == name), False):
            raise Blocked(f'"{name}" does not need the person\'s ok')
        if not notes.strip():
            raise Blocked("Write down exactly what the person said. If they said nothing, do not record an ok")
        if self.status_of(name) != 'waiting for ok' and not (self.state.get('test') and self.status_of(name) == 'done'):
            raise Blocked(f'"{name}" is: {self.status_of(name)}. Run it first and show it to the person')
        self.state['stages'][name]['ok'] = notes
        self.state = formats.write('state', self.path, {k: v for k, v in self.state.items() if k != 'format'})
