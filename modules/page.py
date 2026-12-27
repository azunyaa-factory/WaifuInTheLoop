"""The page where the person clicks to show us. It takes which lock is on top, where it tucks under and which way lines flow. Runs without Blender

data(...)    makes the clickable data: a picture for each view, which lock each cell belongs to, who is on top in each overlapping pair
serve(...)   opens it at an address only this computer can see (127.0.0.1) and returns the reply when the person presses the done button
merge(...)   turns the order in the reply into relations for order.json. New words replace the person's old ones about the same pair
"""
import base64
import http.server
import io
import json
import os
import threading
import webbrowser

import numpy as np
from PIL import Image

template = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'templates', 'page.html')


def _data_url(g, kind='JPEG'):
    b = io.BytesIO()
    g.save(b, kind, **({'quality': 90} if kind == 'JPEG' else {}))
    return f'data:image/{kind.lower()};base64,' + base64.b64encode(b.getvalue()).decode()


def data(name, surfaces, owners, built_pics, figure, current_pairs, flipped_pairs, all_relations):
    """owners: {view: index into surfaces for each cell (-1 is none)}. built_pics, figure: {view: PIL picture 1024}"""
    out = {'name': name, 'locks': [{'name': m['name'], 'kind': m['kind']} for m in surfaces], 'views': {}, 'now': current_pairs, 'flipped': flipped_pairs, 'relations': all_relations}
    for v, owner in owners.items():
        k = (owner + 1).astype(np.uint8)
        out['views'][v] = {'built': _data_url(built_pics[v]), 'figure': _data_url(figure[v]), 'cells': _data_url(Image.fromarray(k), 'PNG'), 'side_px': int(k.shape[0])}
    return out


def page_html(data):
    with open(template, encoding='utf-8') as f:
        return f.read().replace('/*DATA*/null', json.dumps(data, ensure_ascii=False).replace('</', '<\\/'))


def serve(text, record, port=0, show=True, notify=print):
    """record(reply) is called on every save. Returns the last reply once the person presses done"""
    end, last = threading.Event(), {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, body, kind):
            self.send_response(200)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(text.encode('utf-8'), 'text/html')

        def do_POST(self):
            if self.headers.get('Origin') not in (None, f'http://127.0.0.1:{server.server_address[1]}'):  # refuse anything sent from another page
                self.send_error(403)
                return
            d = json.loads(self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 5_000_000)).decode('utf-8'))
            last.clear()
            last.update(d)
            record(d)
            self._send(b'{"ok":true}', 'application/json')
            if d.get('all_done'):
                end.set()

        def log_message(self, *notes):
            pass
    server = http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f'http://127.0.0.1:{server.server_address[1]}/'
    notify('page:', address)
    if show:
        webbrowser.open(address)
    end.wait()
    server.shutdown()
    server.server_close()
    return last


def merge(feedback, all_relations):
    new = []
    for r in feedback.get('order', []):
        span = r.get('range')
        new.append({'top': r['top'], 'bottom': r['bottom'], 'range': [int(min(span)), int(max(span))] if span else None, 'view': None, 'who': 'person', 'words': r.get('words', '')})

    def overlap(a, b):
        p, q = a.get('range') or [0, 9999], b.get('range') or [0, 9999]
        return min(p[1], q[1]) - max(p[0], q[0]) > 0
    rest = [r for r in all_relations if not (r.get('who') == 'person' and any({n['top'], n['bottom']} == {r['top'], r['bottom']} and overlap(n, r) for n in new))]
    return rest + new
