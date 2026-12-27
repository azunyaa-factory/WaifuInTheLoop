"""유저가 눌러서 알려 주는 화면. 누가 위에 있고 어디서 밑으로 파고드는지, 선이 어디로 흐르는지를 받는다. Blender 없이 돈다

자료(...)      누를 수 있는 자료를 만든다: 보기마다 그림, 칸마다 어느 다발인지, 겹친 짝마다 누가 위인지
열기(...)      이 컴퓨터에서만 보이는 주소(127.0.0.1)로 띄우고, 유저가 "다 했어요"를 누르면 의견을 돌려준다
합치기(...)    의견의 위아래를 위아래.json의 관계로 바꾼다. 같은 짝의 옛 유저 말은 새 말로 바뀐다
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

틀 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '틀', '화면.html')


def _그림(g, 꼴='JPEG'):
    b = io.BytesIO()
    g.save(b, 꼴, **({'quality': 90} if 꼴 == 'JPEG' else {}))
    return f'data:image/{꼴.lower()};base64,' + base64.b64encode(b.getvalue()).decode()


def 자료(이름, 면들, 누구들, 지은그림, 피규어, 지금들, 뒤집힘, 관계들):
    """누구들: {보기: 칸마다 면들의 몇째인지(-1은 없음)}. 지은그림, 피규어: {보기: PIL 그림 1024}"""
    나 = {'이름': 이름, '다발': [{'이름': m['이름'], '무리': m['무리']} for m in 면들], '보기': {}, '지금': 지금들, '뒤집힘': 뒤집힘, '관계': 관계들}
    for v, 누 in 누구들.items():
        k = (누 + 1).astype(np.uint8)
        나['보기'][v] = {'지은': _그림(지은그림[v]), '피규어': _그림(피규어[v]), '칸': _그림(Image.fromarray(k), 'PNG'), '변': int(k.shape[0])}
    return 나


def 쪽(자료):
    with open(틀, encoding='utf-8') as f:
        return f.read().replace('/*자료*/null', json.dumps(자료, ensure_ascii=False).replace('</', '<\\/'))


def 열기(글, 적기, 문=0, 띄우기=True, 알림=print):
    """적기(의견)는 저장할 때마다 불린다. 유저가 다 했다고 누르면 마지막 의견을 돌려준다"""
    끝, 마지막 = threading.Event(), {}

    class 답(http.server.BaseHTTPRequestHandler):
        def _보내기(자, 몸, 꼴):
            자.send_response(200)
            자.send_header('Content-Type', 꼴 + '; charset=utf-8')
            자.send_header('Content-Length', str(len(몸)))
            자.end_headers()
            자.wfile.write(몸)

        def do_GET(자):
            자._보내기(글.encode('utf-8'), 'text/html')

        def do_POST(자):
            if 자.headers.get('Origin') not in (None, f'http://127.0.0.1:{서.server_address[1]}'):      # 다른 쪽에서 보낸 것은 받지 않는다
                자.send_error(403)
                return
            d = json.loads(자.rfile.read(min(int(자.headers.get('Content-Length', 0)), 5_000_000)).decode('utf-8'))
            마지막.clear()
            마지막.update(d)
            적기(d)
            자._보내기(b'{"ok":true}', 'application/json')
            if d.get('다했음'):
                끝.set()

        def log_message(자, *말):
            pass
    서 = http.server.ThreadingHTTPServer(('127.0.0.1', 문), 답)
    threading.Thread(target=서.serve_forever, daemon=True).start()
    주소 = f'http://127.0.0.1:{서.server_address[1]}/'
    알림('화면:', 주소)
    if 띄우기:
        webbrowser.open(주소)
    끝.wait()
    서.shutdown()
    서.server_close()
    return 마지막


def 합치기(의견, 관계들):
    새 = []
    for r in 의견.get('위아래', []):
        구 = r.get('구간')
        새.append({'위': r['위'], '아래': r['아래'], '구간': [int(min(구)), int(max(구))] if 구 else None, '보기': None, '누가': '유저', '말': r.get('말', '')})

    def 겹(a, b):
        p, q = a.get('구간') or [0, 9999], b.get('구간') or [0, 9999]
        return min(p[1], q[1]) - max(p[0], q[0]) > 0
    남 = [r for r in 관계들 if not (r.get('누가') == '유저' and any({n['위'], n['아래']} == {r['위'], r['아래']} and 겹(n, r) for n in 새))]
    return 남 + 새
