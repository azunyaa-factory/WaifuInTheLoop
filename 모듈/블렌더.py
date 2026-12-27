"""Blender를 부르는 단 하나의 문. bpy는 블렌더안/에만 있고, 일은 JSON 파일 하나로 건넨다

시키기('꺼내기', {...})  → 블렌더안/꺼내기.py를 Blender 안에서 돌린다
Blender는 한 번에 하나만 띄운다. 다른 Blender가 떠 있으면 끝날 때까지 기다리고, 남의 것은 끄지 않는다
"""
import glob
import json
import os
import re
import subprocess
import tempfile
import time

안 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '블렌더안')


class 멈춤(Exception):
    pass


def 자리():
    판 = lambda p: [int(n) for n in re.findall(r'Blender (\d+)\.(\d+)', p)[-1]]
    찾 = [p for p in glob.glob(r'C:\Program Files\Blender Foundation\Blender *\blender.exe') if re.search(r'Blender \d+\.\d+', p)]
    길 = os.environ.get('BLENDER') or (max(찾, key=판) if 찾 else None)
    if not 길:
        raise 멈춤('Blender를 찾지 못했다. 환경 변수 BLENDER에 blender.exe의 자리를 적는다')
    return 길


def _떠있나():
    if os.name != 'nt':
        return False
    return b'blender.exe' in subprocess.run(['tasklist', '/FI', 'IMAGENAME eq blender.exe', '/NH'], capture_output=True).stdout.lower()


def 기다리기(초=900):
    처음, 말함 = time.time(), False
    while _떠있나():
        if not 말함:
            print('다른 Blender가 끝나기를 기다린다', flush=True)
            말함 = True
        if time.time() - 처음 > 초:
            raise 멈춤('다른 Blender가 15분 넘게 떠 있다. 유저에게 닫아 달라고 한다')
        time.sleep(2)


def 시키기(일, 값, 초=600):
    with tempfile.TemporaryDirectory() as 임:
        쪽 = os.path.join(임, '일.json')
        with open(쪽, 'w', encoding='utf-8') as f:
            json.dump(값, f, ensure_ascii=False)
        기다리기()
        p = subprocess.run([자리(), '-b', '--factory-startup', '--python-exit-code', '1', '-P', os.path.join(안, 일 + '.py'), '--', 쪽],
                           env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=초)
    말 = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith('##') or 'Error' in l and 'Not freed' not in l or l.startswith('  File')]
    if p.returncode:
        raise 멈춤(f'Blender의 "{일}"이 멈췄다\n' + '\n'.join(말[-12:]))
    return [l[2:].strip() for l in 말 if l.startswith('##')]
