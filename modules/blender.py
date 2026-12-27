"""The only way Blender is called. bpy appears only in in_blender/, and work is handed over as one JSON file

run_job('extract', {...})  → runs in_blender/extract.py inside Blender
Only one Blender runs at a time. If another is open, it waits for it to finish and never closes someone else's
"""
import glob
import json
import os
import re
import subprocess
import tempfile
import time

code_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'in_blender')


class Stopped(Exception):
    pass


def blender_path():
    version_of = lambda p: [int(n) for n in re.findall(r'Blender (\d+)\.(\d+)', p)[-1]]
    installed = [p for p in glob.glob(r'C:\Program Files\Blender Foundation\Blender *\blender.exe') if re.search(r'Blender \d+\.\d+', p)]
    path = os.environ.get('BLENDER') or (max(installed, key=version_of) if installed else None)
    if not path:
        raise Stopped('Blender not found. Set the environment variable BLENDER to the path of blender.exe')
    return path


def _is_running():
    if os.name != 'nt':
        return False
    return b'blender.exe' in subprocess.run(['tasklist', '/FI', 'IMAGENAME eq blender.exe', '/NH'], capture_output=True).stdout.lower()


def wait_turn(seconds=900):
    first, told = time.time(), False
    while _is_running():
        if not told:
            print('waiting for another Blender to finish', flush=True)
            told = True
        if time.time() - first > seconds:
            raise Stopped('Another Blender has been open for more than 15 minutes. Ask the person to close it')
        time.sleep(2)


def run_job(job, params, seconds=600):
    with tempfile.TemporaryDirectory() as tmp:
        job_path = os.path.join(tmp, 'job.json')
        with open(job_path, 'w', encoding='utf-8') as f:
            json.dump(params, f, ensure_ascii=False)
        wait_turn()
        p = subprocess.run([blender_path(), '-b', '--factory-startup', '--python-exit-code', '1', '-P', os.path.join(code_dir, job + '.py'), '--', job_path],
                           env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=seconds)
    notes = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith('##') or 'Error' in l and 'Not freed' not in l or l.startswith('  File')]
    if p.returncode:
        raise Stopped(f'Blender stopped in "{job}"\n' + '\n'.join(notes[-12:]))
    return [l[2:].strip() for l in notes if l.startswith('##')]
