"""Formats of the data files that pass between stages. Checked on reading and on writing.

Raise the version when a format changes. A file with another version is not read, and the message says what to run again
JSON is for people and AI to read and edit, npz holds computed results
"""
import hashlib
import json
import os
import zipfile

import numpy as np


class FormatError(Exception):
    pass


# name: (version, required fields, stage that makes it again)
format_table = {
    'pictures': (1, ('scale', 'views'), 'figure'),
    'colormap': (1, ('name', 'color', 'cells-front', 'cells-side', 'cells-back'), 'colormap'),
    'points': (1, ('lines',), 'lines'),
    'lines': (1, ('lines',), 'lines'),
    'locks': (1, ('groups', 'outline'), 'lines'),
    'order': (1, ('relations',), 'feedback'),
    'feedback': (1, ('flows', 'words'), 'feedback'),
    'fit': (1, ('shifts', 'score'), 'fit'),
    'check': (1, ('rows',), 'build'),
    'state': (1, ('stages',), 'new'),
    'face': (1, ('base',), 'face'),
    'face_values': (1, ('bald',), 'face'),
    'head': (1, ('triangles',), 'face'),
    'support': (1, ('scalp', 'hair'), 'face'),
    'ribbon': (1, ('name',), 'build'),
    'surfaces': (1, ('name',), 'build'),
}


def _checked(name, data, path):
    version, fields, stage = format_table[name]
    got = str(data.get('format', 'none'))
    if got != f'{name}/{version}':
        raise FormatError(f'{path}: the format is {got} but should be {name}/{version}. Run "{stage}" again')
    missing = [k for k in fields if k not in data]
    if missing:
        raise FormatError(f'{path}: missing {", ".join(missing)}. Run "{stage}" again')
    return data


def read(name, path, default=None):
    if not os.path.exists(path):
        if default is not None:
            return default
        raise FormatError(f'{path} does not exist. Run "{format_table[name][2]}" first')
    try:
        if path.endswith('.npz'):
            with np.load(path, allow_pickle=False) as d:
                data = {k: d[k] for k in d.files}
        else:
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
    except (json.JSONDecodeError, zipfile.BadZipFile, ValueError) as e:
        raise FormatError(f'cannot read {path}: {e}') from e
    if not isinstance(data, dict):
        raise FormatError(f'{path}: must look like {{...}}')
    return _checked(name, data, path)


def write(name, path, data):
    data = {'format': f'{name}/{format_table[name][0]}', **data}
    _checked(name, data, path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp_path = path + '.writing' + os.path.splitext(path)[1]
    if path.endswith('.npz'):
        np.savez_compressed(temp_path, **{k: np.asarray(v) for k, v in data.items()})
    else:
        with open(temp_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(pretty(data))
    os.replace(temp_path, path)  # if writing is interrupted, the old file stays intact
    return data


def pretty(v, depth=0):
    """One list item per line, so that people and AI can edit it easily"""
    pad = '\n' + ' ' * (depth + 1)
    if isinstance(v, dict) and depth < 3 and any(isinstance(w, (dict, list)) for w in v.values()):
        return '{' + ','.join(f'{pad}{json.dumps(str(k), ensure_ascii=False)}: {pretty(w, depth + 1)}' for k, w in v.items()) + pad[:-1] + '}'
    if isinstance(v, list) and depth < 3 and v and isinstance(v[0], dict):
        return '[' + ','.join(pad + json.dumps(w, ensure_ascii=False) for w in v) + pad[:-1] + ']'
    return json.dumps(v, ensure_ascii=False)


def signature(path):
    """A short mark that shows whether the contents of a file changed"""
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


# locks (ribbons, surfaces) all have different shapes, so they are stored end to end
def pack_ragged(items, fields):
    """[{name, field: array}] → what goes into the npz. Fields are flattened end to end and their shapes are kept separately"""
    out = {'name': np.array([d['name'] for d in items])}
    out['meta'] = np.array(json.dumps([{k: v for k, v in d.items() if k not in fields} for d in items], ensure_ascii=False))
    for k in fields:
        out[k + '_shape'] = np.array([np.shape(d[k]) for d in items])
        out[k] = np.concatenate([np.asarray(d[k], float).ravel() for d in items]) if items else np.zeros(0)
    return out


def unpack_ragged(data, fields):
    items = json.loads(str(data['meta']))
    for k in fields:
        shapes = data[k + '_shape']
        end = np.cumsum(shapes.prod(1))
        for d, a, b, shape_i in zip(items, np.r_[0, end[:-1]], end, shapes):
            d[k] = data[k][a:b].reshape(shape_i)
    return items
