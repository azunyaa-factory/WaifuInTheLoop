"""단계 사이를 오가는 자료 파일의 형식. 읽을 때와 쓸 때 모두 검사한다.

형식을 바꾸면 판 번호를 올린다. 판이 다른 파일은 읽지 않고, 무엇을 다시 돌릴지 알려 준다
JSON은 사람과 AI가 읽고 고치는 것, npz는 셈의 결과다
"""
import hashlib
import json
import os
import zipfile

import numpy as np


class 형식어긋남(Exception):
    pass


# 이름: (판, 반드시 있는 칸, 다시 만드는 단계)
형식들 = {
    '그림': (1, ('배율', '보기'), '피규어'),
    '색칠': (1, ('이름', '색', '칸-정면', '칸-옆', '칸-뒤'), '색칠'),
    '점': (1, ('선',), '선'),
    '선': (1, ('선',), '선'),
    '다발': (1, ('덩어리', '윤곽'), '선'),
    '위아래': (1, ('관계',), '의견'),
    '의견': (1, ('흐름', '말'), '의견'),
    '맞춤': (1, ('옮김', '점수'), '맞추기'),
    '검사': (1, ('줄',), '짓기'),
    '상태': (1, ('단계',), '처음'),
    '얼굴': (1, ('바탕',), '얼굴'),
    '얼굴값': (1, ('민머리',), '얼굴'),
    '머리': (1, ('삼각형',), '얼굴'),
    '받침': (1, ('머리', '덩어리'), '얼굴'),
    '리본': (1, ('이름',), '짓기'),
    '면': (1, ('이름',), '짓기'),
}


def _살핀(이름, 자료, 길):
    판, 칸들, 단계 = 형식들[이름]
    온 = str(자료.get('형식', '없음'))
    if 온 != f'{이름}/{판}':
        raise 형식어긋남(f'{길}: 형식이 {온}이다. {이름}/{판}이어야 한다. "{단계}" 단계를 다시 한다')
    빈 = [k for k in 칸들 if k not in 자료]
    if 빈:
        raise 형식어긋남(f'{길}: {", ".join(빈)} 칸이 없다. "{단계}" 단계를 다시 한다')
    return 자료


def 읽기(이름, 길, 없으면=None):
    if not os.path.exists(길):
        if 없으면 is not None:
            return 없으면
        raise 형식어긋남(f'{길}이 없다. "{형식들[이름][2]}" 단계를 먼저 한다')
    try:
        if 길.endswith('.npz'):
            with np.load(길, allow_pickle=False) as d:
                자료 = {k: d[k] for k in d.files}
        else:
            with open(길, encoding='utf-8') as f:
                자료 = json.load(f)
    except (json.JSONDecodeError, zipfile.BadZipFile, ValueError) as e:
        raise 형식어긋남(f'{길}을 읽지 못했다: {e}') from e
    if not isinstance(자료, dict):
        raise 형식어긋남(f'{길}: {{...}} 꼴이어야 한다')
    return _살핀(이름, 자료, 길)


def 쓰기(이름, 길, 자료):
    자료 = {'형식': f'{이름}/{형식들[이름][0]}', **자료}
    _살핀(이름, 자료, 길)
    os.makedirs(os.path.dirname(os.path.abspath(길)), exist_ok=True)
    임시 = 길 + '.쓰는중' + os.path.splitext(길)[1]
    if 길.endswith('.npz'):
        np.savez_compressed(임시, **{k: np.asarray(v) for k, v in 자료.items()})
    else:
        with open(임시, 'w', encoding='utf-8', newline='\n') as f:
            f.write(보기좋게(자료))
    os.replace(임시, 길)                                                  # 쓰다가 멈춰도 앞의 파일이 깨지지 않는다
    return 자료


def 보기좋게(v, 깊=0):
    """목록 한 줄에 하나씩. 사람과 AI가 고치기 쉽게"""
    칸 = '\n' + ' ' * (깊 + 1)
    if isinstance(v, dict) and 깊 < 3 and any(isinstance(w, (dict, list)) for w in v.values()):
        return '{' + ','.join(f'{칸}{json.dumps(str(k), ensure_ascii=False)}: {보기좋게(w, 깊 + 1)}' for k, w in v.items()) + 칸[:-1] + '}'
    if isinstance(v, list) and 깊 < 3 and v and isinstance(v[0], dict):
        return '[' + ','.join(칸 + json.dumps(w, ensure_ascii=False) for w in v) + 칸[:-1] + ']'
    return json.dumps(v, ensure_ascii=False)


def 서명(길):
    """파일의 내용이 바뀌었는지 보는 짧은 표"""
    if not os.path.exists(길):
        return None
    with open(길, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


# 다발 묶음(리본, 면)은 다발마다 꼴이 달라서 이어 붙여 담는다
def 묶어담기(들, 칸들):
    """[{이름, 칸: 배열}] → npz에 담을 것. 칸들은 납작하게 이어 붙이고 꼴을 따로 적는다"""
    나 = {'이름': np.array([d['이름'] for d in 들])}
    나['덧'] = np.array(json.dumps([{k: v for k, v in d.items() if k not in 칸들} for d in 들], ensure_ascii=False))
    for k in 칸들:
        나[k + '_꼴'] = np.array([np.shape(d[k]) for d in 들])
        나[k] = np.concatenate([np.asarray(d[k], float).ravel() for d in 들]) if 들 else np.zeros(0)
    return 나


def 풀어내기(자료, 칸들):
    들 = json.loads(str(자료['덧']))
    for k in 칸들:
        꼴 = 자료[k + '_꼴']
        끝 = np.cumsum(꼴.prod(1))
        for d, a, b, 모 in zip(들, np.r_[0, 끝[:-1]], 끝, 꼴):
            d[k] = 자료[k][a:b].reshape(모)
    return 들
