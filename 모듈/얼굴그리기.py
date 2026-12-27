"""눈, 눈썹, 입을 피규어 그림의 자리 그대로 그린다. Blender 없이 돈다. 얼굴.json에 "그린얼굴"이 있을 때만 쓴다.

점은 그림/눈금-얼굴.jpg의 눈금으로 읽은 [x, y]다. 그림의 오른쪽 눈만 적으면 반대쪽은 거울로 옮긴다
"그린얼굴": {
  "흰자": [[x, y], ...]          둘레를 한 바퀴. 점 사이는 부드럽게 잇고, 끝에 1을 붙인 [x, y, 1]은 뾰족하게 꺾는다
  "흰자그늘": [[x, y], ...]      속눈썹 밑에 지는 그늘의 둘레
  "속눈썹": [[x, y], ...]        위 속눈썹 덩어리의 둘레
  "선": [{"점": [[x, y, 폭], ...], "색": "r,g,b"}, ...]      중심선과 폭. 눈썹, 쌍꺼풀, 아래 속눈썹, 입꼬리
  "동자": {"둘레": [x, y, 가로반, 세로반], "테": 두께, "칠": [[x, y, 가로반, 세로반, "r,g,b"], ...], "빛": [[x, y, 가로반, 세로반], ...]}
        칠 = 차례로 덧칠하는 동그라미. 첫 줄이 바탕이다. 색 뒤에 숫자를 붙이면 그만큼(px) 번진다. 빛 = 흰 점. 길쭉하면 동그라미 대신 중심선과 폭 [[x, y, 폭], ...]으로 적는다. 두 눈의 같은 쪽에 찍는다
  "깊이": [[x, px], ...]         눈 둘레의 살을 뒤로 미는 길이. 옆과 45도에서 눈이 피규어보다 앞에 있으면 쓴다. 양끝은 0으로 둔다
  "입깊이": [[x, px], ...]       입꼬리를 뒤로 미는 길이. 옆에서 입선이 짧게 보이면 쓴다
  "색": {"흰자": .., "그늘": .., "속눈썹": .., "테": ..}
  "속눈썹색": [[x, "r,g,b"], ...]   속눈썹의 색이 자리마다 다를 때. 사이는 부드럽게 잇는다
흰자와 흰자그늘의 윗선은 속눈썹 한가운데까지 올려 넣는다. 속눈썹 밑선에 맞추면 사이로 살색 틈이 보인다
}
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

반너비, 위, 아래 = .42, -.04, -.76                                          # 그림이 덮는 자리(머리 폭 = 1). 블렌더안/얼굴맞추기.py와 같은 값
곱 = 2400 / (2 * 반너비)                                                   # 머리 폭 1이 몇 px인가
색 = lambda t: tuple(int(float(v)) for v in t.split(','))


def 잇기(P, 닫힘):
    """점을 지나는 부드러운 선. 셋째 값이 1인 점에서는 꺾는다"""
    P = [(np.array(p[:2], float), len(p) > 2 and p[2] == 1) for p in P]
    n, 나 = len(P), []
    for i in range(n if 닫힘 else n - 1):
        (b, 꺾b), (c, 꺾c) = P[i], P[(i + 1) % n]
        a = b if 꺾b or (not 닫힘 and i == 0) else P[i - 1][0]
        d = c if 꺾c or (not 닫힘 and i == n - 2) else P[(i + 2) % n][0]
        t = np.linspace(0, 1, 12, endpoint=False)[:, None]
        L = np.linalg.norm(c - b)
        길 = lambda v, 곁: v * L / max(np.linalg.norm(v), 1e-6) if 곁 else c - b      # 점 사이가 고르지 않아도 꼬이지 않게 길이를 맞춘다
        m0, m1 = 길(c - a, a is not b), 길(d - b, d is not c)
        나.append((2 * t ** 3 - 3 * t ** 2 + 1) * b + (t ** 3 - 2 * t ** 2 + t) * m0 + (3 * t ** 2 - 2 * t ** 3) * c + (t ** 3 - t ** 2) * m1)
    return np.concatenate(나 + ([] if 닫힘 else [P[-1][0][None]]))


def 그리기(그, 배율, 길):
    W, H = round(2 * 반너비 * 곱), round((위 - 아래) * 곱)
    판 = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    비 = 곱 / 배율

    def 자리(P, s):
        P = np.asarray(P, float)
        return np.c_[(s * (P[:, 0] - 512) / 배율 + 반너비) * 곱, (위 - (1 - P[:, 1] / 배율)) * 곱]

    def 칠(가면, c):
        판.paste(Image.new('RGBA', 판.size, (*c, 255)), (0, 0), 가면)

    def 가면(그릴):
        m = Image.new('L', (W, H), 0)
        그릴(ImageDraw.Draw(m))
        return m
    면 = lambda P, s: 가면(lambda D: D.polygon([tuple(p) for p in 자리(잇기(P, True), s)], fill=255))

    def 줄(P, s, 옮=0.):
        Q = 잇기([p[:2] for p in P], False)
        폭 = np.interp(np.linspace(0, len(P) - 1, len(Q)), range(len(P)), [p[2] for p in P]) * 비 / 2
        Z = 자리(Q, s) + [옮, 0]
        n = np.gradient(Z, axis=0)
        n = np.c_[-n[:, 1], n[:, 0]] / np.maximum(np.linalg.norm(n, axis=1), 1e-6)[:, None] * 폭[:, None]
        def 그릴(D):
            D.polygon([tuple(p) for p in np.r_[Z + n, (Z - n)[::-1]]], fill=255)
            for p, r in ((Z[0], 폭[0]), (Z[-1], 폭[-1])):
                D.ellipse([*(p - r), *(p + r)], fill=255)
        return 가면(그릴)

    def 알(v, s, 줄임=0., 옮=0.):
        (x, y), (a, b) = 자리([v[:2]], s)[0] + [옮, 0], ((v[2] - 줄임) * 비, (v[3] - 줄임) * 비)
        return 가면(lambda D: D.ellipse([x - a, y - b, x + a, y + b], fill=255))
    겹 = lambda a, b: Image.fromarray(np.minimum(np.asarray(a), np.asarray(b)))
    c, 동 = {k: 색(v) for k, v in 그['색'].items()}, 그['동자']
    for s in (1, -1):
        흰 = 면(그['흰자'], s)
        칠(흰, c['흰자'])
        칠(겹(흰, 면(그['흰자그늘'], s)), c['그늘'])
        칠(겹(흰, 알(동['둘레'], s)), c['테'])
        속 = 겹(흰, 알(동['둘레'], s, 동['테']))
        for v in 동['칠']:
            칠(겹(속, 알(v, s).filter(ImageFilter.GaussianBlur((v[5] if len(v) > 5 else .35) * 비))), 색(v[4]))
        옮 = 0 if s > 0 else 2 * (512 - 동['둘레'][0]) * 비                  # 빛은 거울로 옮기지 않는다
        for P in 동['빛']:
            칠(줄(P, 1, 옮) if isinstance(P[0], list) else 알(P, 1, 옮=옮), (255, 255, 255))
        if 그.get('속눈썹색'):
            x들, 색들 = zip(*[(x, 색(v)) for x, v in 그['속눈썹색']])
            px = 512 + s * (np.arange(W) / 곱 - 반너비) * 배율
            줄색 = np.stack([np.interp(px, x들, [v[k] for v in 색들]) for k in range(3)] + [np.full(W, 255.)], -1)
            판.paste(Image.fromarray(np.broadcast_to(줄색, (H, W, 4)).round().astype(np.uint8), 'RGBA'), (0, 0), 면(그['속눈썹'], s))
        else:
            칠(면(그['속눈썹'], s), c['속눈썹'])
        for v in 그['선']:
            칠(줄(v['점'], s), 색(v['색']))
    판.convert('RGBa').resize((W // 2, H // 2), Image.BOX).convert('RGBA').save(길)
