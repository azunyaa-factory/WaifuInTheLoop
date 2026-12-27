"""다발마다 다른 색으로 칠한 그림을 읽는다. 다발을 어디서 나눌지의 근거다. Blender 없이 돈다

받는 것: 피규어와 같은 2×2 배치로 칠한 그림을 보기마다 펴 놓은 것
내는 것: 색칠.npz {"칸-보기": 칸마다 몇째 조각인지(0은 없음), "이름": 조각마다의 보기, "색": 조각마다의 색}
경계(...)  조각과 조각이 만나는 줄. 선 뽑기가 골과 함께 따라간다
견주기(...) 지은 다발마다, 보이는 칸이 한 조각 안에 얼마나 들어 있는지. 낮으면 다발의 경계가 색칠과 어긋난 것이다
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd


def 조각내기(그림, 적어도=90, 비슷=26):
    """가장 흔한 색부터 하나씩 떼어 낸다. 검은 선 밑은 가장 가까운 조각에 준다"""
    A = np.asarray(그림.convert('RGB'), float)
    큰, 작 = A.max(2), A.min(2)
    남 = (큰 - 작 > 42) & (큰 > 80)
    표, n = np.zeros(남.shape, int), 0
    칸 = (A // 16).astype(int) @ [256, 16, 1]
    for _ in range(80):
        몇 = np.bincount(칸[남], minlength=4096)
        if 몇.max() < 40:
            break
        가 = 남 & (np.abs(A - np.median(A[남 & (칸 == 몇.argmax())], 0)).max(2) < 비슷)
        남 &= ~가
        L, m = nd.label(가)
        넓 = np.bincount(L.ravel(), minlength=m + 1)
        넓[0] = 0
        새 = np.zeros(m + 1, int)
        큰것 = np.nonzero(넓 >= 적어도)[0]
        새[큰것] = np.arange(n + 1, n + 1 + len(큰것))
        표, n = np.where(가, 새[L], 표), n + len(큰것)
    뿌 = list(range(n + 1))                                                 # 맞닿은 데의 색이 이어지면(물 번지듯 바뀐 색) 한 조각이다

    def 뿌리(k):
        while 뿌[k] != k:
            k = 뿌[k]
        return k
    for 축 in (0, 1):
        a, b = (np.moveaxis(표, 축, 0)[s] for s in (np.s_[:-3], np.s_[3:]))
        x, y = (np.moveaxis(A, 축, 0)[s] for s in (np.s_[:-3], np.s_[3:]))
        m = (a != b) & (a > 0) & (b > 0)
        짝, 몇째, 수 = np.unique(np.stack([a[m], b[m]], 1), axis=0, return_inverse=True, return_counts=True)
        차 = np.abs(x[m] - y[m]).max(1)
        for i, (p, q) in enumerate(짝):
            if 수[i] >= 8 and np.median(차[몇째.ravel() == i]) < 34:
                뿌[뿌리(p)] = 뿌리(q)
    표 = np.array([뿌리(k) for k in range(n + 1)])[표]
    거, (y, x) = nd.distance_transform_edt(표 == 0, return_indices=True)
    속 = nd.binary_fill_holes(nd.binary_closing(표 > 0, iterations=3)) & (거 < 9)
    표 = np.where(속, 표[y, x], 표)
    남은, 새 = np.unique(표, return_inverse=True)
    새 = 새.reshape(표.shape) + (0 if 남은[0] == 0 else 1)
    return 새, [np.median(A[새 == k], 0) for k in range(1, 새.max() + 1)]


def 읽기(그림들):
    나, 이름, 색들 = {}, [], []
    for v, g in 그림들.items():
        L, 색 = 조각내기(g)
        나['칸-' + v] = np.where(L > 0, L + len(이름), 0).astype(np.int32)
        이름 += [v] * len(색)
        색들 += 색
    return {**나, '이름': np.array(이름), '색': np.array(색들, float).reshape(-1, 3)}


def 경계(자료, v):
    """조각의 경계를 0~1로. 가운데가 1이고 2px 옆에서 절반이 된다"""
    L = 자료['칸-' + v]
    줄 = np.zeros(L.shape, bool)
    줄[:, 1:] |= L[:, 1:] != L[:, :-1]
    줄[1:] |= L[1:] != L[:-1]
    거 = nd.distance_transform_edt(~줄)
    return np.exp(-.5 * (거 / 1.7) ** 2)


def 자리(자료, 털들, 폭=12):
    """{보기: (조각 수, 피규어의 머리카락과 가장 잘 겹치려면 옮겨야 하는 px)}"""
    나 = {}
    for v, 털 in 털들.items():
        L = 자료['칸-' + v] > 0
        a, b = 털[::2, ::2], L[::2, ::2]
        _, 먼 = max(((a & np.roll(b, (y, x), (0, 1))).sum(), (abs(x) + abs(y)) * -2) for y in range(-폭 // 2, 폭 // 2 + 1) for x in range(-폭 // 2, 폭 // 2 + 1))
        나[v] = int((자료['이름'] == v).sum()), -int(먼)
    return 나


def 견주기(자료, 누구들, 이름들, 적어도=.35):
    """누구들: {보기: 칸마다 몇째 다발인지}. 다발마다 가장 많이 든 조각의 몫. 이웃 조각을 둘 넘게 넘나들면 낮아진다"""
    줄 = []
    for v, 누 in 누구들.items():
        L = 자료['칸-' + v]
        걸 = L.shape[0] // 누.shape[0]
        L = L[걸 // 2::걸, 걸 // 2::걸]
        for i, n in enumerate(이름들):
            c = L[누 == i]
            if c.size < 60:
                continue
            c = c[c > 0]
            if c.size < 60:
                continue
            몇 = np.bincount(c)
            k = int(몇.argmax())
            줄.append({'이름': n, '보기': v, '몫': round(float(몇[k] / c.size), 2), '조각': k, '칸': int(c.size)})
    return 줄


def 그리기(자료, 그림들, v, 칸, 길, 배=4):
    """피규어 위에 색칠의 경계를 겹친다. 점을 찍을 때 눈금과 함께 본다"""
    x0, y0, x1, y1 = 칸
    A = np.asarray(그림들[v].convert('RGB'), float) * .75 + 64
    L = 자료['칸-' + v]
    A = np.where((L > 0)[..., None], A * .7 + np.vstack([[0, 0, 0], 자료['색']])[L] * .3, A)
    A = np.where((경계(자료, v) > .8)[..., None], [30, 30, 200], A)
    g = Image.fromarray(A.clip(0, 255).astype('uint8')).crop(칸).resize(((x1 - x0) * 배, (y1 - y0) * 배), 3)
    d = ImageDraw.Draw(g)
    for x in range(-(-x0 // 20) * 20, x1, 20):
        d.line([((x - x0) * 배, 0), ((x - x0) * 배, 6 if x % 100 else 14)], fill=(200, 0, 0))
        d.text(((x - x0) * 배 + 2, 8), str(x), fill=(200, 0, 0))
    for y in range(-(-y0 // 20) * 20, y1, 20):
        d.line([(0, (y - y0) * 배), (6 if y % 100 else 14, (y - y0) * 배)], fill=(200, 0, 0))
        d.text((9, (y - y0) * 배 - 5), str(y), fill=(200, 0, 0))
    g.save(길, quality=90)
