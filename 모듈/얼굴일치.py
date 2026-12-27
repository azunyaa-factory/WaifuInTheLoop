"""두상과 눈이 피규어와 얼마나 맞는지 잰다. Blender 없이 돈다

얼굴.json에 적은 자리는 보지 않고, 두 그림에서 같은 방법으로 따로 찾아 견준다
머리 폭의 1.5%까지 맞은 것이다. 어긋난 데를 찾는 데만 쓰고, 나아졌는지는 눈으로 정한다
"""
import numpy as np
from PIL import Image, ImageFilter

from 공통.기하 import 크기


def _앞(im):
    """배경이 아닌 칸. 배경은 네 귀퉁이의 밝기로 잡는다"""
    A = np.asarray(im.convert('RGB'), float)
    모 = [np.median(A[y:y + 60, x:x + 60].reshape(-1, 3), 0) for y in (4, 960) for x in (4, 960)]
    v = np.linspace(0, 1, 크기)[:, None]
    위, 밑 = 모[0] * (1 - v) + 모[1] * v, 모[2] * (1 - v) + 모[3] * v
    배 = 위[None] * (1 - v[..., None]) + 밑[None] * v[..., None]
    return np.abs(A - 배).max(2) > 16


def 재기(피들, 맨, 배, 길=None):
    """피들: {보기: 피규어 1024}, 맨: {보기: 민머리만 찍은 RGBA 1024}. (일치율, [말])을 낸다. 길을 주면 겹쳐 본 그림을 남긴다(빨강 = 피규어에만, 파랑 = 민머리에만)"""
    Y, X = (lambda z: int(round((1 - z) * 배))), (lambda x: int(round(512 + x * 배)))
    한 = .015 * 배
    결과, 말 = [], []

    def 적기(이름, 차들, 뜻):
        차 = np.array([v for v in 차들 if np.isfinite(v)])
        if not len(차):
            return 말.append(f'{이름}: 머리카락에 가려 못 잰다')
        k = 차[np.abs(차).argmax()]
        결과.append(np.abs(차).mean() <= 한 and abs(k) <= 한 * 2)
        if not 결과[-1]:
            말.append(f'△ {이름}: 평균 {np.abs(차).mean():.1f}px, 가장 큰 데 {k:+.1f}px ({뜻})')

    겉 = lambda im: np.asarray(im)[..., 3] > 128
    양끝 = lambda m: (int(m.argmax()), len(m) - 1 - int(m[::-1].argmax())) if m.any() else (np.nan, np.nan)
    # 볼과 턱: 가운데에서 바깥으로 가다가 배경을 만나는 줄만 믿는다
    A, 밖 = np.asarray(피들['정면'], float), ~_앞(피들['정면'])
    살 = np.median(A[Y(-.45):Y(-.52), 480:545].reshape(-1, 3), 0)
    b, 차 = 겉(맨['정면']), []
    for y in range(Y(-.55), Y(-.70)):
        for s in (-1, 1):
            x = 512
            while not 밖[y, x] and np.abs(A[y, x] / A[y, x].sum() - 살 / 살.sum()).sum() < .2 and A[y, x].sum() > 살.sum() * .5 and abs(x - 512) < .5 * 배:
                x += s
            m = 512
            while b[y, m]:
                m += s
            if 밖[y, min(max(x + s * 6, 0), 1023)]:
                차.append(abs(m - 512) - abs(x - 512))
    적기('볼과 턱(정면)', 차, '한쪽 폭. + 모형이 넓다')
    a, b = _앞(피들['옆']), 겉(맨['옆'])
    적기('옆얼굴(코, 입, 턱)', [양끝(a[y])[0] - 양끝(b[y])[0] for y in range(Y(-.36), Y(-.72))], '+ 모형이 나왔다')

    # 눈과 눈썹: 짙은 자리를 두 그림에서 똑같이 찾는다
    def 짙(im, 이름):
        c = np.asarray(im.convert('RGB'), float)
        if 이름 == '눈':                                                # 가장 밝은 색도 어두운 자리. 머리카락의 그늘은 붉은색이 밝아서 빠진다
            return np.asarray(Image.fromarray((c.max(2) < 135).astype('uint8') * 255).filter(ImageFilter.MedianFilter(3))) > 0
        n = round(.03 * 배)                                             # 눈썹: 위아래가 모두 살갗이고 저만 짙은 가는 줄
        위, 밑 = np.roll(c, n, 0), np.roll(c, -n, 0)
        살빛 = lambda k: (k[..., 0] - k[..., 2] < 78) & (k[..., 0] > 165)
        return (c[..., 1] < np.minimum(위[..., 1], 밑[..., 1]) - 32) & 살빛(위) & 살빛(밑)
    회 = Image.new('RGBA', 맨['정면'].size, (200, 206, 220, 255))
    회.alpha_composite(맨['정면'])
    칸들 = {'눈': (.09, .368, Y(-.19), Y(-.41)), '눈썹': (.08, .34, Y(-.11), Y(-.225))}
    def 머리빼기(m, u, v, y0, y1, n):
        """눈에 닿은 앞머리를 뺀다. 굵은 덩어리이고 눈동자에서 먼 것이 머리카락이다. 가는 속눈썹은 남는다"""
        r = int(.02 * 배) * 2 + 1
        굵 = np.asarray(Image.fromarray(m.astype('uint8') * 255).filter(ImageFilter.MinFilter(r))) > 0
        yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
        가 = (abs((u + v) / 2 - 512) - .008 * 배, (y0 + y1) / 2)
        굵 &= np.hypot((abs(xx + u - n - 512) - 가[0]) / (.115 * 배), (yy + y0 - n - 가[1]) / (.085 * 배)) > 1
        for _ in range(2 * r):                                          # 굵은 데서 이어진 만큼만 되살려 지운다
            굵 = (np.asarray(Image.fromarray(굵.astype('uint8') * 255).filter(ImageFilter.MaxFilter(3))) > 0) & m & (np.hypot((abs(xx + u - n - 512) - 가[0]) / (.135 * 배), (yy + y0 - n - 가[1]) / (.085 * 배)) > 1)
        return m & ~굵
    칠 = np.asarray(피들['정면'].convert('L').convert('RGB')).copy()
    for 이름, (x0, x1, y0, y1) in 칸들.items():
        겹 = []
        모 = {}
        for s, 쪽 in ((1, '오른쪽'), (-1, '왼쪽')):
            u, v = sorted((X(x0 * s), X(x1 * s)))
            a, b = [짙(im, 이름) for im in (피들['정면'], 회)]
            if 이름 == '눈':                                             # 칸보다 넓게 보고 뺀다. 칸의 끝에 걸친 머리카락도 굵기를 알 수 있다
                n = int(.12 * 배)
                넓 = np.s_[y0 - n:y1 + n, u - n:v + n]
                a, b = [머리빼기(m[넓], u, v, y0, y1, n)[n:-n, n:-n] for m in (a, b)]
            else:
                a, b = a[y0:y1, u:v], b[y0:y1, u:v]
            if 이름 == '눈썹':
                긴 = lambda m: (y1 - y0) - m.argmax(0) - m[::-1].argmax(0)      # 앞머리 끝이 섞인 줄은 위아래로 길어서 뺀다
                보 = (a.sum(0) > 1) & (b.sum(0) > 1) & (긴(a) < .035 * 배) & (긴(b) < .035 * 배)
                줄 = np.arange(y1 - y0)[:, None]
                차 = ((줄 * a).sum(0) / np.maximum(a.sum(0), 1) - (줄 * b).sum(0) / np.maximum(b.sum(0), 1))[보]
                모.setdefault('높이', []).extend(차[np.abs(차) <= np.percentile(np.abs(차), 90)] if len(차) else 차)      # 머리카락 끝이 걸린 몇 줄은 버린다
            elif min((m.sum(1) > 6).sum() for m in (a, b)) and min((m.sum(0) > 2).sum() for m in (a, b)):      # 한쪽에서 눈을 못 찾으면 재지 않는다
                겹.append((a & b).sum() / (a | b).sum())
                for k, f in {'윗선': lambda m: np.nonzero(m.sum(1) > 6)[0].min(), '밑선': lambda m: np.nonzero(m.sum(1) > 6)[0].max(),
                             '안쪽 끝': lambda m: -s * np.nonzero(m.sum(0) > 2)[0][0 if s > 0 else -1], '바깥 끝': lambda m: s * np.nonzero(m.sum(0) > 2)[0][-1 if s > 0 else 0]}.items():
                    모.setdefault(k, []).append(float(f(b) - f(a)) * (-1 if k == '윗선' else 1))
            칠[y0:y1, u:v][a & ~b], 칠[y0:y1, u:v][b & ~a] = (230, 40, 40), (40, 80, 255)
            칠[y0:y1, u:v][a & b] = (30, 30, 30)
        for k, 차 in 모.items():
            적기(f'{이름} {k}', 차, '+ 모형이 높다' if 이름 == '눈썹' else '+ 모형이 크다')
        if 겹:
            말.append(f'눈이 겹치는 넓이 {np.mean(겹) * 100:.0f}%')
    if 길:
        Image.fromarray(칠).crop((X(-.5), Y(-.02), X(.5), Y(-.75))).resize((배 * 4, int(배 * .73) * 4), 3).save(길, quality=92)
    return (float(np.mean(결과)) if 결과 else 0.), 말
