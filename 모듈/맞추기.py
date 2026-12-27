"""뽑은 선을 가로로 몇 px씩 옮겨 일치율을 더 못 올릴 때까지 올린다. Blender 없이 돈다

선마다 .3, .6, .85 자리의 세 매듭만 옮긴다. 먼저 셋을 함께, 그다음 하나씩. 뿌리와 끝은 그대로라 C나 S가 유지된다. 피규어에서 읽은 자리에서 멀어질수록 점수를 깎는다
일치율만 좇으면 다발이 틈을 메우며 두꺼워진다. 그래서 두꺼워진 만큼 점수를 깎는 함수(두께벌)를 함께 받는다
다발을 어떻게 짓는지는 모른다. 짓는 함수를 받는다
"""
import numpy as np


보기들 = ('정면', '옆', '뒤')
벌, 한계 = .00012, 9.


def _벌점(옮김):
    return 벌 * sum(abs(x) for 들 in 옮김.values() for k in 들.values() for x in k)


def 한바퀴(짓는, 덩어리선, 판, 점수, 두께벌, 되나, 옮김, 걸음=2., 쉼=None):
    """짓는(덩어리 이름, 옮김) → 그 덩어리의 면들. 덩어리선: {덩어리: [(보기, 선이름)]}. (새 옮김, 앞 점수, 뒤 점수)
    되나(보기, 선이름, 매듭들): 옮긴 선이 아직 C나 S 하나인가
    쉼: 지난 바퀴에 어느 쪽으로 옮겨도 나아지지 않은 매듭. 걸음이 같은 동안은 다시 해 보지 않는다"""
    쉼 = set() if 쉼 is None else 쉼
    옮김 = {v: {n: list(k) for n, k in 들.items()} for v, 들 in 옮김.items()}
    면 = {d: 짓는(d, 옮김) for d in 덩어리선}
    조각 = {d: [{v: 판.조각(m, v) for v in 보기들} for m in 들] for d, 들 in 면.items()}

    def 잰(남의, 제것):
        표 = {}
        for v in 보기들:
            깊, 누 = 남의[v]
            표[v] = 셈모(판, [c[v] for c in 제것], 깊, 누)
        return 점수(판.재기(표))
    첫 = None
    for d, 선들 in 덩어리선.items():
        남의 = {v: 판.보기([c[v] for e, 들 in 조각.items() if e != d for c in 들], v) for v in 보기들}
        맨 = 잰(남의, 조각[d])
        첫 = 맨 if 첫 is None else 첫
        지금 = 맨 - _벌점(옮김) - 두께벌(면[d])
        for v, n in 선들:
            for k in ((0, 1, 2), (0,), (1,), (2,)):                         # 하나씩만 옮기면 작은 걸음은 화소에 묻혀 나아질 길을 못 본다
                if (걸음, v, n, k) in 쉼:
                    continue
                for 쪽 in (걸음, -걸음):
                    옛 = 옮김.setdefault(v, {}).setdefault(n, [0., 0., 0.])
                    새값 = [x + 쪽 * (i in k) for i, x in enumerate(옛)]
                    if max(map(abs, 새값)) > 한계:
                        continue
                    옮김[v][n] = 새값
                    if not 되나(v, n, 옮김[v][n]):
                        옮김[v][n] = 옛
                        continue
                    새면 = 짓는(d, 옮김)
                    새조 = [{w: 판.조각(m, w) for w in 보기들} for m in 새면]
                    새맨 = 잰(남의, 새조)
                    새 = 새맨 - _벌점(옮김) - 두께벌(새면)
                    if 새 > 지금 + 1e-5:
                        지금, 맨, 조각[d] = 새, 새맨, 새조
                        break
                    옮김[v][n] = 옛
                else:
                    쉼.add((걸음, v, n, k))
    옮김 = {v: {n: k for n, k in 들.items() if any(k)} for v, 들 in 옮김.items()}
    return 옮김, 첫, 맨


def 셈모(판, 조각들, 깊, 누):
    """이미 겹쳐 둔 나머지 위에 한 덩어리만 다시 얹는다. 머리카락인지만 알면 된다"""
    있 = 누 >= 0
    있, 깊 = 있.copy(), 깊.copy()
    for x, y, d, _ in 조각들:
        if d.size:
            자 = np.s_[y:y + d.shape[0], x:x + d.shape[1]]
            앞 = d < 깊[자]
            있[자][앞], 깊[자][앞] = True, d[앞]
    return np.where(있, 0, -1)
