"""머리카락 밑의 얼굴과 두피를 얼마나 깎을지 잰다. Blender 없이 돈다

피규어의 다발 가장자리는 두피 위에 있어야 한다. 선이 얼굴 속으로 들어가 있으면 그 자리의 얼굴이 피규어보다 도톰한 것이다
앞뒤로만 민다. 그래서 정면에서 본 얼굴은 한 점도 달라지지 않는다. 눈과 그 둘레는 건드리지 않는다
내는 것: 눌림.json {"x": [...], "z": [...], "값": [[...]]}  머리 폭 = 1, |x|와 z마다 뒤로 미는 길이
"""
import numpy as np
from scipy import ndimage as nd

X칸, Z칸 = np.linspace(0, .56, 57), np.linspace(-.8, .56, 137)


def 재기(가장자리들, 머리, 눈=(.23, -.315, .18, .088), 여유=.014, 많아야=.17):
    """가장자리들: 앞머리와 옆머리의 3D 선들. 머리: 두피 면"""
    P = np.concatenate(가장자리들)
    P = P[(P[:, 1] < -.02) & (P[:, 2] < .33) & (P[:, 2] > -.6) & (머리.띄움(P) < 여유)]
    표 = np.zeros((len(Z칸), len(X칸)))
    if len(P):
        겉 = 머리.만나기(np.stack([P[:, 0], 0 * P[:, 0], P[:, 2]], 1), 1, -1)[:, 1]
        몫 = np.clip(P[:, 1] + 여유 - 겉, 0, 많아야)
        i, j = np.searchsorted(Z칸, P[:, 2]).clip(0, len(Z칸) - 1), np.searchsorted(X칸, np.abs(P[:, 0])).clip(0, len(X칸) - 1)
        무, 합 = np.zeros(표.shape), np.zeros(표.shape)
        np.add.at(무, (i, j), 1)
        np.add.at(합, (i, j), 몫)
        무, 합 = (nd.gaussian_filter(np.concatenate([m[:, ::-1], m], 1), 4)[:, len(X칸):] for m in (무, 합))
        표 = nd.gaussian_filter(합 / (무 + .02 * 무.max()), 2)
    Z, X = np.meshgrid(Z칸, X칸, indexing='ij')
    d = np.hypot((X - 눈[0]) / 눈[2], (Z - 눈[1]) / 눈[3])
    표 = 표 * np.clip((d - 1) / .35, 0, 1)
    return {'x': X칸.round(4).tolist(), 'z': Z칸.round(4).tolist(), '값': 표.round(4).tolist()}


def 옮기기(V, 표):
    """점들을 뒤로 민다. 블렌더안/깎기.py가 하는 셈과 같다"""
    V = np.asarray(V, float).copy()
    x, z, 값 = (np.asarray(표[k], float) for k in ('x', 'z', '값'))
    d = nd.map_coordinates(값, [np.interp(V[..., 2], z, np.arange(len(z))), np.interp(np.abs(V[..., 0]), x, np.arange(len(x)))], order=1)
    V[..., 1] += d * np.clip((.06 - V[..., 1]) / .16, 0, 1)
    return V
