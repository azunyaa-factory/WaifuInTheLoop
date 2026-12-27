# WaifuInTheLoop

[English](README.md) | 한국어

애니 캐릭터 그림에 맞춰 얼굴을 고치고 3D 머리카락을 짓는다. AI가 짓고, 사람이 보고 고칠 데를 알려 주고, AI가 다시 짓는다. 쓰는 명령은 하나다.

```powershell
python hair.py 폴더
```

지금 어디까지 됐고 다음에 무엇을 할지 알려 준다. 시킨 일을 하고 `python hair.py 폴더 next`을 돌린다. 처음이면 `python hair.py 폴더 new`.

| 명령 | 뜻 |
|---|---|
| `new` | 새 캐릭터 폴더를 만든다 |
| `next` | 다음 단계를 돌린다 |
| `redo 단계` | 그 단계를 다시 돌린다 |
| `page` | 유저가 고칠 데를 눌러 알려 주는 화면을 띄운다 |
| `ok 단계 "유저의 말"` | 유저의 오케이를 말 그대로 남긴다 |
| `bald` | 피규어 그림이 없을 때 원화에 맞춰 민머리를 만든다 |
| `request 종류` | 그림 모델에게 줄 요청문과 그림을 만든다: `angles`(다각도), `figure`(피규어), `colormap`(색칠), `underlayer`(밑층). `--six`를 붙이면 여섯 방향용이다. 보내지는 않는다 |

| 단계 | 할 일 | 넘어가는 문 |
|---|---|---|
| `figure` 피규어 | `figure.jpg`를 넣는다. 2×2(정면, 45도, 옆, 뒤)이고, 머리가 좌우로 다르면 3×2(정면, 45도, 옆, 뒤, 오른쪽 옆, 오른쪽 45도)로 한다. 없으면 `request angles` → `request figure` | 방향마다 나뉜다 |
| `colormap` 색칠 | 다발마다 색을 칠한 `colormap.jpg`를 넣는다. 없으면 `request colormap` | 피규어와 자리가 맞는다 |
| `lines` 선 | `pictures/ruler-*.jpg`와 `pictures/colormap-*.jpg`를 보고 `points.json`과 `locks.json`을 쓴다 | 선이 모두 C나 S 하나다. 꼬리는 물결을 찍은 그대로 둔다 |
| `face` 얼굴 | `pictures/ruler-face.jpg`를 보고 `face.json`에 두상과 눈의 자리를 적는다 | **유저의 오케이** |
| `first_pass` 첫판 | 큰 면만으로 모양이 서는지 본다 | 큰 면의 일치율 |
| `split` 나눔 | `order.json`에 겹친 짝마다 누가 위인지 적는다 | 뒤집힌 데가 없다 |
| `fit` 맞추기 | `next`만 돌린다 | 더 안 오르고, 가운데가 두꺼운 다발이 없다 |
| `feedback` 의견 | `page`를 띄워 유저의 말을 받고 고친다 | **유저의 오케이** |
| `bundle` 묶음 | `next`만 돌린다 | 맞추기와 같다 |
| `finish` 완성 | `output/compare.jpg`를 유저에게 보인다 | |

검사 말의 뜻: `✗`는 고쳐야 넘어간다. `△`는 그림을 보고 정한다. `?`는 유저에게 묻는다.

## 피규어 그림이 아직 없을 때

1. `original.jpg`(정면)를 넣고 [얼굴 열 개](faces/overview.jpg)에서 눈매가 비슷한 것을 골라 `face.json`의 `"base"`에 적는다.
2. `python hair.py 폴더 bald`를 돌려 `face/first_face.jpg`를 유저에게 보인다. 원화에 맞게 고치는 법은 [fit_face.py](modules/fit_face.py) 맨 위에 영어로 있다.
3. 유저가 됐다고 하면 `request angles` → `request figure` → `request colormap`의 차례로 그림을 받는다.

## 유저가 고칠 데를 알려 주는 화면

```powershell
python hair.py 폴더 page
```

두 다발을 차례로 누르고 누가 위인지, 또는 어느 높이부터 파고드는지 고른다. 흐름은 그림 위에 그어서 알려 준다. "I'm done"을 누르면 자료에 남고, 다음 짓기가 그 말을 지킨다. 못 지킨 데가 있으면 그 자리를 알려 주고 넘어가지 않는다.

## 필요한 것

- Windows, Python 3.12, numpy, scipy, pillow
- Blender 5.3. 얼굴 고치기와 사진 찍기에만 쓴다. 나머지는 Blender 없이 돈다

## 고칠 때

- [STRUCTURE.ko.md](STRUCTURE.ko.md)에 모듈과 자료가 있다. 모듈 하나만 고치면 되게 나눴다
- 고친 뒤에는 시험을 돌린다. 몇 초면 끝난다

```powershell
python -m unittest discover -s tests -t .
```

## 다음에 고칠 것

1. 앞머리 가운데의 겹친 짧은 끝이 아직 조금 뭉툭하다
2. 머리끈 옆 가장자리가 울퉁불퉁하다
3. 꼬리와 옆머리의 끝 몇 개가 뭉툭하고, 목덜미의 뾰족한 끝이 없다
4. 45도에서 꼬리 바깥의 가는 가닥 뿌리가 허공에 떠 보인다

## 얼굴의 출처

`faces/`의 얼굴은 파일에 CC0로 적힌 VRoid 견본 넷(Base_Female, Sendagaya_Shino, Victoria_Rubin, Vivi)에서 왔고, 눈모양이 다른 일곱은 그것을 고친 것이다. 견본은 [vrm-samples](https://github.com/madjin/vrm-samples)에서 받았다.

## 이용 조건

[MIT](LICENSE). 이름만 남기면 누구나 쓰고 고칠 수 있다. `faces/`의 바탕이 된 VRoid 견본은 CC0다.
