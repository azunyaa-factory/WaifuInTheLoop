# WaifuInTheLoop

English | [한국어](README.ko.md)

Fits a face to an anime character picture and builds 3D hair for it. An AI agent builds, a person looks and points out what is wrong, and the agent builds again. There is only one command.

```powershell
python 머리.py FOLDER
```

It tells you which stage you are on and what to do next. Do that, then run `python 머리.py FOLDER 다음`. For a new character, start with `python 머리.py FOLDER 새로`.

Commands, file names and the program's output are in Korean. The tables below give the exact word to type and what it means.

| Command | Meaning |
|---|---|
| `새로` | create a new character folder |
| `다음` | run the next stage |
| `다시 STAGE` | run a stage again |
| `화면` | open the page where the person marks corrections |
| `오케이 STAGE "words"` | record the person's approval, in their own words |
| `민머리` | fit the bald head to the original art, before there is a figure picture |
| `부탁 KIND` | prepare a prompt and pictures for an image model. Nothing is sent |

## Stages

| Stage | What to do | Gate |
|---|---|---|
| `피규어` figure | Add `피규어.jpg`, a 2×2 sheet of a figure: front, 45°, side, back. If you have none, use `부탁 다각도` (angles), then `부탁 피규어` (figure) | It splits into four views |
| `색칠` color map | Add `색칠.jpg`, the same sheet with every lock painted its own color. If you have none, use `부탁 색칠` | It lines up with the figure |
| `선` lines | Read `그림/눈금-*.jpg` and `그림/색칠-*.jpg`, then write `점.json` (points) and `다발.json` (locks) | Every line is a single C or S. Tails keep their waves |
| `얼굴` face | Read `그림/눈금-얼굴.jpg`, then write the head and eye positions in `얼굴.json` | **The person's approval** |
| `첫판` first pass | Check that the shape stands up with large surfaces only | Match score of the large surfaces |
| `나눔` split | For each overlapping pair, write in `위아래.json` which lock is on top | Nothing is in the wrong order |
| `맞추기` fit | Just run `다음` | The score stops rising and no lock is too thick in the middle |
| `의견` feedback | Open `화면`, take the person's corrections, and fix them | **The person's approval** |
| `묶음` bundle | Just run `다음` | Same as fit |
| `완성` finish | Show `나온것/견줌.jpg` to the person | |

In the reports, `✗` must be fixed before moving on, `△` is a judgment call to make from the picture, and `?` is a question for the person.

## If you have no figure picture yet

1. Add `원화.jpg` (the original art, front view). Pick the closest eyes from the [ten faces](얼굴들/보기.jpg) and write that name under `"바탕"` (base) in `얼굴.json`.
2. Run `python 머리.py FOLDER 민머리` and show `얼굴/첫얼굴.jpg` to the person. The notes at the top of [얼굴맞추기.py](모듈/얼굴맞추기.py) (in Korean) explain how to adjust it.
3. Once they approve, get the pictures in this order: `부탁 다각도` → `부탁 피규어` → `부탁 색칠`.

## The correction page

```powershell
python 머리.py FOLDER 화면
```

Click two locks, then choose "this one is on top", "this one is underneath", or "it goes under from this height". Draw on the picture to show how a lock should flow. Press the done button to save. The next build has to follow those corrections. If it cannot, it shows where and does not move on.

## Requirements

- Windows, Python 3.12, numpy, scipy, pillow
- Blender 5.3, used only to edit the face, render and export. Everything else runs without it

## Changing the code

- [STRUCTURE.md](STRUCTURE.md) describes the modules and data. Each module can be changed on its own
- Run the tests after a change. They take a few seconds

```powershell
python -m unittest discover -s 시험 -t .
```

## Known problems

1. The short overlapping tips in the middle of the bangs are still a little blunt
2. The edge next to a hair tie is bumpy
3. A few tips on tails and side locks are blunt, and the pointed tips at the nape are missing
4. From 45°, the roots of the thin outer strands of a tail look detached

## Where the faces come from

The faces in `얼굴들/` come from four VRoid samples marked CC0 in their files (Base_Female, Sendagaya_Shino, Victoria_Rubin, Vivi). The seven with other eye shapes are edits of those. The samples were downloaded from [vrm-samples](https://github.com/madjin/vrm-samples).

## License

[MIT](LICENSE). Anyone may use and change it as long as the copyright notice stays. The VRoid samples behind `얼굴들/` are CC0.
