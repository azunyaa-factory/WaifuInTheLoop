# WaifuInTheLoop

English | [한국어](README.ko.md)

Fits a face to an anime character picture and builds 3D hair for it. An AI agent builds, a person looks and points out what is wrong, and the agent builds again. There is only one command.

```powershell
python hair.py FOLDER
```

It tells you which stage you are on and what to do next. Do that, then run `python hair.py FOLDER next`. For a new character, start with `python hair.py FOLDER new`.

| Command | Meaning |
|---|---|
| `new` | create a new character folder |
| `next` | run the next stage |
| `redo STAGE` | run a stage again |
| `page` | open the page where the person marks corrections |
| `ok STAGE "words"` | record the person's approval, in their own words |
| `bald` | fit the bald head to the original art, before there is a figure picture |
| `request KIND` | prepare a prompt and pictures for an image model: `angles`, `figure`, `colormap` or `underlayer`. With `--six`, for a six-view sheet. Nothing is sent |

## Stages

| Stage | What to do | Gate |
|---|---|---|
| `figure` | Add `figure.jpg`, a 2×2 sheet of a figure: front, 45°, side, back. If the hair differs on the left and right, use a 3×2 sheet: front, 45°, side, back, right side, right 45°. If you have none, use `request angles`, then `request figure` | It splits into the views |
| `colormap` | Add `colormap.jpg`, the same sheet with every lock painted its own color. If you have none, use `request colormap` | It lines up with the figure |
| `lines` | Read `pictures/ruler-*.jpg` and `pictures/colormap-*.jpg`, then write `points.json` and `locks.json` | Every line is a single C or S. Tails keep their waves |
| `face` | Read `pictures/ruler-face.jpg`, then write the head and eye positions in `face.json` | **The person's approval** |
| `first_pass` | Check that the shape stands up with large surfaces only | Match score of the large surfaces |
| `split` | For each overlapping pair, write in `order.json` which lock is on top | Nothing is in the wrong order |
| `fit` | Just run `next` | The score stops rising and no lock is too thick in the middle |
| `feedback` | Open `page`, take the person's corrections, and fix them | **The person's approval** |
| `bundle` | Just run `next` | Same as fit |
| `finish` | Show `output/compare.jpg` to the person | |

In the reports, `✗` must be fixed before moving on, `△` is a judgment call to make from the picture, and `?` is a question for the person.

## If you have no figure picture yet

1. Add `original.jpg` (the original art, front view). Pick the closest eyes from the [ten faces](faces/overview.jpg) and write that name under `"base"` in `face.json`.
2. Run `python hair.py FOLDER bald` and show `face/first_face.jpg` to the person. The notes at the top of [fit_face.py](modules/fit_face.py) explain how to adjust it.
3. Once they approve, get the pictures in this order: `request angles` → `request figure` → `request colormap`.

## The correction page

```powershell
python hair.py FOLDER page
```

Click two locks, then choose which one is on top, or mark the height where one starts to go under the other. Draw on the picture to show how a lock should flow. Press "I'm done" to finish. The next build has to follow those corrections. If it cannot, it shows where and does not move on.

## Requirements

- Windows, Python 3.12, numpy, scipy, pillow
- Blender 5.3, used only to edit the face, render and export. Everything else runs without it

## Changing the code

- [STRUCTURE.md](STRUCTURE.md) describes the modules and data. Each module can be changed on its own
- Run the tests after a change. They take a few seconds

```powershell
python -m unittest discover -s tests -t .
```

## Known problems

1. The short overlapping tips in the middle of the bangs are still a little blunt
2. The edge next to a hair tie is bumpy
3. A few tips on tails and side locks are blunt, and the pointed tips at the nape are missing
4. From 45°, the roots of the thin outer strands of a tail look detached

## Where the faces come from

The faces in `faces/` come from four VRoid samples marked CC0 in their files (Base_Female, Sendagaya_Shino, Victoria_Rubin, Vivi). The seven with other eye shapes are edits of those. The samples were downloaded from [vrm-samples](https://github.com/madjin/vrm-samples).

## License

[MIT](LICENSE). Anyone may use and change it as long as the copyright notice stays. The VRoid samples behind `faces/` are CC0.
