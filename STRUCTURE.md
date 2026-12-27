# Structure

English | [한국어](STRUCTURE.ko.md)

File and folder names are in Korean. The tables give each name with its meaning.

## At a glance

```
머리.py       hair        the single command. Links the stages and guards the gates. Only this file calls modules
공통/         common      data formats and versions, stage gates, geometry, math, support surfaces
모듈/         modules     one file per feature. Modules never call each other
블렌더안/     in Blender  code that runs inside Blender. bpy appears only here
얼굴들/       faces       ten bald faces to choose from
틀/           templates   starting data and the correction page
시험/         tests       small tests for each module
```

| Module | What it does | In → out |
|---|---|---|
| `그림` pictures | Splits the figure sheet into four views and finds the hair area | 피규어.jpg → 그림/ |
| `색칠` color map | Splits the map into one piece per color and extracts the borders. Measures whether each lock stays in its own color | 색칠.jpg → 색칠.npz |
| `선` lines | Follows grooves and color borders to get lock edges, then smooths each into one C or S. For tails it also keeps the unsmoothed wave | 점.json → 선.json |
| `받침` support | The scalp, the outer surface of the whole hair, and the volume of the tail | 머리.npz → 받침.npz |
| `다발` locks | Turns lines into 3D ribbons: large pieces → split → bundled | 선.json, 다발.json → ribbons |
| `결` grain | Places ridges and grooves inside a surface | ribbons → ribbons with grain |
| `짓기` build | Builds ribbons as zero-thickness surfaces and carves the grain | ribbons → 면.npz |
| `위아래` over/under | Enforces the stated order and finds places where it is reversed | 위아래.json → height of each row |
| `맞추기` fit | Raises the match score, with a penalty for getting thicker | → 맞춤.json |
| `일치`, `폭`, `규칙` match, width, rules | Measure overlap, thickness in the middle, bends and tips | → 판/*-검사.json |
| `얼굴맞추기`, `얼굴그리기` fit face, draw face | Work out how to fit the chosen head and eyes to the art or figure, and draw the eyes | 얼굴.json → 얼굴/맞춘.blend |
| `얼굴일치` face match | Measures how far the head, eyes and brows are from the figure | → 얼굴/일치.jpg |
| `얼굴`, `눌림` face, press | Push the face back where hair covers it, and measure the profile | 맞춘.blend → 얼굴/머리.blend |
| `화면` page | Lets the person click to give corrections | → 의견.json, 위아래.json |
| `부탁` request | Prepares text and pictures for an image model. Sends nothing | → 부탁/ |
| `견줌`, `블렌더` compare, Blender | Side-by-side pictures, and the one way Blender is called | |

Modules exchange only NumPy arrays and files, so a slow one can be rewritten in another language by replacing that one file.

## What we took from similar projects

| Source | Followed | Not followed |
|---|---|---|
| [DVC](https://doc.dvc.org/user-guide/pipelines/defining-pipelines) | Each stage lists its input files, and only stages whose inputs changed run again | The tool itself. Our stages form a single line, so it is not needed |
| [Blender Lab MCP](https://projects.blender.org/lab/blender_mcp/raw/branch/main/readme.md) | One module per tool, no calls between modules, separate code for inside Blender | Keeping Blender open |
| [blender-mcp](https://github.com/ahujasid/blender-mcp) | Blender and the outside are separate programs that pass work as JSON | A socket connection |
| [HairDeck](https://github.com/hyz317/HairDeck) | Data files (card JSON) and the model (GLB) are separate outputs | The trained model |
| [CHARM](https://arxiv.org/html/2509.21114v1) | A lock is a series of rows from root to tip | Free thickness per row. Here the two edges decide the width |
| [HairStep](https://github.com/starVisionTeam/HairStep) | Stage scripts run in order | Leaving intermediate formats undocumented |
| [Meshroom](https://meshroom-manual.readthedocs.io/en/latest/feature-documentation/core/nodes.html) | The idea of recomputing only changed nodes. We read only a search summary of this one | |

## The first pass follows TressForm

We ran [TressForm](https://github.com/Lynays/tressform) on the same figure to build a first pass, then carried its order and logic over to our structure. The code is newly written.

At first we followed only its principles, and our first pass was clearly worse. Four things were missing.

| What was missing | TressForm | Here now |
|---|---|---|
| Layout of the bangs | An upper sheet over a lower one in the middle, and one separate sheet on each side | Overlapping sheets looked lumpy from the side, so we switched to seashells, described below |
| Splitting only the lower part | One wide sheet divides into several tips near the bottom, and the branches continue the flow above | `끝들` (tips) in `다발.json`, and `다발.가지` (branches) |
| Grain inside a surface | Real ridges and grooves that run diagonally and fade out, undone if the surface folds | `결` and `짓기._결`. If it folds, it tries again with less depth |
| Tail tips | Each tip splits at its own height and in its own direction | `끝들` for tails too |

Followed from the start: one open layer with no thickness; large surfaces → grooves and splits → check → compare with the source again; placing the two edges first; taking position from the front view and depth from the side view.

Scores for the same figure (twin tails), measured the same way. The total weighs the area around the face 35, front 30, side 20 and back 15.

| | Front | Around face | Side | Back | Total |
|---|---|---|---|---|---|
| TressForm first pass | 82.8 | 87.6 | 85.3 | 88.1 | 85.8 |
| Our first pass | 80.4 | 92.3 | 82.1 | 84.6 | 85.5 |
| Our final, overlapping bangs | 87.1 | 92.8 | 87.4 | 90.5 | 89.7 |
| Our final, seashell bangs | 86.3 | 91.1 | 87.6 | 90.3 | 88.9 |

Overlapping sheets score slightly higher but look lumpy from the side, so we use seashells. The score sees only outlines, not whether a surface is smooth.

### Bangs are seashells

When sheets overlap, each one is lifted forward to keep the order, so from the side the bangs looked lumpy and gaps opened. Moving whole sheets, or pushing in only the hidden parts, opened the gaps further or tore the surface. So the bangs are built like seashells.

- Grooves fan out from the parting, and neighboring locks share one groove. They separate only at the notch, each going to its own tip. With no overlapping sheets, nothing can lift or gape.
- There are several shells, each with its own `볼록` (bulge). The edges and tips of a shell stay put and only the inside swells.
- A shell moves almost only forward and back. Pushing it at an angle spreads the front outline sideways.
- If the bangs come to a point low down when seen from the side, raise `꼭대기` (peak) from .42 to about .3. Also check that a groove near the middle of the forehead was not given too deep a position. Depth is learned as one left-right symmetric surface, so a single middle groove can pull all the bangs back.
- A lock that should sit on top is raised evenly by 2 to 3 px from the notch to the tip with `띄움` (lift). Pushing only the points that collide makes it lumpy.
- At the temples, the depth read from the picture falls inside the scalp. Bangs are moved forward as whole strands, and side locks gently outward. The unmoved lines are used only when pressing the face back.
- From the notch, a tip heads straight for its end point and the bulge fades with it. If it follows the groove further and then turns, the tip swells and goes blunt. If it is still blunt, zoom in on the figure and check that the end point belongs to that lock.
- Fitting does not move the grooves of a shell. Moving inner grooves barely changes the score, so they drifted and made the surface bumpy.

### The crown of swept-back hair

- Write the line where the two mirrored halves meet as `가운데선` (center line). Without it, a deep groove runs down the middle.
- If the outline is bumpy, lower the group's `결` (grain) to about .3. Grain can rise higher than the bulge.
- If a gap shows behind the roots of the bangs or side locks, start the swept-back lines about 10 px further forward, underneath them, and set `뿌리눌림` (root press) to 0. The gap comes from pressed roots sinking below the surface.

Still different:

- TressForm builds each half of tied-back hair as one continuous sheet. Here every lock is a sheet, and neighbors share the same edge points.
- TressForm wraps a tail with a round cross-section. Here sheets are laid over the tail's volume.
- TressForm has the AI look at pictures and fix each stage. Here the math fits first and then a person looks.
- Grain is placed according to width. It is not read groove by groove from the figure.

TressForm's `scripts` are GPL-3.0. We could include them, but then this whole project might have to be distributed under the GPL. Its documentation (`SKILL.md`, `references`) needs written permission to be included in another project. We included neither.

## Two weak points

### Too thick in the middle

In the old version the front width was right, but **the width seen from the side was 1.7 to 2.2 times the figure's**. The two edges took their depth from a table separately, so they drifted apart front to back. We also confirmed that chasing the match score alone makes locks even thicker as they fill gaps.

1. For each edge, the front line and side line are paired by height to set the depth.
2. During fitting, anything beyond 1.1 times the figure's width costs points.
3. The middle half of every lock is measured in every view. A lock over both 1.18 times and 3 px fails the fit and bundle stages.

This is measured only in views where both edges have a line. Swept-back hair and mirrored sides are not measured.

### Over, under and tucking in

1. There are no global layer numbers. The order is stated **per pair and per height range**, so a lock can cover another at the top and tuck under it lower down.
2. What the person says comes before what the AI read. If they mention only some heights, only those change.
3. The build raises or lowers only the overlapping rows to obey. It never goes below the scalp.
4. After building, it looks for reversed places from the front, side and back. Any found means it fails and shows where.
5. If two locks pierce each other and nobody has said which is on top, it asks the person.

## Where this differs from the planned flow

- Lines come before the face. They are needed to know how far to press the face back under the hair.
- The head and eyes are fitted twice: once to the original art before there is a figure (`민머리`), and once to the figure (the `얼굴` stage). If you supply your own `민머리.blend`, it is used as is.
- Above the eyes, the head is narrowed to at most 1.04 times its width at eye level. The source faces flare out above the temples because hair was meant to hide that part, and the flare pushes the hair outward too. To change the limit, set `윗폭` (upper width) under `두상` (head) in `얼굴.json`.
- Sending pictures to an image model is not included. Only the prompt and the pictures to upload are prepared.
- For an under-layer color map there is only a prompt. No stage reads the result yet.
- A long tail is smoothed into a C or S only as large pieces in the first pass, separately for the bend at the tie, the attached part and the loose part. **From the split stage on, it is released** to follow the figure's waves. If the waves are smoothed first, the places where strands separate disappear. Bangs and side locks stay a single C or S to the end.
- The figure's 45° picture is not geometrically 45°. That score is only shown, never counted.
