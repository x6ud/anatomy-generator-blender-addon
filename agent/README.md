# Rebuilding Anatomy Generator

Keep `agent/` and `anatomy_gen/` side by side. Run these commands from their parent directory. Use Python 3.10 or newer for [rebuild.py](rebuild.py) and Blender 5.2.2 for the scene scripts. Pass `--blender "path/to/blender"` if Blender is outside your PATH. Each stage runs in a fresh background process with factory settings and automatic script execution disabled.

## Choose a workflow

| Goal | Command |
| --- | --- |
| Test or repackage the existing add-on after a Python change | `python agent/rebuild.py --addon-only` |
| Build from the downloaded meshes with Blender alone | `python agent/rebuild.py --original` |
| Build with the release retopology settings | `python agent/rebuild.py` |
| Refit after a joint or alignment change, requiring a complete local remesh cache | `python agent/rebuild.py --from-step fit --cached-only` |
| Rebind after a weight or pose correction change | `python agent/rebuild.py --from-step bind` |
| Rebake muscle shapes and package the last bound model | `python agent/rebuild.py --from-step export` |

The first command needs only the distributed files. The two full builds require the downloads below. A successful run writes **`agent/output/anatomy_gen.zip`**. The builder keeps its work in `agent/output/` and `agent/tmp/`. It leaves the distributed asset untouched. Save manual edits separately before repeating a stage.

## Source meshes

Download the **original OBJ archives** by [Diego Luján García](https://www.artstation.com/artwork/LkmLk). Keep the filenames, vertex order, UVs and material files intact. Converted glTF files and merged exports can change the island numbering used to identify bones and muscles.

| Download | Extract directly into | Expected files |
| --- | --- | --- |
| [Male Full Body Ecorche](https://sketchfab.com/3d-models/male-full-body-ecorche-ab11ebff89224f03bd75efede1164cf6) | `agent/data/ecorche/` | 16 OBJ files numbered `SubTool-0-*` through `SubTool-15-*`. Each of 2–15 also has a matching `.mtl`, `.jpg` and `-NMap.jpg`. |
| [Skeleton](https://sketchfab.com/3d-models/skeleton-4de7b96a351a4a35b1b6e5415277ff07) | `agent/data/skeleton/` | `SubTool-0-3517926.OBJ` |

The [model credits](../anatomy_gen/assets/CREDITS.md) cover the original meshes and describe the adaptations. The exact archive revision is unknown. Check the imported geometry before changing the island maps. The skeleton should have 200,900 vertices, 378,571 faces and 205 connected components after Blender validates the OBJ. The sculpt should have 285 components. Blender may warn about the MTL `map_normal` directive. [sculpt.py](scripts/sculpt.py) loads the 14 normal maps explicitly and packs them with the 14 base color maps.

## Retopology

For a first build, `--original` skips retopology and exercises the full rig and add-on workflow. Topology, silhouettes and local contacts will differ from the distributed model.

The release uses [Quad Remesher](https://exoside.com/quadremesher/) 1.3 alongside Blender's QuadriFlow and adaptive quad patches. For a fresh remesh, set the environment variable `QUAD_REMESHER` to your installed engine executable or put `xremesh` on PATH. The engine and mesh caches are separate from this distribution. The builder checks geometry and UVs before reusing entries in `agent/output/retopo/`. If a shell is rejected, inspect its thin edges and adjust its profile in [retopo.py](scripts/retopo.py). A different solver version can produce different topology.

## Stages and checks

The `--from-step` option resumes at a named stage and runs all subsequent stages. Keep the previous stage's output available.

| Stage | Script | Output in `agent/output/` |
| --- | --- | --- |
| `source` | [prepare_source.py](scripts/prepare_source.py) | `ecorche.blend` with the two OBJ sets |
| `fit` | [build.py](scripts/build.py) with `--proportioned` | `ecorche_proportioned.blend` with the fitted skeleton and unbound sculpt |
| `bind` | [bind.py](scripts/bind.py) | `ecorche_muscles.blend` for posing and visual review |
| `export` | [export_asset.py](scripts/export_asset.py) | `anatomy.blend` with neutral controls, packed textures and muscle shape keys |
| `package` | [verify_addon.py](scripts/verify_addon.py) on a staged copy | `anatomy_gen.zip` for Blender's **Install from Disk** |

For a deeper check of the remeshed rig, run the following after binding. These checks use tolerances tuned to the release topology.

```sh
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python agent/scripts/verify.py -- --muscles
```

Inspect the poses in the [editing guide](EDITING.md) before promoting a candidate. To update the asset in the source tree, copy the reviewed `agent/output/anatomy.blend` to `anatomy_gen/assets/anatomy.blend` and run `--addon-only` again.

Body scaling uses coefficients stored in [body.py](../anatomy_gen/base/body.py). To reproduce the fit, run `python agent/scripts/fit_anthropometry.py "ANSUR II MALE Public.csv"` with the male [ANSUR II data](https://www.openlab.psu.edu/ansur2/). This optional step prints coefficients and leaves the add-on unchanged.
