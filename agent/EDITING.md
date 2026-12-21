# Editing the écorché

Start with the [build guide](README.md) for inputs and commands. The goal is a readable figure for artists. Judge a change by the silhouette in motion, the path of each tendon and the order of overlapping layers. A little overlap on a buried surface can be preferable to a visible gap or a flipped edge. Check the result against photographs of people in comparable poses.

## Choose a starting point

| Symptom | First place to look | Rebuild from |
| --- | --- | --- |
| Misplaced joint, incorrect rest shape or missing part | [build.py](scripts/build.py), [alignment.py](scripts/alignment.py) | Proportioned skeleton and sculpt |
| A muscle folds or slides during motion | [bind.py](scripts/bind.py) and the regional module selected by `region()` | Binding from `ecorche_proportioned.blend` |
| A size slider distorts a muscle at rest | [muscle_form.py](../anatomy_gen/base/muscle_form.py) for baked shapes, [muscles.py](../anatomy_gen/base/muscles.py) for slider response | Export from `ecorche_muscles.blend` for shape changes |
| An issue appears only after resizing the skeleton | [body.py](../anatomy_gen/base/body.py), [rest.py](../anatomy_gen/base/rest.py) and [surfaces.py](../anatomy_gen/base/surfaces.py) | Retest the add-on with a fresh instance |

Save hand edits separately. Binding starts from unbound meshes, and exporting replaces the candidate in `output/`. After an upstream change, repeat the downstream stages.

## Rest geometry and joint motion

* The skeleton and sculpt have different proportions. [registration.py](scripts/registration.py) matches partial surfaces. Adjacent bones share joint centres through [alignment.py](scripts/alignment.py). Check pivots with the muscle layer hidden before adjusting skin weights.
* Island numbering depends on source vertex order. If the input changes, compare connected components with [catalog.py](scripts/catalog.py) and [sculpt.py](scripts/sculpt.py). Preserve `source_island`, `subtool`, `island`, `side` and `anatomy` where present. Recheck thin edges, separate tendon branches, UV seams and mirrored face winding after remeshing.
* [rigging.py](scripts/rigging.py) separates visible `Control` bones from hidden deform bones. Keep connected control chains translatable for Auto IK. Lock offset child locations and lock fixed axes for both rotation and IK.
* In [torso.py](scripts/torso.py), rigid vertebrae follow B-Bones. Ribs 6–10 share a continuous costal arch with blended weights. Keep ribs 11 and 12 free at the front. For rib contact at rest, check [thorax_fit.py](scripts/thorax_fit.py) against the serratus slips.
* [arms.py](scripts/arms.py) separates elbow flexion from rotation about the radial head and distal ulna. [legs.py](scripts/legs.py) fits patellar motion to the final knee surfaces. Refit that track after changing the femur or patella.

## Bind a region

The neutral figure stands 1.75 m tall. Blender stores mesh coordinates in metres. `bind.positions()` supplies millimetres. Positive X is the figure's left. Keep the two sides mirrored when defining landmarks.

1. Check the routing in `bind.region()`. For example, sartorius goes to [skin_medial.py](scripts/skin_medial.py) and trapezius to [skin_neck.py](scripts/skin_neck.py).
2. Define shared bones in `helpers(rig)`. [skin_spans.py](scripts/skin_spans.py) creates straight lines of action with Stretch To constraints. Opposing spans can distribute twist. Keep tendons close to their attachment bones and let the belly change length.
3. After optional `prepare(obj, rig)`, return per-bone weights from `weights(obj, p, rig)`. The binder normalizes them and installs a volume-preserving Armature modifier. Use `correctives()` for residual pose errors. [skin_knee.py](scripts/skin_knee.py) demonstrates mapping a posed displacement back into a rest-space shape key.

## Contact and execution order

* **Shoulder.** [skin_seam.py](scripts/skin_seam.py) aligns two separate mesh borders after skinning. Preserve the dependency order from biceps to deltoid to pectoralis. The deep insertions should roll with the humerus. Let the sheets pivot around the clavicular attachment line. Straighten the free pectoral tendon after contact, preserving the short bend around the biceps. Keep both hidden seam guides available during export.
* **Forearm.** [skin_wrist.py](scripts/skin_wrist.py) fits the muscle paths. [skin_forearm_layers.py](scripts/skin_forearm_layers.py) samples cross-sections around the ulna and bakes sliding corrections. Inspect the forearm with the hand relaxed before introducing wrist and finger motion.
* **Trunk.** [skin_drape.py](scripts/skin_drape.py) transfers support from moving bones and deeper muscles through both faces of a thin sheet. Keep abdominal support ahead of [skin_back.py](scripts/skin_back.py). Toggle one modifier at a time to distinguish a binding problem from excess displacement.
* **Knee.** [skin_quads.py](scripts/skin_quads.py) follows the sliding patella. Check the tendon above it separately from the ligament below it. In [skin_knee.py](scripts/skin_knee.py), keep the long tendon runs straight and localize the turn near the tibial plateau. Taper correction toward the pelvis to avoid a bump at the sartorius origin.

## Pose checks

Reset the controls between rows. Enter local angles in degrees, keep each bone's rotation order and sweep through intermediate angles. Inspect both sides from several directions, including above the shoulder and behind the knee.

| Controls | What to inspect |
| --- | --- |
| `LeftArm` XYZ (38, 26, 104), (85, 50, 90), (17, 6, 118) | Clavicular fold, deltoid volume, pectoral tendon and rear armpit |
| `LeftForeArm` Z −105, sweep Y from −90 to 90 | Radial tendon crossings, wrist contact and elbow outline |
| `Neck1` Y 35 with `Head` Y 32 | Sternocleidomastoid crossings and throat layers |
| `Spine` X −30, then separately `Scapula.l` Z ±24 | Rib exposure and sliding of the back sheets |
| `ThighControl.l` X 90, sweep `ShinControl.l` X from 0 to −170 | Sartorius coverage, medial tendon order and patellar contact |

Run [verify.py](scripts/verify.py) for the stage you changed and [verify_addon.py](scripts/verify_addon.py) after export. Repeat the affected poses on a resized model. Extreme combined movements can still cause local intersections.
