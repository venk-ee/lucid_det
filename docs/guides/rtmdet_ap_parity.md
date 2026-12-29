# RTMDet AP Parity: 34.5 → 40.9 AP in Pure PyTorch

LucidDet reimplements RTMDet in pure PyTorch and loads strict-load
conversions of the official OpenMMLab checkpoints (see
[Weights](weights.md)). Yet RTMDet-tiny initially measured **34.5 AP** on
COCO val2017 against an upstream reference of **41.1 AP**. The weights and
architecture were not the problem: two inference-path details — a
BatchNorm epsilon default and the decoding/NMS configuration — did not
match the reference implementation. [PR #21](https://github.com/venk-ee/lucid_det/pull/21)
fixed both, with no retraining and no weight changes.

## TL;DR

| Setting | COCO val AP |
| :--- | :--- |
| LucidDet, before the fix | 34.5 |
| LucidDet, after the fix (LucidDet-measured) | 40.9‡ |
| Upstream reference (OpenMMLab checkpoint) | 41.1† |

AP here is the COCO primary metric, AP@[0.50:0.95], without TTA — the same
metric reported by the [Val guide](../modes/val.md).

† Upstream-published COCO val2017 AP for the original OpenMMLab MMYOLO
checkpoint, as recorded in the `rtmdet_tiny` preset description in
[`weights/rtmdet.py`](../../weights/rtmdet.py); LucidDet weights are
strict-load conversions of it.

‡ LucidDet-measured: 40.87 AP (`0.408742`, rounded 40.9) on the full
5,000-image COCO val2017 at `main` (`bdc5644`, RTX 4070 Ti SUPER,
`batch_size=16`). The earlier iteration of [PR #21](https://github.com/venk-ee/lucid_det/pull/21)
measured `0.40883` on CPU; both iterations measured `0.4456` on a 300-image
subset. Full-val GPU results across all four RTMDet variants:

| Variant | Nov 30 (before PR #21) | `main` (`bdc5644`) | Upstream† |
| :--- | :--- | :--- | :--- |
| RTMDet-tiny | 34.52 | 40.87 (`0.408742`) | 41.1 |
| RTMDet-s | 37.45 | 44.61 (`0.446147`) | 44.6 |
| RTMDet-m | 44.97 | 48.91 (`0.489134`) | 49.3 |
| RTMDet-l | 48.63 | 51.04 (`0.510392`) | 51.4 |

`rtmdet_s` used local `checkpoints/rtmdet_s.pth`; `tiny`, `m`, and `l` used
`venk-0/luciddet-weights` `.pth` files.

## Root Cause 1: BatchNorm `eps` (0.001 vs 1e-5)

At evaluation time BatchNorm normalizes with frozen running statistics:

```text
y = (x - running_mean) / sqrt(running_var + eps) * gamma + beta
```

`eps` is inside the denominator on every eval forward pass, so a wrong
value silently rescales every normalized activation. LucidDet's shared
`ConvModule` defaulted to `eps=0.001`
([`backbones/common.py`](../../backbones/common.py)), and RTMDet initially
inherited it. Official RTMDet uses SyncBN, whose default `eps` is `1e-5`.

The fix is scoped to RTMDet only. [`core/constants.py`](../../core/constants.py)
defines the parity value and says why only `eps` is borrowed:

```python
# Official RTMDet uses SyncBN with default eps (1e-5); we use BatchNorm2d
# (eval-equivalent), so only eps is borrowed.
RTMDET_BN_EPS = 1e-5
```

What about `momentum=0.03`, the other BatchNorm default in `ConvModule`?
Momentum only controls how running statistics are updated *during
training*. In eval mode the running statistics are read, not updated, so
momentum has no effect on inference outputs — eval-identical either way.
`eps`, by contrast, is eval-active, which is why only `eps` needed
parity.

`RTMDET_BN_EPS` is threaded as `bn_eps` through all three RTMDet
components in [`models/rtmdet.py`](../../models/rtmdet.py): `CSPNeXt`
(backbone), `CSPNeXtPAFPN` (neck), and `SepBNHead` (head). The shared
`ConvModule` default stays `0.001`, so families that do not pass `bn_eps`
— for example YOLOX's `CSPDarknet` backbone — are unchanged.

## Root Cause 2: Decoding/NMS Did Not Match MMDetection `test_cfg`

With correct normalization in place, the remaining mismatch was
post-processing. MMDetection's RTMDet `test_cfg` decodes candidates
multi-label, per FPN level, with a low score floor. LucidDet instead kept
only the best class per anchor, used a higher score threshold, and capped
detections at 100 per image.

The parity pipeline in [`core/nms.py`](../../core/nms.py) now runs in
these stages:

1. **Flatten multi-label.** All (box, class) scores are flattened, so one
   anchor may emit detections for several classes. Ranking raw logits is
   equivalent because sigmoid is monotonic.
2. **Per-level top-k.** `nms_pre=30000` keeps the top candidates *per FPN
   level* (grouped by anchor stride), not one global top-k.
3. **Score filtering.** Logits are sigmoided (`from_logits=True` in the
   detector's post-processing) and candidates at or below
   `score_thresh=0.001` are dropped.
4. **Degenerate-box filter.** Boxes with non-positive width or height are
   dropped (MMDetection `min_bbox_size=0`).
5. **NMS.** `batched_nms` with IoU threshold `0.65`, per class.
6. **Per-image cap.** At most `max_num=300` detections are returned.

| Parameter | LucidDet before (wrong) | MMDetection parity value |
| :--- | :--- | :--- |
| `score_thresh` | 0.05 | 0.001 |
| `nms_pre` | not applied | 30000, per FPN level |
| Candidate selection | best class per anchor only | multi-label flatten |
| `nms_thresh` (IoU) | 0.65 (already matched) | 0.65 |
| `max_num` (`max_per_img`) | 100 | 300 |
| Degenerate boxes | kept | dropped (width, height > 0) |

These are now the constructor defaults in
[`models/rtmdet.py`](../../models/rtmdet.py), so building an `RTMDet`
detector gets parity behavior unless explicitly overridden:

```python
def __init__(self, ..., score_thresh: float = 0.001, nms_thresh: float = 0.65,
             max_num: int = 300, ..., nms_pre: int = 30000,
             multi_label: bool = True, bn_eps: float = RTMDET_BN_EPS, ...):
```

> API note: `from_logits` in `multiclass_nms` changed from an
> `Optional[bool] = None` range heuristic (sigmoid only if values fell
> outside [0, 1]) to an explicit `bool`, defaulting to `False`
> (probabilities). Callers must now say what they are passing; a logit
> tensor whose values happen to lie inside [0, 1] is no longer
> auto-sigmoided. In-repo production code already passes it explicitly
> (`from_logits=True`, since head outputs are logits).

## A Real Bug Caught in Review

Reviewing the new NMS path, CodeRabbit flagged a coordinate bug.
`torchvision.ops.batched_nms` implements per-class NMS internally with a
class-offset trick that assumes non-negative coordinates. Detector boxes
can have negative coordinates before clipping, and with negative values
the offset trick can cross-suppress the same box across classes — a
class-0 detection could suppress its class-1 counterpart.

The fix in [`core/nms.py`](../../core/nms.py) translates coordinates only
for the NMS call and returns the originals:

```python
# batched_nms' class-offset trick needs non-negative coords; a common shift
# preserves within-class IoU (original boxes are returned below).
nms_boxes = cand_boxes
min_coord = cand_boxes.min()
if min_coord < 0:
    nms_boxes = cand_boxes - min_coord
keep_idx = batched_nms(nms_boxes, cand_scores, cand_labels, nms_thresh)
...
return cand_boxes[keep_idx], cand_scores[keep_idx], cand_labels[keep_idx]
```

A common translation preserves within-class IoU exactly, so suppression
decisions are unchanged apart from removing the cross-class artifact. A
regression test in `tests/test_models.py` covers a negative-coordinate
box emitted for two classes: both labels survive, and the returned box
keeps its original negative coordinates.

## How the Fix Was Verified

- **Regression tests** in `tests/test_models.py` assert the parity
  behavior directly: every BatchNorm in a built RTMDet-tiny has
  `eps=1e-5`; `score_thresh=0.001`, `max_num=300`, `nms_pre=30000`, and
  `multi_label=True` are the model defaults; multi-label flattening,
  per-level top-k, degenerate-box dropping, and negative-coordinate NMS
  all behave as described above.
- **Subset check.** The final simplified code was verified identical to
  the earlier iteration on a 300-image subset (AP 0.4456 in both cases)
  and covered by differential tests, per the PR (#21) description.
- **Full-val measurement.** Re-run on the full 5,000-image COCO val2017 at
  `main` (`bdc5644`, RTX 4070 Ti SUPER, `batch_size=16`) measured
  **0.408742** (`40.87` AP) for RTMDet-tiny, **0.446147** (`44.61`) for
  RTMDet-s, **0.489134** (`48.91`) for RTMDet-m, and **0.510392** (`51.04`)
  for RTMDet-l — matching the earlier CPU RTMDet-tiny run (`0.40883`, which
  took about 23 minutes as a bench observation, not a speed claim). See
  the ‡ footnote above.
- **Suite at merge.** PR #21's merge report recorded the full test suite
  as 144 passed, 1 skipped, at merge time.

## Reproduce It Yourself

### 1. Install, download weights, run one image

```bash
git clone https://github.com/venk-ee/lucid_det.git
cd lucid_det
uv sync
mkdir -p checkpoints outputs
curl -L https://huggingface.co/venk-0/luciddet-weights/resolve/main/rtmdet_tiny/rtmdet_tiny.safetensors \
  -o checkpoints/rtmdet_tiny.safetensors
./train.sh python tools/infer.py \
  --img data/coco8/images/val/000000000036.jpg \
  --weights checkpoints/rtmdet_tiny.safetensors \
  --out outputs/pred_rtmdet_tiny.jpg \
  --thr 0.3
```

Notes: `tools/infer.py` reads family, arch, num_classes, and input_size
from the checkpoint, so `--family`/`--arch` are not needed here. Its
`--conf`/`--thr` flag defaults to 0.3, which is a display-oriented
threshold for the smoke image — it is not the 0.001 parity threshold the
detector uses for evaluation.

### 2. Run full COCO val2017

Arrange COCO val2017 in the layout the defaults expect — `val2017/`
images and `annotations/instances_val2017.json` under your data root
(see [Datasets](../datasets/README.md)) — then convert the preset to a
`.pth` checkpoint and evaluate:

```bash
./train.sh python tools/convert_weights.py --preset rtmdet_tiny

./train.sh python training_scripts/rtmdet/eval.py \
  --arch tiny \
  --weights checkpoints/rtmdet_tiny.pth \
  --data-root data \
  --val-img val2017 \
  --val-ann annotations/instances_val2017.json \
  --device cpu
```

Conversion runs a strict `load_state_dict` plus a dummy forward pass
before saving (only on an exact key match; see [Weights](weights.md)). `--arch tiny` matters: the
RTMDet training config defaults to `s`, so omitting it would mismatch
the tiny weights. Do not override `--score-thresh` or `--nms-thresh` if
your goal is parity — the defaults already carry the `test_cfg` values.
Adjust `--batch-size`, `--workers`, and `--device` (e.g. `cuda`) to your
machine; they affect throughput, not the metric definition. On a hosted
notebook, the same clone-and-evaluate steps apply: mount
or copy COCO val2017 and point `--data-root`, `--val-img`, and
`--val-ann` at it.

You can also run the test suite locally with `uv run pytest tests/`
(see [Quickstart](../quickstart.md)).

## Checklist: Porting an MMDetection Model to Pure PyTorch

1. **Copy `test_cfg` exactly.** Score threshold, `nms_pre` (and whether it
   is per level or global), NMS IoU, `max_per_img`, multi-label vs
   best-class decoding, and `min_bbox_size` all change the measured AP.
2. **Audit normalization defaults component by component.** Framework
   defaults (e.g. SyncBN `eps=1e-5`) vs this repo's `ConvModule` default
   (`eps=0.001`; `torch.nn.BatchNorm2d` itself defaults to `1e-5`) differ silently. Distinguish
   eval-active parameters (`eps`) from training-only ones (momentum).
3. **Check checkpoint conversion strictness.** Convert with `strict=True`
   plus a dummy forward pass; a partial load can hide renamed or missing
   weights behind plausible-looking outputs.
4. **Verify on a subset against the reference before claiming parity.**
   Compare the same subset under the reference implementation and your
   port, then confirm with differential tests on the post-processing edge
   cases (multi-label flattening, per-level top-k, degenerate and
   negative-coordinate boxes).
5. **Label every number.** Mark upstream-published vs locally measured
   results, state the dataset size, commit, and hardware, and say plainly
   when a final-code re-run is still pending.

Parity is a property of the whole inference path — normalization,
decoding, and evaluation settings — not just of the weights. AP rose
6.4 points (34.5 → 40.9), leaving 0.2 to the 41.1 upstream figure — all
without touching a weight.

## Related

- [PR #21: fix(rtmdet): BN eps 1e-5 + MMDetection multi-label NMS parity](https://github.com/venk-ee/lucid_det/pull/21)
- [RTMDet AP parity notebook (executable)](../../notebooks/rtmdet_ap_parity.ipynb)
- [Kaggle CLI benchmark](kaggle_benchmark.md)
- [Val guide](../modes/val.md) and [Weights guide](weights.md)
- [Quickstart](../quickstart.md) and [RTMDet model page](../models/rtmdet.md)
- Code: [`core/constants.py`](../../core/constants.py),
  [`core/nms.py`](../../core/nms.py), [`models/rtmdet.py`](../../models/rtmdet.py)
