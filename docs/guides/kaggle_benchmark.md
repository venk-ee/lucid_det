# Reproducing the RTMDet COCO Benchmark on Kaggle (CLI, CPU, offline)

Reproduce the full COCO val2017 evaluation of RTMDet-tiny on Kaggle from the
CLI: a private input dataset carries code, weights, and annotation; a script
kernel runs the repo evaluator on CPU with no internet; you download the
metrics file. Expected result: `mAP_50_95` (COCO AP@[0.50:0.95]) around
**0.409** on the full 5,000-image split. Honest wording: 0.40883 was measured
with a slightly earlier iteration of the parity fix (final code verified
identical on a 300-image subset); a final-code full-val re-run is exactly
what this guide produces — see [RTMDet AP parity](rtmdet_ap_parity.md). The
CPU run behind that measurement took about 23 minutes: a bench observation,
not a speed claim. Scoring is unchanged from the [Val guide](../modes/val.md).

## Why this shape

- **CPU only** (`"enable_gpu": false`): no accelerator needed; keeps GPU quota free.
- **Internet disabled**: kernel-side DNS was observed broken (`Errno -3`) even with internet enabled, so everything arrives via attached datasets and `bench.py` downloads nothing.
- **Private input dataset**: code zip + weights + annotation are versioned together, so every run uses a matched pair.

## Prerequisites

- A Kaggle account signed in with the CLI: `kaggle auth login`
  (creates `~/.kaggle/access_token`) — never commit or share `~/.kaggle/`.
- The Kaggle CLI (install verified for this guide):

  ```bash
  uv tool install --force --with six kaggle==2.2.5
  kaggle --version   # Kaggle CLI 2.2.5
  ```

- Local Python/`uv` to check out the repo, convert the checkpoint ([Weights](weights.md)), and build the code zip.

## 1. Prepare the inputs dataset (yours)

Staging folder for `kaggle datasets create` (zip + weights + annotation are what `bench.py` reads; metadata is for the CLI):

```text
lucid-bench-inputs/
├── dataset-metadata.json
├── lucid_det_code.zip
├── rtmdet_tiny.pth
└── instances_val2017.json
```

- `lucid_det_code.zip`: zip of a folder named `lucid_det_code` containing a clean checkout of current `main`, zipped so entries begin `lucid_det_code/` (including `lucid_det_code/training_scripts/rtmdet/eval.py`). Rebuild it whenever code changes. Kaggle extracts the zip into a folder named after it, so the extracted tree is `/kaggle/input/lucid-bench-inputs/lucid_det_code/lucid_det_code/` — that is why `bench.py` has the double segment.
- `rtmdet_tiny.pth`: produce a real `.pth` — the evaluator loads it with `torch.load` (no suffix dispatch on this path), so a renamed `.safetensors` file will not load. Produce it locally: `./train.sh python tools/convert_weights.py --preset rtmdet_tiny`, then copy `checkpoints/rtmdet_tiny.pth` in (see [Weights](weights.md)).
- `instances_val2017.json`: your COCO val2017 annotation file (see [Datasets](../datasets/README.md)).
- `dataset-metadata.json`: the file as run, verbatim — for yours, change only `id`:

```json
{
  "title": "Lucid Bench Inputs",
  "id": "venkatw/lucid-bench-inputs",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ]
}
```

Create it (private by default — omit `--public`), wait for ready, and later
update code + weights together as a new version:

```bash
kaggle datasets create -p <inputs-folder>
kaggle datasets status <your-username>/lucid-bench-inputs
kaggle datasets version -p <inputs-folder> -m "rebuild code zip and weights from current main"
```

Val images come from a separate dataset attached by the kernel:
`xthink/coco-2017-val-images` (or your own copy — substitution table below).

## 2. Prepare the kernel folder

It contains `bench.py` and `kernel-metadata.json`.

### `bench.py` (as run, verbatim)

```python
import os
import shutil
import subprocess
import sys
from pathlib import Path

shutil.copytree(
    "/kaggle/input/lucid-bench-inputs/lucid_det_code/lucid_det_code",
    "lucid_det",
    dirs_exist_ok=True,
)
os.makedirs("lucid_det/checkpoints", exist_ok=True)
shutil.copy(
    "/kaggle/input/lucid-bench-inputs/rtmdet_tiny.pth",
    "lucid_det/checkpoints/rtmdet_tiny.pth",
)
subprocess.run(
    [
        sys.executable,
        "training_scripts/rtmdet/eval.py",
        "--arch",
        "tiny",
        "--weights",
        "checkpoints/rtmdet_tiny.pth",
        "--device",
        "cpu",
        "--workers",
        "2",
        "--batch-size",
        "8",
        "--work-dir",
        "work_dirs/bench_rtmdet_tiny",
        "--data-root",
        "/kaggle/input/coco-2017-val-images",
        "--val-img",
        "val2017",
        "--val-ann",
        "/kaggle/input/lucid-bench-inputs/instances_val2017.json",
    ],
    cwd="lucid_det",
    check=True,
)
shutil.copy(
    "lucid_det/work_dirs/bench_rtmdet_tiny/eval_metrics.json",
    "eval_metrics_rtmdet_tiny.json",
)
print(Path("eval_metrics_rtmdet_tiny.json").read_text(), flush=True)
```

Steps: (1) copy the extracted code tree (`.../lucid_det_code/lucid_det_code`)
to a writable `lucid_det/`; (2) copy `rtmdet_tiny.pth` into
`lucid_det/checkpoints/`; (3) run `training_scripts/rtmdet/eval.py --arch
tiny --device cpu --workers 2 --batch-size 8` on the attached val images +
annotation (`check=True`: failures abort the kernel); (4) copy the
evaluator's `eval_metrics.json` to `eval_metrics_rtmdet_tiny.json` in the
kernel root (the exposed output); (5) print it to the log.

### `kernel-metadata.json` (as run, verbatim)

```json
{
    "id":"venkatw/lucid-bench-smoke",
    "title":"Lucid Bench Smoke",
    "description":"A simple smoke test for the lucid-bench kernel",
    "version":"1.0.0",   
    "code_file":"bench.py",
    "language":"python",
    "enable_gpu":false,
    "enable_tpu":false,
    "enable_internet":false,
    "machine_shape":"",
    "dataset_sources":["venkatw/lucid-bench-inputs","xthink/coco-2017-val-images"],
    "kernel_type":"script"

}
```

### Adapt both files for your account

| As-run value | Replace with |
| :--- | :--- |
| `venkatw/lucid-bench-inputs` (`dataset_sources`) | `<your-username>/lucid-bench-inputs`, matching your dataset `id` |
| `venkatw/lucid-bench-smoke` (`id`) | `<your-username>/<your-kernel-slug>` |
| `lucid-bench-inputs` in `/kaggle/input/...` paths in `bench.py` | your inputs slug (paths use the slug only, no username) |
| `xthink/coco-2017-val-images` / `/kaggle/input/coco-2017-val-images` | keep if you attach that dataset; with your own copy, change both places to your slug |
| `lucid_det_code.zip`, `rtmdet_tiny.pth`, `instances_val2017.json` | keep these filenames — `bench.py` hardcodes them |

Field notes: `"code_file": "bench.py"`, `"kernel_type": "script"`;
`"enable_gpu"/"enable_tpu": false` and `"machine_shape": ""` give a CPU run;
`"enable_internet": false` keeps it offline. The as-run file omits
`is_private`, which defaults to private on push; add `"is_private": true`
to say so explicitly (the `kaggle kernels init` template writes
`"is_private": "true"`).

## 3. Push, monitor, fetch

```bash
kaggle kernels push -p <kernel-folder>
kaggle kernels status <your-username>/<your-kernel-slug>   # repeat until complete or error
kaggle kernels output <your-username>/<your-kernel-slug> -p <dest-folder>
```

Check `<dest-folder>/eval_metrics_rtmdet_tiny.json`: `mAP_50_95` should be
around 0.409 (earlier-iteration measurement; see top). Live/finished logs:
`kaggle kernels logs <your-username>/<your-kernel-slug>`.

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| DNS error (`Errno -3`) | Keep internet off; all inputs via attached datasets, no downloads in `bench.py`. |
| Dataset not ready | Wait for `kaggle datasets status ...` to report ready before pushing. |
| Auth error | Run `kaggle auth login` again; keep `~/.kaggle/access_token` private, never committed. |
| Kernel stuck/failed | `kaggle kernels status` + `kaggle kernels logs`; verify `bench.py` paths vs extracted layout (code, `.pth`, annotation, images). |
| Code/weights mismatch | Rebuild zip + convert weights from same commit, `kaggle datasets version -m "..."`, re-push. |

## Honest scope

This harness lives in this guide — the two kernel files are not part of the
committed repo tree, so copy them verbatim from here. For local inference
only, use the [Quickstart](../quickstart.md) instead. Accuracy caveats:
[RTMDet AP parity](rtmdet_ap_parity.md).
