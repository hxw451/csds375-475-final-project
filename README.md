# FlashAttention and Batching for Chinese Document Extraction

Haotian Wu · CSDS 375/475 Final Project

This project benchmarks Qwen3-VL-8B-Instruct on 24 synthetic Chinese medical document images. At batch 1 it compares eager attention, PyTorch SDPA, and FlashAttention-2. At batch 4 it compares SDPA and FlashAttention-2. All five configurations use the same model checkpoint, inputs, prompt, precision, and generation settings.

## Files

| Path | Contents |
| --- | --- |
| [report/Final_Project_Report.pdf](report/Final_Project_Report.pdf) | Three-page report with the experiment design, figures, and interpretation |
| [data/Synthetic_Pages.pdf](data/Synthetic_Pages.pdf) | Browse all 24 synthetic pages |
| `data/pages/` and [data/reference.json](data/reference.json) | Exact PNG inputs in benchmark order, field labels, and source lines |
| [results/benchmark.json](results/benchmark.json) | Three passes per configuration, with timings, memory, profiler counts, and generated responses |
| [src/benchmark.py](src/benchmark.py) | Runs all five configurations and checks prefill operators |
| [src/dataset.py](src/dataset.py) | Synthetic page generator, prompt, JSON validation, and scoring |
| [src/check_cuda.py](src/check_cuda.py) | Checks BF16 FlashAttention-2 output against PyTorch's math backend |
| [src/build_report.py](src/build_report.py) | Rebuilds the report from the benchmark record |

The pages and reference labels are synthetic. The dataset contains eight admission notes, eight examinations, and eight operative notes. The seven fields cover age, sex, mechanism, fracture, vascular injury, amputation, and contamination.

## Results

| Configuration | Pages/min | Median batch time (s) | Peak allocated GPU memory (GiB) | Correct fields |
| --- | ---: | ---: | ---: | ---: |
| Eager, batch 1 | 4.06 | 14.87 | 17.24 | 149/168 |
| SDPA, batch 1 | 3.96 | 15.53 | 16.69 | 143/168 |
| FlashAttention-2, batch 1 | 3.91 | 15.68 | 16.55 | 143/168 |
| SDPA, batch 4 | 14.67 | 16.32 | 17.71 | 143/168 |
| FlashAttention-2, batch 4 | 15.97 | 15.02 | 17.16 | 149/168 |

Throughput uses the median of three 24-page pass times. Peak memory includes the model weights. A response that fails the JSON schema check counts as seven incorrect fields. At batch 4, FlashAttention-2 processed 8.9% more pages per minute than SDPA. The field score difference came from the JSON format of one page.

## Reproduce the GPU experiment

Run the commands from this folder in PowerShell. The measured setup used Windows, Python 3.11, an RTX 5090, PyTorch 2.11.0 with CUDA 13.0, and FlashAttention-2 2.8.3. Use the matching [Windows FlashAttention wheel for sm_120](https://github.com/PLISGOOD/flash-attention-windows-wheels/releases/tag/v2.8.3).

```powershell
py -3.11 -m venv .venv-gpu
$gpu = ".\.venv-gpu\Scripts\python.exe"
& $gpu -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0+cu130" "torchvision==0.26.0+cu130"
& $gpu -m pip install -r requirements-gpu.txt
& $gpu -m pip install --no-deps "https://github.com/PLISGOOD/flash-attention-windows-wheels/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu130torch2.11.0cxx11abiTRUE-cp311-cp311-win_amd64.whl"
& $gpu src/check_cuda.py
```

Download the pinned model snapshot (about 18 GB) once. If it is already cached, use the path to the cached snapshot instead. The full benchmark took about an hour on the test machine.

```powershell
$revision = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
$model = ".\models\$revision"
& ".\.venv-gpu\Scripts\hf.exe" download Qwen/Qwen3-VL-8B-Instruct --revision $revision --local-dir $model
& $gpu src/benchmark.py --model $model --output local/benchmark_reproduction.json
```

The benchmark uses the delivered images directly. It warms up each configuration, varies their order across rounds, and times each batch through GPU synchronization. Model loading, image preprocessing, and output parsing are outside the timed interval. Raw timings and responses are saved after each pass.

## Rebuild the report

Report generation uses the saved results and runs without a GPU. The default Chinese font is Windows SimHei. Use `--font` to pass another compatible Chinese TrueType font.

```powershell
py -3.11 -m venv .venv-report
$report = ".\.venv-report\Scripts\python.exe"
& $report -m pip install -r requirements-report.txt
& $report src/build_report.py --output local/Final_Project_Report.pdf
```

Pass `--results local/benchmark_reproduction.json` to typeset a report from a completed rerun. Measurements may vary with GPU load and software versions.
