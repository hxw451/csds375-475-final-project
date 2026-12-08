# FlashAttention and Batching for Chinese Document Extraction

Haotian Wu · CSDS 475 Final Project · Team 9

## Experiment

This project measures how attention backend and batch size affect a vision-language Transformer running Chinese document extraction. The 24 synthetic pages use admission, examination, and operative-note layouts. The generator stores reference values for age, sex, injury mechanism, fracture, vascular injury, amputation, and contamination. The prompt requests a value and a quote from the page for each field.

PyTorch runs Qwen3-VL-8B-Instruct with eager attention, scaled dot-product attention (SDPA), or FlashAttention-2 at batch 1. SDPA and FlashAttention-2 also run at batch 4. All five configurations use the same checkpoint, inputs, prompt, BF16 precision, greedy decoding, and KV caching. After warm-up, each configuration completes three timed passes, with a GPU synchronization at the end of each batch. The timer covers the transfer of prepared tensors to the GPU and generation. Model loading, preprocessing, and output parsing happen outside the timed interval.

Eager attention writes the full score matrix. FlashAttention-2 computes scores in tiles and maintains running softmax statistics across tiles, reducing data movement to and from GPU global memory. Batching lets several pages share the same weight reads within each generation step. KV caching reuses attention keys and values from earlier tokens in the same response.

## Results

| Configuration | Pages/min | Median batch time (s) | Peak allocated GPU memory (GiB) | Correct fields |
| --- | ---: | ---: | ---: | ---: |
| Eager, batch 1 | 4.06 | 14.87 | 17.24 | 149/168 |
| SDPA, batch 1 | 3.96 | 15.53 | 16.69 | 143/168 |
| FlashAttention-2, batch 1 | 3.91 | 15.68 | 16.55 | 143/168 |
| SDPA, batch 4 | 14.67 | 16.32 | 17.71 | 143/168 |
| FlashAttention-2, batch 4 | 15.97 | 15.02 | 17.16 | 149/168 |

Throughput uses the median of three 24-page pass times. Peak memory includes the model weights. A response that fails the JSON schema check counts as seven incorrect fields. The results JSON stores accuracy counts and macro-F1 for each field.

At batch 1, FlashAttention-2 used 0.69 GiB less peak memory than eager attention, and eager finished each page sooner. Batching gave the largest throughput gain. At batch 4, FlashAttention-2 processed 8.9% more pages per minute than SDPA. The profiler confirmed that FlashAttention ran in the vision encoder and language prefill. The SDPA configuration used PyTorch's math backend for language prefill.

FlashAttention-2 at batch 4 matched all 24 eager responses. Its six-field advantage over SDPA at batch 4 came from one page where SDPA returned unknown values in the wrong JSON format. On another page, every configuration used “no fracture” as evidence that amputation was absent. The page left amputation unmentioned. These results describe one model and GPU on controlled synthetic pages. Accuracy on real scans remains open.

## Files

| Path | Contents |
| --- | --- |
| [report/Final_Project_Report.pdf](report/Final_Project_Report.pdf) | Three-page report with figures, field-level results, and references |
| [data/Synthetic_Pages.pdf](data/Synthetic_Pages.pdf) | Browse all 24 synthetic pages |
| `data/pages/` and [data/reference.json](data/reference.json) | Exact PNG inputs in benchmark order, field labels, and source lines |
| [results/benchmark.json](results/benchmark.json) | Three passes per configuration, with timings, memory, profiler counts, and generated responses |
| [src/benchmark.py](src/benchmark.py) | Runs all five configurations and checks prefill operators |
| [src/dataset.py](src/dataset.py) | Synthetic page generator, prompt, JSON validation, and scoring |
| [src/check_cuda.py](src/check_cuda.py) | Checks BF16 FlashAttention-2 output against PyTorch's math backend |
| [src/verify_results.py](src/verify_results.py) | Recomputes extraction scores and summarizes recorded timings without a GPU |
| [src/build_report.py](src/build_report.py) | Rebuilds the report from the benchmark record |

## Verify the results or rebuild the report

The saved runs can be checked with Python on a CPU. Clone the repository, then run the following commands in its root directory. The last command rebuilds the PDF from the same JSON. It uses Windows SimHei by default. On other systems, pass a Chinese TrueType font to `--font`.

```powershell
uv venv --python 3.11 .venv-report
$report = ".\.venv-report\Scripts\python.exe"
uv pip install --python $report -r requirements-report.txt
& $report src/verify_results.py
& $report src/build_report.py --output local/Final_Project_Report.pdf
```

## Reproduce the GPU experiment

The measured setup used Windows, Python 3.11.14, an RTX 5090, PyTorch 2.11.0 with CUDA 13.0, and FlashAttention-2 2.8.3. The commands below use [uv](https://docs.astral.sh/uv/getting-started/installation/) and the matching [Windows wheel for sm_120](https://github.com/PLISGOOD/flash-attention-windows-wheels/releases/tag/v2.8.3). The model requires about 18 GB of download space and peaked at 17.71 GiB of allocated GPU memory, plus CUDA and display overhead.

```powershell
uv venv --python 3.11.14 .venv-gpu
$gpu = ".\.venv-gpu\Scripts\python.exe"
uv pip install --python $gpu --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0+cu130" "torchvision==0.26.0+cu130"
uv pip install --python $gpu -r requirements-gpu.txt
uv pip install --python $gpu --no-deps "https://github.com/PLISGOOD/flash-attention-windows-wheels/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu130torch2.11.0cxx11abiTRUE-cp311-cp311-win_amd64.whl"
& $gpu src/check_cuda.py
```

Download the pinned model snapshot once. A cached copy of the same revision also works. The full benchmark took about an hour on the test machine.

```powershell
$revision = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
$model = ".\models\$revision"
& ".\.venv-gpu\Scripts\hf.exe" download Qwen/Qwen3-VL-8B-Instruct --revision $revision --local-dir $model
& $gpu src/benchmark.py --model $model --output local/benchmark_reproduction.json
& $gpu src/verify_results.py --results local/benchmark_reproduction.json
```

The benchmark uses the delivered images directly, varies configuration order across rounds, and saves the raw timings and responses after each pass. Timings vary with GPU load and software versions. The report describes the recorded RTX 5090 runs.

AI assistance was used for experiment design, coding, and report preparation.
