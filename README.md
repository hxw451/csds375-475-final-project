# FlashAttention and Batching for Chinese Document Extraction

Haotian Wu · CSDS 475 Final Project · Team 9

This project compares PyTorch inference speed, GPU memory use, and extraction accuracy on 24 synthetic Chinese medical document pages. The model is Qwen3-VL-8B-Instruct, a vision-language Transformer. Running four pages together produced the largest throughput gain.

## Experiment

The 24 pages include eight admission notes, eight examination notes, and eight operative notes. The prompt asks the model for seven field values and a quote from the page to support each one. It uses `unknown` for information the page leaves out or makes unclear. [Browse the sample pages](data/Synthetic_Pages.pdf).

A batch is the set of pages processed in one generation call. I tested eager attention, scaled dot-product attention (SDPA), and FlashAttention-2 with one page per batch. I also tested SDPA and FlashAttention-2 with four pages per batch. Each configuration used the same model weights, pages, prompt, bfloat16 precision, and greedy decoding settings.

Eager attention creates the full matrix of attention scores. FlashAttention-2 computes the scores in tiles and updates the softmax across tiles, reducing transfers to and from GPU global memory. Batching lets several pages use the same weights in one matrix operation. A key-value (KV) cache reuses the keys and values calculated for earlier tokens in each response.

After warm-up, each configuration processed all 24 pages three times. The program times each batch from input transfer to the end of GPU generation. Model loading, image preprocessing, and response parsing happen outside this interval.

## Results

| Configuration | Pages per minute | Median seconds per batch | Peak GPU memory (GiB) | Correct fields |
| --- | ---: | ---: | ---: | ---: |
| Eager, batch 1 | 4.06 | 14.87 | 17.24 | 149/168 |
| SDPA, batch 1 | 3.96 | 15.53 | 16.69 | 143/168 |
| FlashAttention-2, batch 1 | 3.91 | 15.68 | 16.55 | 143/168 |
| SDPA, batch 4 | 14.67 | 16.32 | 17.71 | 143/168 |
| FlashAttention-2, batch 4 | 15.97 | 15.02 | 17.16 | 149/168 |

Pages per minute comes from the median time to process all 24 pages. Seconds per batch measures how long it takes to finish one group of one or four pages. Peak memory is the most memory PyTorch had allocated during the three runs, including the model weights.

- With FlashAttention-2, a batch of four pages took about as long as a batch of one. At batch size 4, FlashAttention-2 processed 8.9% more pages per minute than SDPA.
- At batch size 1, eager attention finished each page sooner. FlashAttention-2 used 0.69 GiB less peak memory. Profiling the initial forward pass confirmed FlashAttention-2 ran in the vision encoder and as the language model first processed the prompt. SDPA used PyTorch's math implementation for that part of the language model.
- The final pass scored 168 field values per configuration. A response in the wrong JSON format counts as seven incorrect values. At batch size 4, the two methods returned identical text on 23 pages. On the remaining page, SDPA used plain strings for unknown values and failed the format check. FlashAttention-2 got six fields right and matched all 24 eager responses.

These measurements cover one model and GPU on synthetic pages. The report includes a second error example, a breakdown of the extraction scores, and figures for the GPU measurements. [Read the three-page report](report/Final_Project_Report.pdf).

## Check the saved results

From the repository root, run these PowerShell commands to check the saved results on a CPU. The script recomputes the extraction scores and adds the batch times to check the total for each pass. [Install uv](https://docs.astral.sh/uv/getting-started/installation/).

```powershell
uv venv --python 3.11 .venv-report
$report = ".\.venv-report\Scripts\python.exe"
uv pip install --python $report -r requirements-report.txt
& $report src/verify_results.py
```

The same environment can rebuild the PDF. The script uses Windows SimHei for the Chinese quote in Figure 1. If SimHei is unavailable, pass the path to a Chinese TrueType font with `--font`.

```powershell
& $report src/build_report.py --output local/Final_Project_Report.pdf
```

## Rerun the GPU benchmark

The timing setup used Windows, Python 3.11.14, an RTX 5090, PyTorch 2.11.0 with CUDA 13.0, and FlashAttention-2 2.8.3. The model download is about 18 GB. PyTorch reported a peak of 17.71 GiB. The system also needs GPU memory for CUDA and the display.

### 1. Install and check FlashAttention-2

These commands install PyTorch and the matching FlashAttention-2 wheel for this Windows setup. `check_cuda.py` compares the CUDA kernel's output with PyTorch's math implementation. [Windows wheel release](https://github.com/PLISGOOD/flash-attention-windows-wheels/releases/tag/v2.8.3).

```powershell
uv venv --python 3.11.14 .venv-gpu
$gpu = ".\.venv-gpu\Scripts\python.exe"
uv pip install --python $gpu --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0+cu130" "torchvision==0.26.0+cu130"
uv pip install --python $gpu -r requirements-gpu.txt
uv pip install --python $gpu --no-deps "https://github.com/PLISGOOD/flash-attention-windows-wheels/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu130torch2.11.0cxx11abiTRUE-cp311-cp311-win_amd64.whl"
& $gpu src/check_cuda.py
```

### 2. Get the model and run all five configurations

Download the specified revision once. If you already have that revision, point `$model` to the local model folder. The full run took about an hour on the RTX 5090. It saves to a new file after each pass.

```powershell
$revision = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
$model = ".\models\$revision"
& ".\.venv-gpu\Scripts\hf.exe" download Qwen/Qwen3-VL-8B-Instruct --revision $revision --local-dir $model
& $gpu src/benchmark.py --model $model --output local/benchmark_reproduction.json
& $gpu src/verify_results.py --results local/benchmark_reproduction.json
```

## Files

| File or folder | Contents |
| --- | --- |
| [Report PDF](report/Final_Project_Report.pdf) | Three-page report with figures and references |
| [Sample pages PDF](data/Synthetic_Pages.pdf) | The 24 synthetic pages in reading order |
| [Page images](data/pages) and [reference labels](data/reference.json) | The actual PNG inputs, the correct field values, and the lines used to label each page |
| [Benchmark record](results/benchmark.json) | Results for all five configurations, including batch times and the model's responses |
| [Benchmark](src/benchmark.py) and [CUDA check](src/check_cuda.py) | Run the experiment and check the FlashAttention-2 kernel |
| [Dataset and scoring](src/dataset.py) | Page generator, extraction prompt, and scoring rules |
| [Result check](src/verify_results.py) and [report builder](src/build_report.py) | Check the saved scores or rebuild the PDF |

In the benchmark record, `runs` contains five configurations. For example, `fa2_4` means FlashAttention-2 with four pages per batch. Each configuration has three entries under `passes`. The responses in `outputs` follow the order in `data/reference.json`. The `profile_ops` counts identify the attention kernels observed during the initial forward pass.

AI assistance was used for experiment design, coding, and report preparation.
