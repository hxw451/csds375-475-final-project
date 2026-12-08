"""Time and score five attention and batch-size settings on 24 sample pages."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import flash_attn
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from dataset import PROMPT, load_pages, quality
from gpu_monitor import sample_utilization


PLANS = {
    'eager_1': ('eager', 1),
    'sdpa_1': ('sdpa', 1),
    'fa2_1': ('flash_attention_2', 1),
    'sdpa_4': ('sdpa', 4),
    'fa2_4': ('flash_attention_2', 4),
}
ROUND_ORDERS = [
    ['eager_1', 'sdpa_1', 'fa2_1', 'sdpa_4', 'fa2_4'],
    ['fa2_4', 'sdpa_4', 'fa2_1', 'sdpa_1', 'eager_1'],
    ['sdpa_4', 'fa2_1', 'eager_1', 'fa2_4', 'sdpa_1'],
]


def attention_context(backend):
    if backend == 'sdpa':
        # Allow SDPA to use either the memory-efficient kernel or the math implementation.
        return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority=True)
    return nullcontext()


def select_backend(model, backend):
    model.set_attn_implementation(backend)
    for config in (model.config.vision_config, model.config.text_config):
        if config._attn_implementation != backend:
            raise RuntimeError(
                f'Expected {backend} for {type(config).__name__}. Found {config._attn_implementation}.'
            )


def prepare(processor, samples):
    """Prepare one image and the same extraction prompt for each page in a batch."""
    messages = [[{'role': 'user', 'content': [
        {'type': 'image', 'image': image}, {'type': 'text', 'text': PROMPT},
    ]}] for image, _, _ in samples]
    return processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors='pt', return_dict=True, processor_kwargs={'padding': True},
    )


def transfer(batch):
    # Copy tensors to CUDA on each run. BatchFeature.to() would move the stored batch in place.
    return {
        key: tensor.to(device='cuda', dtype=torch.bfloat16)
        if tensor.is_floating_point() else tensor.to(device='cuda')
        for key, tensor in batch.items()
    }


def generate(model, processor, batch):
    inputs = transfer(batch)
    tokens = model.generate(
        **inputs, max_new_tokens=384, do_sample=False, use_cache=True,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    return tokens[:, inputs['input_ids'].shape[1]:]


def prefill_trace(model, batch):
    """Record which attention operators handle the image and prompt before decoding."""
    inputs = transfer(batch)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        model(**inputs, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
    return {event.key: event.count for event in trace.key_averages()
            if 'flash_attn' in event.key or 'attention' in event.key}


def save(output, report):
    tmp = output.with_suffix('.part')
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    tmp.replace(output)


@torch.inference_mode()
def run(args):
    samples = load_pages(args.data)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.tokenizer.padding_side = 'left'
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
        local_files_only=True, attn_implementation='flash_attention_2',
    ).eval()
    print('Model loaded on CUDA. Preparing page batches.', flush=True)
    prepared = {
        size: [prepare(processor, samples[start:start + size])
               for start in range(0, len(samples), size)]
        for size in (1, 4)
    }
    lengths = [batch.input_ids.shape[1] for batch in prepared[1]]
    assert lengths == [714] * 24, 'Expected 24 pages with 714 input tokens each. Check the model and data.'
    report = {
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'transformers': transformers.__version__, 'flash_attn': flash_attn.__version__,
        'gpu': torch.cuda.get_device_name(), 'model_snapshot': args.model.name,
        'pages': len(samples), 'prompt_tokens': lengths, 'repeats': len(ROUND_ORDERS),
        'round_orders': ROUND_ORDERS, 'runs': {},
    }
    for label, (backend, size) in PLANS.items():
        select_backend(model, backend)
        with attention_context(backend):
            ops = prefill_trace(model, prepared[size][0])
            if backend == 'flash_attention_2':
                assert ops.get('flash_attn::_flash_attn_varlen_forward') == 27, (
                    f'{label}: expected 27 variable-length FlashAttention calls. Found {ops}'
                )
                assert ops.get('flash_attn::_flash_attn_forward') == 36, (
                    f'{label}: expected 36 FlashAttention calls. Found {ops}'
                )
            if backend == 'sdpa':
                assert ops.get('aten::_scaled_dot_product_efficient_attention'), (
                    f'{label}: expected PyTorch memory-efficient attention in the trace. Found {ops}'
                )
            generate(model, processor, prepared[size][0])
            torch.cuda.synchronize()
        report['runs'][label] = {'profile_ops': ops, 'passes': []}
        print(f'{label}: attention check and warm-up complete.', flush=True)
    save(args.output, report)
    for round_index, order in enumerate(ROUND_ORDERS, 1):
        for label in order:
            backend, size = PLANS[label]
            select_backend(model, backend)
            times, texts, lengths, utilization = [], [], [], []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            print(f'Round {round_index}/{len(ROUND_ORDERS)}: running {label}', flush=True)
            with attention_context(backend), sample_utilization(utilization):
                for cpu_batch in prepared[size]:
                    start = perf_counter()
                    tokens = generate(model, processor, cpu_batch)
                    torch.cuda.synchronize()
                    times.append(perf_counter() - start)
                    lengths.extend(tokens.ne(processor.tokenizer.pad_token_id).sum(dim=1).tolist())
                    texts.extend(processor.batch_decode(tokens, skip_special_tokens=True))
                    del tokens
            assert len(texts) == len(samples), f'{label}: expected one response per page.'
            recorded = {
                'seconds': sum(times),
                'batch_seconds': times,
                'median_batch_seconds': median(times),
                'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
                'token_lengths': lengths,
                'gpu_utilization_samples': utilization,
                'quality': quality(samples, texts),
                'outputs': texts,
            }
            report['runs'][label]['passes'].append(recorded)
            save(args.output, report)
            tally = sum(entry['correct'] for entry in recorded['quality']['scores'].values())
            print(f'Round {round_index}: {label} finished all 24 pages in {recorded["seconds"]:.2f} s. '
                  f'Peak memory {recorded["peak_gib"]:.2f} GiB. {tally}/168 fields correct.', flush=True)
    report['complete'] = True
    save(args.output, report)
    print(f'Benchmark complete. Results saved to {args.output}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='local folder for the downloaded model weights')
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'data',
                        help='folder with reference.json and page images (default: data/)')
    parser.add_argument('--output', type=Path, required=True, help='new JSON file for timings and responses')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'{args.output} already exists. Choose a new file for --output.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args)
