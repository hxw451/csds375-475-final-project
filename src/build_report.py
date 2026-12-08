"""Build the revised course report from the same-environment GPU measurements."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from matplotlib.ticker import MaxNLocator
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from report_layout import body, footer, heading, label, plt, sample_excerpt, small, table, title


ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    'eager_1': 'Eager · batch 1',
    'sdpa_1': 'SDPA · batch 1',
    'fa2_1': 'FlashAttention-2 · batch 1',
    'sdpa_4': 'SDPA · batch 4',
    'fa2_4': 'FlashAttention-2 · batch 4',
}
COLORS = ['#64748b', '#84a1ac', '#1f7770', '#84a1ac', '#1f7770']


def summary(result):
    assert result['complete'] and result['pages'] == 24 and result['repeats'] == 3
    base_text = result['runs']['eager_1']['passes'][-1]['outputs']
    summaries = {}
    for key in NAMES:
        passes = result['runs'][key]['passes']
        assert len(passes) == result['repeats']
        assert all(len(row['outputs']) == 24 for row in passes)
        seconds = [row['seconds'] for row in passes]
        batches = [t for row in passes for t in row['batch_seconds']]
        util = [u for row in passes for u in row['gpu_utilization_samples']]
        quality = passes[-1]['quality']
        scores = list(quality['scores'].values())
        correct = sum(score['correct'] for score in scores)
        summaries[key] = {
            'name': NAMES[key], 'seconds': seconds, 'rate': 1440/median(seconds),
            'rates': [1440/t for t in seconds], 'batch': median(batches),
            'memory': max(row['peak_gib'] for row in passes),
            'util': mean(util) if util else None, 'valid': quality['valid'],
            'correct': correct, 'accuracy': correct/168,
            'schema_errors': (24-quality['valid'])*7,
            'value_errors': quality['valid']*7-correct,
            'f1': mean(score['macro_f1'] for score in scores),
            'unknown_to_no': sum(score['unknown_to_no'] for score in scores),
            'quote_matches': quality['match_with_evidence'],
            'known': quality['known_fields'],
            'text_matches': sum(a == b for a,b in zip(passes[-1]['outputs'], base_text)),
            'tokens': median(passes[-1]['token_lengths']),
            'scores': quality['scores'],
            'same_outputs_each_pass': all(row['outputs'] == passes[-1]['outputs'] for row in passes),
        }
    return summaries


def style_axis(ax):
    ax.grid(axis='x', color='#e0e7eb', linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', length=0, labelsize=9, colors='#374151')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(2.5, linewidth=.8, color='#cbd4dc')


def performance_plot(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.02))
    fig.subplots_adjust(left=.24, right=.975, top=.86, bottom=.12, wspace=.19)
    for ax, metric, axis_title in [(axes[0], 'rate', 'Throughput (pages/min)'),
                                   (axes[1], 'batch', 'Batch completion (s)')]:
        values = [row[metric] for row in rows]
        high = max(max(row['rates']) for row in rows) if metric == 'rate' else max(values)
        for i, (row, value) in enumerate(zip(rows, values)):
            ax.barh(i, value, color=COLORS[i], height=.56)
            label_at = value
            if metric == 'rate':
                low, upper = min(row['rates']), max(row['rates'])
                ax.errorbar(value, i, xerr=[[value-low], [upper-value]], capsize=2,
                            fmt='none', ecolor='#192333', lw=1.1)
                label_at = upper
            ax.text(label_at+high*.024, i, f'{value:.2f}', va='center', fontsize=9)
        ax.set_title(axis_title, fontsize=11, fontweight='bold', loc='left', pad=8)
        ax.set(xlim=(0, high*1.2), ylim=(4.62, -.62))
        ax.set_yticks(range(5), [r['name'] for r in rows] if ax is axes[0] else ['']*5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        style_axis(ax)
    fig.savefig(path, dpi=240, facecolor='white')
    plt.close(fig)


def quality_plot(rows, path):
    fig, ax = plt.subplots(figsize=(9.8, 2.7))
    fig.subplots_adjust(left=.24, right=.95, top=.78, bottom=.18)
    for i, row in enumerate(rows):
        left = 0
        for metric, color, name in [
            ('correct', '#176661', 'Correct field'),
            ('value_errors', '#bd714f', 'Wrong value on valid page'),
            ('schema_errors', '#d5dce1', 'Fields on schema-invalid page'),
        ]:
            value = row[metric]
            ax.barh(i, value, left=left, color=color, height=.56, label=name if i == 0 else None)
            if metric == 'correct' or value >= 10:
                ax.text(left+value/2, i, str(value), ha='center', va='center',
                        color='white' if metric == 'correct' else '#192333', fontsize=9)
            left += value
        ax.text(171, i, f'{row["accuracy"]:.1%}', va='center', fontsize=9)
    ax.set(xlim=(0, 186), ylim=(4.65,-.65), xticks=[0, 42, 84, 126, 168])
    ax.set_yticks(range(5), [r['name'] for r in rows])
    ax.set_xlabel('Field values across 24 pages', fontsize=9)
    style_axis(ax)
    ax.legend(loc='lower left', bbox_to_anchor=(-.008, 1.04), ncol=3,
              frameon=False, borderaxespad=0, fontsize=8.5)
    fig.savefig(path, dpi=240, facecolor='white')
    plt.close(fig)


def build(results_path, output_path, font_path):
    result = json.loads(results_path.read_text(encoding='utf8'))
    runs = summary(result)
    rows = list(runs.values())
    eager, _, fa1, sdpa4, fa4 = rows
    story = []
    pdfmetrics.registerFont(TTFont('ChineseExample', str(font_path)))

    def p(text, style=body):
        story.append(Paragraph(text, style))

    def h(text):
        p(text, heading)

    p('CASE WESTERN RESERVE UNIVERSITY  /  CSDS 375/475', label)
    p('FlashAttention and Batching for Chinese Document Extraction', title)
    p('Haotian Wu  |  CSDS 475 · Team 9  |  December 2026', small)
    h('1. Task and data')
    p('This project uses Qwen3-VL-8B-Instruct [1], a vision-language Transformer, to extract fields from 24 synthetic Chinese medical document images. The benchmark varies the attention backend and batch size and records runtime, peak GPU memory, and extraction accuracy.')
    p('The images fall into three groups of eight: admission notes, examinations, and operative notes. Their lines are shuffled, and some images have mild blur or rotation. The text used to draw each page supplies the reference values for age, sex, injury mechanism, fracture, vascular injury, amputation, and contamination.')
    p('Figure 1. Example input and extraction format', label)
    example = [
        Paragraph('<b>Recorded fields</b>', small),
        Paragraph('Age 32 · Female · Cut injury<br/>Fracture present · Amputation absent<br/>Contamination present', small),
        Paragraph('<b>Expected JSON for fracture</b>', small),
        Paragraph('<font name="Courier" size="9">{"fracture": {"v": "yes",<br/> "e": "<font name="ChineseExample">可见骨折</font>"}}</font>', small),
        Paragraph('The prompt asks for a value and a source quote for each field. This page has no entry for vascular injury, so the value is <b>unknown</b> and the quote is empty.', small),
    ]
    sample = Table([[sample_excerpt(ROOT / 'data/pages/page_01.png'), example]], colWidths=[244, 250], hAlign='LEFT')
    sample.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),
                                ('LEFTPADDING',(0,0),(0,0),0),
                                ('TOPPADDING',(0,0),(-1,-1),0)]))
    story.append(sample)
    p('Excerpt from synthetic page 01. All images are 672 × 896 pixels.', small)
    h('2. Implementation')
    p('Hugging Face Transformers prepares the inputs and PyTorch runs inference. Each batch passes one or four pages to a single generation call. Eager, scaled dot-product attention (SDPA), and FlashAttention-2 run at batch 1. SDPA and FlashAttention-2 also run at batch 4. All runs use the same checkpoint and prompt, 714 input tokens per page, BF16, greedy decoding, KV caching, and a 384-token generation limit.')
    p('For a sequence of length <i>L</i>, eager self-attention writes an <i>L</i> × <i>L</i> score matrix per head. FlashAttention-2 computes scores in tiles and updates softmax statistics as it goes [3]. Avoiding the full matrix in global memory reduces traffic and increases arithmetic intensity, the ratio of operations to bytes moved in the roofline model [2]. The experiment used a Windows build for the RTX 5090 [5].')

    story.append(PageBreak())
    h('3. Performance')
    p('After warm-up, each configuration completed three timed passes. The configuration order varied across rounds. The timer starts before the prepared tensors move to CUDA and stops after GPU synchronization. Model loading, preprocessing, and parsing are outside that interval. The final synchronization makes the CPU wait for GPU work to finish.')
    with TemporaryDirectory() as tmp:
        perf_path, quality_path = [Path(tmp)/name for name in ('perf.png', 'quality.png')]
        performance_plot(rows, perf_path)
        quality_plot(rows, quality_path)
        p('Figure 2. Throughput and wait for a complete batch', label)
        story.append(Image(str(perf_path), width=504, height=155))
        p('Throughput uses the median time to process all 24 pages. Whiskers show the range of rates across three passes. The right panel shows the median time to finish one batch.', small)
        p('Table 1. Full-pass time and GPU resource use', label)
        story.append(table(
            ['Configuration','24 pages, s<br/>Median (range)','Peak allocated GiB','Mean GPU use'],
            [[row['name'], f'{median(row["seconds"]):.1f} ({min(row["seconds"]):.1f}–{max(row["seconds"]):.1f})',
              f'{row["memory"]:.2f}', f'{row["util"]:.0f}%' if row['util'] is not None else 'Unavailable']
             for row in rows],
            [155, 134, 115, 100],
        ))
        story.append(Spacer(1, 4))
        p('Peak CUDA allocation includes model weights. NVML reports device-wide GPU activity, including desktop use.', small)
        h('Effects of attention backend and batch size')
        p(f'At batch 1, FlashAttention-2 saved {eager["memory"]-fa1["memory"]:.2f} GiB of peak memory compared with eager attention and took slightly longer. At batch 4, it processed {(fa4["rate"]/sdpa4["rate"]-1)*100:.1f}% more pages per minute than SDPA. The profiler showed FlashAttention calls in the vision encoder and language prefill. With SDPA, language prefill used the math backend [4].')
        p('With FlashAttention-2, batches of one and four both took about 15 seconds. Batching lets the same weights serve more inputs in each matrix operation. KV caching reuses past keys and values within each response [2]. Tokens within a response still arrive one at a time, while several pages can advance together.')
        p(f'Windows · RTX 5090 · PyTorch {result["torch"]} · CUDA {result["cuda"]} · Transformers {result["transformers"]} · flash-attn {result["flash_attn"]}', small)

        story.append(PageBreak())
        h('4. Extraction quality')
        p('I scored 168 values per configuration in the final pass. A page that failed JSON schema validation counts as seven incorrect fields.')
        p('Figure 3. Field accuracy and sources of error', label)
        story.append(Image(str(quality_path), width=504, height=139))
        p('Table 2. Output format, field F1, and source quotes', label)
        story.append(table(
            ['Configuration','Valid JSON<br/>(of 24)','Mean field<br/>macro-F1',
             'Correct with<br/>source quote','Exact text match<br/>to eager (of 24)'],
            [[row['name'], row['valid'], f'{row["f1"]:.3f}',
              f'{row["quote_matches"]}/{row["known"]}', row['text_matches']] for row in rows],
            [145, 70, 82, 96, 111],
        ))
        story.append(Spacer(1, 4))
        p('F1 averages across reference classes within each field, then across fields. Age uses exact ages as classes. A quote match requires a correct known value and a quote found in the rendered text.', small)
        stability = ('Each configuration returned the same text on all three passes.'
                     if all(row['same_outputs_each_pass'] for row in rows)
                     else 'At least one configuration produced different responses across passes.')
        final_sdpa4 = result['runs']['sdpa_4']['passes'][-1]['outputs']
        final_fa4 = result['runs']['fa2_4']['passes'][-1]['outputs']
        changed = [i for i, (a,b) in enumerate(zip(final_sdpa4, final_fa4)) if a != b]
        if changed == [3] and '"age": "unknown"' in final_sdpa4[3]:
            p('At batch 4, only page 04 differed. The SDPA response failed the schema check because it used bare strings for unknown fields. FlashAttention-2 used the required JSON objects.')
        else:
            p(stability)
        if all('未见骨折' in result['runs'][key]['passes'][-1]['outputs'][4] and row['unknown_to_no'] == 1
               for key, row in runs.items()):
            p('On page 05, all configurations used “no fracture” as evidence that amputation was absent. The page left amputation unmentioned.')
        h('5. Conclusion')
        p(f'Batching gave the largest throughput gain. FlashAttention-2 at batch 4 processed {fa4["rate"]:.2f} pages/min and matched the eager baseline on all 24 responses. Eager attention had the shortest single-page latency. The measurements describe one model and GPU on controlled synthetic pages. Extraction accuracy on real scans remains open.')
        h('References')
        reference_style = type(small)('references', parent=small, leading=10.5, spaceAfter=3)
        for reference in [
            '[1] Qwen Team. <link href="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct">Qwen3-VL-8B-Instruct model card</link>.',
            '[2] Case Western Reserve University (2026). CSDS 375/475 course materials.',
            '[3] Dao, T. (2023). <i>FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.</i> <link href="https://arxiv.org/abs/2307.08691">arXiv:2307.08691</link>.',
            '[4] PyTorch. <link href="https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html">Scaled dot-product attention API documentation</link>.',
            '[5] PLISGOOD. <link href="https://github.com/PLISGOOD/flash-attention-windows-wheels/releases/tag/v2.8.3">FlashAttention 2.8.3 Windows build for sm_120</link>.',
        ]:
            p(reference, reference_style)
        p('AI assistance was used for experiment design, coding, and report preparation.', reference_style)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(str(output_path), pagesize=(612,792), leftMargin=48,
                                rightMargin=48, topMargin=42, bottomMargin=50,
                                title='FlashAttention and Batching for Chinese Document Extraction',
                                author='Haotian Wu')
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/benchmark.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/simhei.ttf'))
    args = parser.parse_args()
    build(args.results, args.output, args.font)
