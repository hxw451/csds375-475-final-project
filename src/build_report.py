"""Build the three-page report and its figures from the saved benchmark runs."""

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
    ax.tick_params(axis='both', length=0, labelsize=10, colors='#374151')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(2.5, linewidth=.8, color='#cbd4dc')


def performance_plot(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.02))
    fig.subplots_adjust(left=.24, right=.975, top=.86, bottom=.12, wspace=.19)
    for ax, metric, axis_title in [(axes[0], 'rate', 'Pages per minute'),
                                   (axes[1], 'batch', 'Seconds per batch')]:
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
            ax.text(label_at+high*.024, i, f'{value:.2f}', va='center', fontsize=10)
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
            ('correct', '#176661', 'Correct value'),
            ('value_errors', '#edaa8c', 'Wrong value'),
            ('schema_errors', '#d5dce1', 'Fields from a rejected response'),
        ]:
            value = row[metric]
            ax.barh(i, value, left=left, color=color, height=.56, label=name if i == 0 else None)
            if value:
                ax.text(left+value/2, i, str(value), ha='center', va='center',
                        color='white' if metric == 'correct' else '#192333', fontsize=10)
            left += value
        ax.text(171, i, f'{row["accuracy"]:.1%}', va='center', fontsize=10)
    ax.set(xlim=(0, 186), ylim=(4.65,-.65), xticks=[0, 42, 84, 126, 168])
    ax.set_yticks(range(5), [r['name'] for r in rows])
    ax.set_xlabel('Number of fields (168 per configuration)', fontsize=10)
    style_axis(ax)
    ax.legend(loc='lower left', bbox_to_anchor=(-.008, 1.04), ncol=3,
              frameon=False, borderaxespad=0, fontsize=10)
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
    p('I tested how the attention method and batch size affect Qwen3-VL-8B-Instruct [1], a vision-language Transformer. The model reads a document image and returns structured fields. I measured throughput, time per batch, peak GPU memory, and extraction accuracy.')
    p('The 24 synthetic Chinese pages include eight admission notes, eight examination notes, and eight operative notes. The text drawn on each page supplies the reference values for age, sex, injury mechanism, fracture, vascular injury, amputation, and contamination. Some pages were blurred or rotated slightly.')
    p('Figure 1. A sample page and the expected response', label)
    example = [
        Paragraph('<b>Recorded fields</b>', small),
        Paragraph('Age 32 · Female · Cut injury<br/>Fracture present · Amputation absent<br/>Contamination present', small),
        Paragraph('<b>Example JSON entry for fracture</b>', small),
        Paragraph('<font name="Courier" size="9">{"fracture": {"v": "yes",<br/> "e": "<font name="ChineseExample">可见骨折</font>"}}</font>', small),
        Paragraph('Each field has a value (<b>v</b>) and a quote from the page (<b>e</b>). This page omits vascular injury. For that field, the value is <b>unknown</b> and the quote is empty.', small),
    ]
    sample = Table([[sample_excerpt(ROOT / 'data/pages/page_01.png'), example]], colWidths=[244, 250], hAlign='LEFT')
    sample.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),
                                ('LEFTPADDING',(0,0),(0,0),0),
                                ('TOPPADDING',(0,0),(-1,-1),0)]))
    story.append(sample)
    p('Synthetic admission note (page 01). Each benchmark image is 672 × 896 pixels.', small)
    h('2. Implementation')
    p('Hugging Face Transformers prepares the inputs and PyTorch runs the model. A batch is the group of pages sent to one generation call. I tested eager attention, scaled dot-product attention (SDPA), and FlashAttention-2 with one page per batch, then compared SDPA and FlashAttention-2 with four. The five configurations used the same model weights, prompt, bfloat16 precision, and greedy decoding settings. Each page had 714 input tokens and a limit of 384 generated tokens.')
    p('For <i>L</i> tokens, eager self-attention stores an <i>L</i> × <i>L</i> score matrix per head. FlashAttention-2 computes scores in tiles and updates the softmax across tiles [3]. Skipping the full matrix in GPU global memory increases arithmetic intensity, the amount of work per byte moved in the roofline model [2].')

    story.append(PageBreak())
    h('3. Performance')
    p('After warm-up, I ran each configuration three times on the same pages, varying the order across rounds. I started timing each batch before transferring the inputs and waited for the GPU to finish before stopping the timer. Model loading, image preprocessing, and response parsing took place outside this interval.')
    with TemporaryDirectory() as tmp:
        perf_path, quality_path = [Path(tmp)/name for name in ('perf.png', 'quality.png')]
        performance_plot(rows, perf_path)
        quality_plot(rows, quality_path)
        p('Figure 2. Speed by attention method and batch size', label)
        story.append(Image(str(perf_path), width=504, height=155))
        p('The left panel uses the median time to process all 24 pages. The thin lines show the range across three runs. The right panel shows the median time to finish one batch of one or four pages.', small)
        p('Table 1. Time for 24 pages and GPU use', label)
        story.append(table(
            ['Configuration', 'Seconds for 24 pages<br/>Median (range)', 'Peak GPU<br/>memory (GiB)', 'Mean GPU<br/>utilization'],
            [[row['name'], f'{median(row["seconds"]):.1f} ({min(row["seconds"]):.1f} to {max(row["seconds"]):.1f})',
              f'{row["memory"]:.2f}', f'{row["util"]:.0f}%' if row['util'] is not None else 'Unavailable']
             for row in rows],
            [155, 134, 115, 100],
        ))
        story.append(Spacer(1, 4))
        p('Peak memory is the most memory PyTorch had allocated in the three runs, including model weights. Utilization covers the whole GPU, including activity from other programs.', small)
        h('Batching and attention')
        p('Batching gave the largest throughput gain. With FlashAttention-2, four pages finished in about 15 seconds, close to the time for one page. Batching lets several pages use the same weights in one matrix operation. In all five configurations, a key-value cache reused attention keys and values from earlier tokens in each response [2].')
        p(f'With one page at a time, FlashAttention-2 used {eager["memory"]-fa1["memory"]:.2f} GiB less peak memory and took slightly longer than eager attention. With four pages at a time, FlashAttention-2 processed {(fa4["rate"]/sdpa4["rate"]-1)*100:.1f}% more pages per minute than SDPA.')
        p('The profiler confirmed that FlashAttention-2 ran in the vision encoder and when the language model first processed the prompt. SDPA used PyTorch\'s math implementation for that part of the language model [4].')
        p(f'RTX 5090 on Windows · PyTorch {result["torch"]} · CUDA {result["cuda"]} · Transformers {result["transformers"]} · flash-attn {result["flash_attn"]} [5]', small)

        story.append(PageBreak())
        h('4. Extraction quality')
        p('I scored seven fields on each of the 24 pages in the final pass. If a response failed the JSON format check, all seven fields counted as incorrect.')
        p('Figure 3. Correct fields and errors by configuration', label)
        story.append(Image(str(quality_path), width=504, height=139))
        p('Table 2. Response format, field scores, and agreement with eager attention', label)
        story.append(table(
            ['Configuration', 'Valid format<br/>(of 24)', 'Mean field<br/>F1',
             'Correct with<br/>source quote', 'Exact text matches<br/>to eager (of 24)'],
            [[row['name'], row['valid'], f'{row["f1"]:.3f}',
              f'{row["quote_matches"]}/{row["known"]}', row['text_matches']] for row in rows],
            [145, 70, 82, 96, 111],
        ))
        story.append(Spacer(1, 4))
        p('I averaged F1 across the reference classes for each field, then averaged the seven field scores. Each exact age is a class. The quote column counts correct known values with a quote found in the page’s reference text (126 known values).', small)
        stability = ('Each configuration returned the same text on all three passes.'
                     if all(row['same_outputs_each_pass'] for row in rows)
                     else 'At least one configuration produced different responses across passes.')
        final_sdpa4 = result['runs']['sdpa_4']['passes'][-1]['outputs']
        final_fa4 = result['runs']['fa2_4']['passes'][-1]['outputs']
        changed = [i for i, (a,b) in enumerate(zip(final_sdpa4, final_fa4)) if a != b]
        if changed == [3] and '"age": "unknown"' in final_sdpa4[3] and fa4['valid'] > sdpa4['valid']:
            correct_on_page = fa4['correct'] - sdpa4['correct']
            p('Only page 04 differed at batch size 4. SDPA wrote <font name="Courier" size="9">"age": "unknown"</font>, '
              'which failed the format check. The format requires a value and quote in every field. '
              f'FlashAttention-2 passed the check and got {correct_on_page} of the 7 fields right.')
        else:
            p(stability)
        if all('未见骨折' in result['runs'][key]['passes'][-1]['outputs'][4] and row['unknown_to_no'] == 1
               for key, row in runs.items()):
            p('On page 05, all five configurations used “no fracture” to mark amputation as absent. The page left amputation unmentioned, so the correct value was unknown.')
        h('5. Conclusion')
        p('FlashAttention-2 with four pages per batch gave the highest throughput and matched all 24 eager responses. Eager attention finished a single page sooner. The results cover one model and GPU on synthetic pages. Accuracy on real scans remains open.')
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
    parser.add_argument('--results', type=Path, default=ROOT / 'results/benchmark.json',
                        help='saved benchmark JSON (default: results/benchmark.json)')
    parser.add_argument('--output', type=Path, required=True, help='path for the completed PDF')
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/simhei.ttf'),
                        help='Chinese TrueType font for Figure 1 (default: Windows SimHei)')
    args = parser.parse_args()
    build(args.results, args.output, args.font)
