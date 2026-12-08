"""Create and load synthetic document pages, and score the model's responses."""

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


FIELDS = ('age', 'sex', 'mechanism', 'fracture', 'vascular', 'amputation', 'contamination')
MECHANISMS = [('crush', '重物挤压'), ('fall', '跌倒受伤'), ('cut', '刀具割伤'),
              ('traffic', '交通事故'), ('unknown', '')]
FINDINGS = {
    'fracture': ('可见骨折', '未见骨折'),
    'vascular': ('存在血管损伤', '未见血管损伤'),
    'amputation': ('存在创伤性离断', '无创伤性离断'),
    'contamination': ('伤口有明显污染', '伤口无明显污染'),
}
PROMPT = ('只根据这张中文记录图提取信息。未写明或无法判断填 unknown，不能当作 no。'
          '返回一个 JSON 对象，包含 age（整数或 unknown）、sex（male/female/unknown）、'
          'mechanism（crush/fall/cut/traffic/unknown）、fracture、vascular、amputation、'
          'contamination（后四项各为 yes/no/unknown）。每个键的值是含 v 和 e 的对象，'
          'v 为字段值，e 为图中最短原文证据（unknown 时为空字符串）。不要解释。')


def make_pages(font_path):
    """Draw 24 synthetic pages and return their reference values and source lines."""
    rng = random.Random(375)
    samples = []
    font = ImageFont.truetype(font_path, 23)
    title_font = ImageFont.truetype(font_path, 32)
    for i in range(24):
        title = ('入院记录', '专科查体', '手术记录')[i // 8]
        labels = {'age': rng.randrange(18, 79), 'sex': rng.choice(('male', 'female'))}
        for key in ('age', 'sex'):
            if rng.random() < 0.15:
                labels[key] = 'unknown'
        mech, phrase = rng.choice(MECHANISMS)
        labels['mechanism'] = mech
        lines = []
        if labels['age'] != 'unknown':
            lines.append(f'年龄：{labels["age"]} 岁')
        if labels['sex'] != 'unknown':
            lines.append('性别：' + ('男' if labels['sex'] == 'male' else '女'))
        if phrase:
            lines.append('受伤经过：' + phrase)
        for key, (yes, no) in FINDINGS.items():
            label = rng.choice(('yes', 'no', 'unknown'))
            labels[key] = label
            if label != 'unknown':
                lines.append(yes if label == 'yes' else no)
        body = lines[:]
        lines += ['患者神志清楚，能够配合检查。', '局部肿胀，已完成常规记录。', '其余检查结果见病历。']
        rng.shuffle(lines)
        img = Image.new('RGB', (672, 896), (246, 245, 238))
        draw = ImageDraw.Draw(img)
        draw.text((42, 36), f'模拟样页  {title}', font=title_font, fill='#1d2734')
        draw.line((42, 90, 630, 90), fill='#6d7477', width=2)
        for j, line in enumerate(lines):
            draw.text((48, 114 + 53 * j), line, font=font, fill='#202020')
        draw.text((48, 818), f'课程测试样页  {i+1:02d}', font=font, fill='#444444')
        if i % 4 in (1, 3):
            img = img.rotate(1.3 if i % 4 == 1 else -1.6, resample=Image.Resampling.BICUBIC, fillcolor=(246, 245, 238))
        if i % 4 >= 2:
            img = img.filter(ImageFilter.GaussianBlur(0.85))
        samples.append((img, labels, body))
    return samples


def load_pages(data_dir):
    """Load the supplied images in the order listed in reference.json."""
    data_dir = Path(data_dir)
    index = json.loads((data_dir / 'reference.json').read_text(encoding='utf8'))
    samples = []
    for row in index:
        with Image.open(data_dir / row['image']) as image:
            sample = image.convert('RGB')
        if sample.size != (672, 896) or set(row['labels']) != set(FIELDS):
            raise ValueError(f"{row['image']} must be 672 by 896 pixels and have all seven reference fields.")
        samples.append((sample, row['labels'], row['source_lines']))
    if len(samples) != 24:
        raise ValueError('The benchmark requires 24 pages.')
    return samples


def parse(text):
    """Return the seven value-and-quote entries when the response passes the format check."""
    try:
        raw = text.strip()
        if raw.startswith('```') and raw.endswith('```'):
            raw = raw.split('\n', 1)[1][:-3].strip()
        obj = json.loads(raw)
        if set(obj) != set(FIELDS):
            return None
        for k, cell in obj.items():
            if set(cell) != {'v', 'e'} or not isinstance(cell['e'], str):
                return None
            v = cell['v']
            if k == 'age':
                if not (v == 'unknown' or type(v) is int):
                    return None
            elif v not in ({'male', 'female', 'unknown'} if k == 'sex' else
                           {v for v, _ in MECHANISMS} if k == 'mechanism' else {'yes', 'no', 'unknown'}):
                return None
        return obj
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


def quality(samples, outputs):
    """Count correct values and check quotes against the reference text."""
    scores = {}
    # A failed response gives no predictions for any of the seven fields.
    parsed = [parse(x) for x in outputs]
    for f in FIELDS:
        pairs = [(labels[f], obj[f]['v'] if obj else None) for (_, labels, _), obj in zip(samples, parsed)]
        # Average F1 over the classes present in the reference for this field.
        classes = set(t for t, _ in pairs)
        f1 = []
        for c in classes:
            tp = sum(t == p == c for t, p in pairs)
            den = sum(t == c for t, _ in pairs) + sum(p == c for _, p in pairs)
            f1.append(2 * tp / den)
        known = [(t,v) for t,v in pairs if t != 'unknown']
        scores[f] = {'correct': sum(t == p for t, p in pairs), 'macro_f1': sum(f1)/len(f1),
                     'unknown_to_no': sum(t == 'unknown' and p == 'no' for t,p in pairs),
                     'unknown_count': sum(t == 'unknown' for t,p in pairs),
                     'known_correct': sum(t == v for t,v in known), 'known_count': len(known)}
    supported = expected = 0
    for (_, labels, lines), obj in zip(samples, parsed):
        for field, truth in labels.items():
            if truth != 'unknown':
                expected += 1
                if obj and obj[field]['v'] == truth:
                    evidence = ''.join(obj[field]['e'].split())
                    supported += bool(evidence) and any(evidence in ''.join(s.split()) for s in lines)
    return {'valid': sum(p is not None for p in parsed), 'scores': scores,
            'match_with_evidence': supported, 'known_fields': expected}


