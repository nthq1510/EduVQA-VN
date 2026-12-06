"""Chuẩn bị câu hỏi, chuỗi đích và đường dẫn ảnh cho mô hình rồi tách đầu ra thành đáp án và lời giải."""
from __future__ import annotations
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
T5_TARGET_MODULES = ['q', 'v']
# Nhánh mở rộng cho phép tinh chỉnh mọi lớp tuyến tính trong khối Flan-T5.
# Giữ đầu ra lm_head cố định vì nó nằm ngoài các khối này.
T5_ALL_LINEAR_MODULES = ['q', 'k', 'v', 'o', 'wi_0', 'wi_1', 'wo']
T5_TARGET_PRESETS = {'qv': T5_TARGET_MODULES, 'all-linear': T5_ALL_LINEAR_MODULES}
BACKBONE = 'LAVIS/blip2_t5/pretrain_flant5xl_vitL'


def read_json(path: str | Path) -> Any:
    """Đọc tệp JSON UTF-8, kể cả tệp có dấu nhận dạng bảng mã ở đầu."""
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path: str | Path, value: Any) -> None:
    """Tạo thư mục cha nếu cần và ghi JSON có dấu tiếng Việt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha256(path: str | Path) -> str:
    """Tính SHA-256 bằng cách đọc lần lượt các khối dữ liệu của tệp."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_image_path(value: str | Path, root: Path | None = None) -> Path:
    """Tìm ảnh bằng đường dẫn đã ghi hoặc biên bản đổi tên có mã băm trùng khớp. Không đoán tên tệp khi thiếu ảnh."""
    root = (root or ROOT).resolve()
    path = (root / value).resolve()
    if path.is_file():
        return path
    try:
        key = path.relative_to(root).as_posix()
    except ValueError:
        return path
    mapping = root / '03_DuLieu/image_path_aliases.json'
    if not mapping.is_file():
        return path
    matches = [entry for entry in read_json(mapping)['aliases'] if entry['old_path'] == key]
    if not matches:
        return path
    if len(matches) != 1:
        raise ValueError(f'Ambiguous image migration: {key}')
    entry = matches[0]
    target = (root / entry['image_path']).resolve()
    if not target.is_relative_to((root / '03_DuLieu').resolve()):
        raise ValueError(f'Image migration outside dataset: {key}')
    if not target.is_file() or sha256(target) != entry['sha256']:
        raise ValueError(f'Renamed image content changed or missing: {key}')
    return target


def reviewed(row: dict) -> bool:
    """Kiểm tra mẫu có cờ đã duyệt, số người duyệt dương và danh sách người duyệt."""
    return bool(row.get('human_reviewed') and row.get('reviewer_count', 0) > 0
                and row.get('reviewers'))


def assert_train_only(rows: list[dict]) -> None:
    """Báo lỗi nếu danh sách rỗng hoặc chứa mẫu ngoài tập Train."""
    if not rows or any(r.get('split') != 'train' for r in rows):
        raise ValueError('Parameter updates require a nonempty Train split only.')


def audit_rows(rows: list[dict]) -> dict:
    """Kiểm tra mã câu hỏi và ranh giới giữa các tập rồi thống kê số mẫu, số mẫu đã duyệt."""
    if len({str(r['id']) for r in rows}) != len(rows):
        raise ValueError('Duplicate question IDs.')
    owners: dict[tuple, str] = {}
    for row in rows:
        split = row.get('split')
        if split not in {'train', 'validation', 'test'}:
            raise ValueError(f'Invalid split for {row["id"]}')
        for field in ['source_group_id', 'image_sha256']:
            value = row.get(field)
            if not value:
                raise ValueError(f'Missing {field}: {row["id"]}')
            key = (field, value)
            if key in owners and owners[key] != split:
                raise ValueError(f'Cross-split leakage: {field}={value}')
            owners[key] = split
    return {'n': len(rows), 'splits': dict(Counter(r['split'] for r in rows)),
            'reviewed_n': sum(reviewed(r) for r in rows)}


PROMPT_VERSION = 'thesis-instruction-v2'
INSTRUCTION = ("Use the image and question for observed values and relationships. "
    "Apply relevant subject knowledge to reason from them. Give a concise explanation of the visual evidence and reasoning. "
    "Include a formula or calculation only when needed. If information is insufficient, state 'Insufficient information' "
    "and explain what is missing. Do not invent values. Output exactly two fields, in this order:\n"
    "Answer: [short answer (if choices are provided, write the content of the chosen option)]\n"
    "Explanation: [relevant evidence and reasoning]")


def _symbol_apply(symbol_map):
    """Chỉ nạp bảng kí hiệu khi người gọi bật chế độ thay thế."""
    if not symbol_map:
        return lambda text, _version: text
    from symbol_map import apply
    return apply


PROMPT_STYLES = ('thesis', 'blip2_short')
BLIP2_SHORT_TEMPLATE = 'Question: {} Short answer:'  # Mẫu hỏi ngắn của BLIP-2 cho mốc đối chứng chưa tinh chỉnh.


def build_prompt(row: dict, answer_only: bool = False, symbol_map: str | None = None, style: str = 'thesis') -> str:
    """Dựng câu nhắc từ các trường đầu vào và thay kí hiệu theo cấu hình. Nhãn, bài giảng và lời giải chỉ dành cho bước chấm."""
    if style not in PROMPT_STYLES:
        raise ValueError(f'Unknown prompt style {style!r}; choose one of {PROMPT_STYLES}.')
    apply = _symbol_apply(symbol_map)
    if style == 'blip2_short':
        if answer_only:
            raise ValueError('blip2_short already is an answer-only prompt; do not combine it with answer_only.')
        if row.get('choices') or row.get('hint'):
            raise ValueError('The BLIP-2 short-answer prompt is defined for open questions without options or hints.')
        return BLIP2_SHORT_TEMPLATE.format(apply(row['question'], symbol_map))
    text = '' if answer_only else 'Context: Answer the question using the provided image and question information.\n'
    text += f'Question: {apply(row["question"], symbol_map)}'
    if row.get('choices'):
        text += '\nOptions: ' + ' '.join(f'({chr(65+i)}) {apply(v, symbol_map)}' for i, v in enumerate(row['choices']))
    if row.get('hint'):
        text += f'\nHint: {apply(row["hint"], symbol_map)}'
    if answer_only:
        return text + '\nGive a short answer only. Answer:'
    return text + '\nInstruction: ' + INSTRUCTION


def build_target(row: dict, symbol_map: str | None = None) -> str:
    """Ghép đáp án và lời giải thích theo định dạng đích sau khi áp dụng bản đồ kí hiệu."""
    apply = _symbol_apply(symbol_map)
    return f'Answer: {apply(row["answer"], symbol_map)}\nExplanation: {apply(row.get("explanation", ""), symbol_map)}'


def parse_output_fields(raw: str, mode: str = 'answer_explanation') -> dict:
    """Tách trường mà không xem tham chiếu. VQAv2 cho phép câu trả lời ngắn không có nhãn trường."""
    if mode not in {'answer_only', 'answer_explanation'}:
        raise ValueError('Unknown output format mode.')
    markers = list(re.finditer(r'(?<!\w)(Answer|Đáp án|Trả lời|Explanation|Giải thích)\s*:', raw, re.I))
    answers = [m for m in markers if m.group(1).casefold() in {'answer','đáp án','trả lời'}]
    reasons = [m for m in markers if m not in answers]
    if mode == 'answer_only' and not markers:
        if not raw.strip(): raise ValueError('Empty answer-only output.')
        return {'answer':raw.strip(),'explanation':'','parse_status':'answer_only'}
    if len(answers) != 1 or len(reasons) > 1 or raw[:answers[0].start()].strip():
        raise ValueError('Output format requires exactly one initial Answer field.')
    if reasons and reasons[0].start() < answers[0].end():
        raise ValueError('Explanation must follow Answer.')
    if mode == 'answer_only' and reasons:
        raise ValueError('Answer-only output contains an Explanation field.')
    answer = raw[answers[0].end():reasons[0].start() if reasons else len(raw)].strip()
    explanation = raw[reasons[0].end():].strip() if reasons else ''
    if not answer: raise ValueError('Empty Answer field.')
    return {'answer':answer,'explanation':explanation,
            'parse_status':'answer_only' if mode == 'answer_only' else
                ('complete' if explanation else 'missing_explanation')}


def parse_output(raw: str, mode: str = 'answer_explanation') -> tuple[str, str]:
    """Tách đầu ra của mô hình thành cặp đáp án và lời giải thích theo chế độ đã chọn."""
    fields = parse_output_fields(raw, mode)
    return fields['answer'], fields['explanation']


def align_predictions(rows: list[dict], predictions: list[dict]) -> list[dict]:
    """Sắp dự đoán theo thứ tự mẫu tham chiếu và báo lỗi nếu mã bị trùng, thiếu hoặc thừa."""
    if len({str(p['id']) for p in predictions}) != len(predictions):
        raise ValueError('Duplicate prediction IDs.')
    mapping = {str(p['id']): p for p in predictions}
    if set(mapping) != {str(r['id']) for r in rows}:
        raise ValueError('Predictions must cover exactly the selected evaluation set, including failures.')
    return [mapping[str(r['id'])] for r in rows]


def consensus_score(pred: str, answers: list[str]) -> float:
    """Lần lượt bỏ từng người chấm để tính điểm đồng thuận trên các đáp án đã chuẩn hóa."""
    if len(answers) != 10:
        raise ValueError('VQAv2 needs ten human references; do not fabricate them for EduVQA.')
    return sum(min(1., sum(a == pred for j, a in enumerate(answers) if j != i) / 3.)
               for i in range(10)) / 10
