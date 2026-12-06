"""Đổi kí hiệu ngoài từ vựng Flan-T5 sang thẻ ASCII có thể phục hồi. Bảng ánh xạ giúp phân biệt các kí hiệu cùng bị bộ tách từ đọc thành token lạ."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

VERSION = 't5-tags-v1'
_DATA = json.loads((Path(__file__).with_name('symbol_map_t5_v1.json')).read_text(encoding='utf-8'))
if _DATA['version'] != VERSION:
    raise ValueError('symbol map data version mismatch')
ASCII_UNSAFE = frozenset(_DATA['ascii_unsafe'])
NON_ASCII_SAFE = frozenset(_DATA['non_ascii_safe'])

NAMED = {
    '<': 'lt', '\\': 'backslash', '^': 'caret', '`': 'backtick', '{': 'lbrace', '}': 'rbrace', '~': 'tilde',
    '×': 'times', '·': 'cdot', '−': 'minus', '±': 'pm', '∓': 'mp', '÷': 'div',
    '≥': 'geq', '≤': 'leq', '≈': 'approx', '≠': 'neq', '≡': 'equiv', '∝': 'propto', '∼': 'sim',
    '√': 'sqrt', '∞': 'infty', '∠': 'angle', '∂': 'partial', '∇': 'nabla', '∑': 'sum', '∫': 'int',
    '→': 'to', '←': 'leftarrow', '↑': 'uparrow', '↓': 'downarrow', '↔': 'leftrightarrow',
    '⇒': 'Rightarrow', '⇔': 'Leftrightarrow', '⊗': 'otimes', '⊙': 'odot', '⊥': 'perp', '∥': 'parallel',
    'Å': 'AA', '⁻': 'sup-minus', 'ℏ': 'hbar',
}
_GREEK_FIX = {'lamda': 'lambda', 'final sigma': 'varsigma'}


def _greek_name(ch: str) -> str | None:
    """Lấy tên chữ cái Hi Lạp từ tên Unicode và giữ sự phân biệt hoa thường."""
    name = unicodedata.name(ch, '')
    for prefix, upper in (('GREEK SMALL LETTER ', False), ('GREEK CAPITAL LETTER ', True)):
        if name.startswith(prefix):
            word = name[len(prefix):].lower()
            if ' ' in word and word not in _GREEK_FIX:
                return None
            word = _GREEK_FIX.get(word, word)
            return word.capitalize() if upper else word
    return None


def _build_names() -> dict[str, str]:
    """Bổ sung tên các chữ cái Hi Lạp vào bảng tên kí hiệu đã khai báo."""
    names = dict(NAMED)
    for cp in range(0x0391, 0x03CA):
        ch = chr(cp)
        greek = _greek_name(ch)
        if greek and ch not in names:
            names[ch] = greek
    return names


TO_TAG = _build_names()
FROM_TAG = {name: ch for ch, name in TO_TAG.items()}
if len(FROM_TAG) != len(TO_TAG):
    raise ValueError('duplicate symbol tag names')
TAG_RE = re.compile(r'\[(' + '|'.join(sorted(map(re.escape, FROM_TAG), key=len, reverse=True)) + r'|U\+[0-9A-F]{4,6})\]')


def _safe(ch: str) -> bool:
    """Kiểm tra kí tự có thể giữ nguyên khi mã hóa văn bản cho T5."""
    if ch.isascii():
        return ch not in ASCII_UNSAFE
    return ch in NON_ASCII_SAFE


def to_t5(text: str) -> str:
    """Thay kí hiệu bằng thẻ và từ chối văn bản đã có thẻ để tránh thay thế hai lần."""
    text = unicodedata.normalize('NFC', text)
    if TAG_RE.search(text):
        raise ValueError('Text already contains a symbol tag; mapping would not be reversible.')
    out = []
    for ch in text:
        if ch in TO_TAG:
            out.append(f'[{TO_TAG[ch]}]')
        elif _safe(ch):
            out.append(ch)
        else:
            out.append(f'[U+{ord(ch):04X}]')
    return ''.join(out)


def from_t5(text: str) -> str:
    """Khôi phục thẻ đã biết và giữ nguyên nội dung ngoặc khác."""
    def back(match: re.Match) -> str:
        """Đổi thẻ tên hoặc thẻ mã Unicode khớp được thành kí tự gốc."""
        key = match.group(1)
        return chr(int(key[2:], 16)) if key.startswith('U+') else FROM_TAG[key]
    return TAG_RE.sub(back, text)


def apply(text: str, symbol_map: str | None) -> str:
    """Đổi kí hiệu sang dạng T5 đọc được khi bật bản đồ và báo lỗi nếu tên bản đồ lạ."""
    if not symbol_map:
        return text
    if symbol_map != VERSION:
        raise ValueError(f'Unknown symbol map: {symbol_map}')
    return to_t5(text)


def restore(text: str, symbol_map: str | None) -> str:
    """Khôi phục kí hiệu sau khi T5 sinh văn bản theo bản đồ đã chọn."""
    if not symbol_map:
        return text
    if symbol_map != VERSION:
        raise ValueError(f'Unknown symbol map: {symbol_map}')
    return from_t5(text)
