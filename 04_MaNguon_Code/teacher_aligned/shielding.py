"""Che các đoạn biểu thức và kí hiệu trước khi dịch, rồi kiểm thẻ để khôi phục nguyên văn theo đúng thứ tự."""
from __future__ import annotations
import re

VERSION='physics-literals-v3'
TOKEN=re.compile(r'ZXQPHYS\d{6}QXZ')
UNIT=r'(?:MeV|keV|eV|GHz|MHz|kHz|Hz|MPa|kPa|Pa|mW|MW|kW|W|mA|μA|µA|A|mV|kV|V|mT|T|mL|L|kg|mg|g|km|cm|mm|nm|ms|μs|µs|s|mol|m|K|°C|Ω|N|J|μC|µC|mC|C|μF|µF|nF|F|mH|H|%)(?:[²³]|\^[-+]?\d+)?(?:/(?:s|m|kg|K)(?:[²³]|\^\d+)?)?'
NUMBER=r'[+−-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:\s*[×⋅·]\s*10(?:\^?[+−-]?\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)|[eE][+−-]?\d+)?'
VARIABLE=r'[A-Za-zΑ-Ωα-ω]{1,3}(?:_[A-Za-z0-9]+|[₀-₉]+)?(?:\^[+−-]?\d+|[⁰-⁹⁺⁻]+)?'
ATOM=r'(?:'+NUMBER+r'|'+VARIABLE+r')'
EQUATION=r'(?<!\w)'+VARIABLE+r'\s*=\s*'+ATOM+r'(?:\s*[+−*/×⋅-]\s*'+ATOM+r')*(?:\s*'+UNIT+r')?(?!\w)'
PATTERN=re.compile(
    r'\$\$[\s\S]+?\$\$|\$[^$\n]+\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\]'
    r'|'+EQUATION+
    r'|"[^"\n]+"|“[^”\n]+”'
    r'|[⁰¹²³⁴⁵⁶⁷⁸⁹]+[₀₁₂₃₄₅₆₇₈₉]*[A-Z][a-z]?'
    r'|(?<!\w)[A-Za-zΑ-Ωα-ω][₀-₉⁰-⁹⁺⁻]+|[A-ZΑ-Ω][₀-₉⁰-⁹⁺⁻]+'
    r'|'+NUMBER+r'(?:\s*'+UNIT+r'(?![A-Za-z]))?'
    r'|[Α-Ωα-ω]|[<>=±≤≥≠×÷∝→←↔]'
    r'|(?<!\w)[BDEFHINPQRSTUVpqvt](?!\w)'
    r'|(?<!\w)'+UNIT+r'(?!\w)')


def shield(text: str) -> tuple[str, dict[str,str]]:
    """Thay kí hiệu cần bảo vệ bằng mã tạm và trả về bảng đối chiếu, báo lỗi nếu nguồn chứa dấu dành riêng."""
    if 'ZXQPHYS' in text or 'QXZ' in text:
        raise ValueError('Reserved translation placeholder in source.')
    spans={}
    def replace(match):
        # Chỉ phân biệt các trường hợp tiếng Anh cần cho kí hiệu Vật lí.
        """Giữ nguyên đại từ tiếng Anh trong ngữ cảnh nhận diện được và cấp mã tạm cho kí hiệu cần bảo vệ."""
        after=text[match.end():]
        if match.group() == 'I' and re.match(r"\s+(?:am|have|was|will|would|can|could|do|did|think|see|read|want)\b",after,re.I):
            return match.group()
        if match.group() == 'A' and re.match(r'\s+[a-z]{2,}\b',after):
            return match.group()
        if len(spans)>=1000000:raise ValueError('Too many protected spans.')
        token=f'ZXQPHYS{len(spans):06d}QXZ';spans[token]=match.group()
        return token
    return PATTERN.sub(replace,text),spans


def restore(text: str, spans: dict[str,str]) -> str:
    """Khôi phục kí hiệu gốc và báo lỗi nếu bản dịch làm hỏng mã tạm hoặc thay đổi thứ tự."""
    found=TOKEN.findall(text)
    if found!=list(spans):
        raise ValueError('Protected spans missing, duplicated, reordered or invented; review translation.')
    residue=TOKEN.sub('',text)
    if 'ZXQPHYS' in residue or 'QXZ' in residue:
        raise ValueError('Malformed translation placeholder; review translation.')
    return TOKEN.sub(lambda m:spans[m.group()],text)
