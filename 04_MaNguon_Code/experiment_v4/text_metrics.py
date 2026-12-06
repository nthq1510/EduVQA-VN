"""Tính BLEU, ROUGE và các chỉ số tương thích từ dự đoán và tham chiếu. Quy tắc chấm đáp án hiện hành nằm ở experiment_v4.metrics."""
from __future__ import annotations
from collections import Counter
import math
import re
import unicodedata


def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode NFC, khoảng trắng và dấu thập phân. Chỉ hạ chữ thường đối với từ thông dụng."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).strip()
    # Bỏ dấu nháy bao ngoài và dấu kết câu.
    s = re.sub(r"^['\"“”‘’`]+|['\"“”‘’`\.\;]+$", "", s).strip()
    # Đổi dấu phẩy giữa hai chữ số sang dấu chấm để đọc giá trị.
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    # Thống nhất cách viết dấu trừ.
    s = s.replace("−", "-").replace("–", "-")
    # Chuẩn hóa khoảng trắng quanh kí hiệu độ.
    s = re.sub(r"\s+", " ", s)
    def ordinary_word(match: re.Match) -> str:
        """Chuyển từ thông thường về chữ thường và giữ cách viết của các kí hiệu cần phân biệt hoa thường."""
        word = match.group(0)
        # Giữ nguyên kí hiệu, chữ viết tắt và tiền tố đơn vị
        # cùng các chữ cái Hi Lạp vì hoa thường có thể làm đổi nghĩa.
        if re.search(r"[\u0370-\u03ff]", word):
            return word
        if word.isascii() and (len(word) <= 2 or word.isupper() or any(c.isupper() for c in word[1:])):
            return word
        return word.lower()
    return re.sub(r"[^\W\d_]+", ordinary_word, s)


def tokenize_ws(text: str) -> list[str]:
    """Tách văn bản đã chuẩn hóa thành các đơn vị cách nhau bằng khoảng trắng."""
    s = normalize_text(text)
    if not s:
        return []
    return [tok for tok in s.split() if tok]


def compute_exact_match(pred: str, gold: str) -> float:
    """Trả về 1 khi dự đoán và đáp án trùng nhau sau chuẩn hóa, ngược lại trả về 0."""
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def is_abstention(text: str) -> bool:
    """Nhận diện câu trả lời mở đầu bằng cụm từ báo thiếu dữ kiện."""
    s = normalize_text(text)
    return bool(re.match(r"^(?:chưa đủ dữ kiện|không đủ dữ kiện|thiếu dữ kiện|không thể xác định|chưa thể xác định|insufficient)(?:[\s.!,:;]|$)", s, re.IGNORECASE))


def compute_canonical_match(pred: str, gold: str, record: dict) -> float:
    """Kiểm tra các cách diễn đạt tương đương theo quy tắc riêng cho số, công thức, hướng và trạng thái thiếu dữ kiện."""
    # Chấm số trước khi so chuỗi để phát hiện đơn vị sai hoặc thiếu
    # kể cả khi tham chiếu có dạng rút gọn.
    if record.get("numeric_scoring_supported"):
        return float(score_numeric_sample(pred, record)["correct"])
    p_norm = normalize_text(pred)
    g_norm = normalize_text(gold)
    if not p_norm:
        return 0.0
    if compute_exact_match(pred, gold) == 1.0:
        return 1.0

    # Nhận câu thiếu dữ kiện.
    if record.get("information_sufficiency") == "insufficient":
        return 1.0 if is_abstention(pred) else 0.0
    else:
        if is_abstention(pred):
            return 0.0

    # Đối chiếu đáp án có hoặc không.
    if record.get("answer_type") == "boolean":
        aliases = {"có": {"có", "đúng", "phải"}, "không": {"không", "sai"}}
        return float(p_norm in aliases.get(g_norm, set()))

    # Bỏ khoảng trắng khi đối chiếu công thức và kí hiệu.
    if record.get("answer_type") in {"symbolic", "categorical"} and re.sub(r"\s+", "", p_norm) == re.sub(r"\s+", "", g_norm):
        return 1.0

    # Đối chiếu các cách viết tương đương của hướng và nhãn Vật lí.
    equiv_groups = [
        {"sang trái", "bên trái", "về bên trái", "hướng sang trái", "phía trái", "trái", "đầu trái"},
        {"sang phải", "bên phải", "về bên phải", "hướng sang phải", "phía phải", "phải", "đầu phải"},
        {"lên trên", "hướng lên", "hướng lên trên", "phía trên", "đi lên", "trên"},
        {"xuống dưới", "hướng xuống", "hướng xuống dưới", "phía dưới", "đi xuống", "dưới", "dưới bóng", "bên dưới"},
        {"từ trái sang phải", "chiều từ trái sang phải", "trái sang phải"},
        {"từ phải sang trái", "chiều từ phải sang trái", "phải sang trái"},
        {"ra khỏi mặt ảnh", "hướng ra ngoài", "đi ra", "vuông góc hướng ra ngoài mặt phẳng hình vẽ"},
        {"vào trong mặt ảnh", "vào mặt ảnh", "hướng vào trong", "đi vào", "vuông góc hướng vào trong mặt phẳng hình vẽ"},
        {"ngược chiều", "ngược hướng", "trái chiều"},
        {"cùng chiều", "cùng hướng"},
        {"tăng", "tăng lên", "đang tăng"},
        {"giảm", "giảm xuống", "đang giảm"},
        {"nhiệt độ", "nhiệt độ t", "nhiệt độ của khí", "nhiệt độ của nước"},
        {"áp suất", "áp suất p", "áp suất khí"},
        {"thể tích", "thể tích v", "thể tích khí"},
        {"từ thông", "từ thông qua cuộn dây", "từ thông qua vòng dây", "từ thông qua cuộn kia biến thiên"},
        {"cảm ứng điện từ", "hiện tượng cảm ứng điện từ"},
        {"dòng điện foucault", "dòng foucault", "dòng điện xoáy foucault"},
        {"quy tắc nắm tay phải", "quy tắc bàn tay phải"},
        {"quy tắc bàn tay trái"},
        {"lực từ", "lực từ f", "động lực từ"},
        {"số khối a", "số khối"},
        {"oxygen", "O", "oxi", "hạt nhân O"},
        {"độ hụt khối", "Δm", "delta m"},
        {"ở tâm", "tâm", "trong tâm", "ở trung tâm", "trung tâm"},
        {"các vòng tròn", "vòng tròn", "hình tròn", "vòng", "một vòng tròn"},
        {"dây đồng và lõi bên trong", "dây đồng và lõi"},
        {"nguồn nóng và nguồn lạnh", "vùng đỏ là nguồn nóng, vùng xanh là nguồn lạnh", "nguồn nhiệt và nguồn lạnh"},
    ]
    for grp in equiv_groups:
        grp = {normalize_text(term) for term in grp}
        if g_norm in grp and p_norm in grp:
            return 1.0

    return 0.0


def compute_token_f1(pred: str, gold: str) -> float:
    """Tính F1 giữa hai dãy từ tách theo khoảng trắng."""
    p_toks = tokenize_ws(pred)
    g_toks = tokenize_ws(gold)
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    p_cnt = Counter(p_toks)
    g_cnt = Counter(g_toks)
    common = sum((p_cnt & g_cnt).values())
    if common == 0:
        return 0.0
    precision = common / len(p_toks)
    recall = common / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def score_numeric_sample(pred_str: str, record: dict) -> dict:
    """Đọc trọn chuỗi số và phân biệt chữ hoa, chữ thường của đơn vị."""
    def failed(reason: str, parsed: bool = False) -> dict:
        """Ghi nhận lần chấm số không thành công cùng lí do và trạng thái đọc đáp án."""
        return dict(parsed=parsed, correct=False, pred_val=None, pred_unit=None, reason=reason)
    if not pred_str or is_abstention(pred_str):
        return failed("empty_or_abstained")
    s = unicodedata.normalize("NFC", str(pred_str)).strip().replace("−", "-").replace("–", "-")
    s = re.sub(r"^(?:Đáp án|Answer)\s*:\s*", "", s, flags=re.IGNORECASE)
    s = s.strip(" \t\n\"'“”").rstrip(".;")
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
    s = re.sub(r"10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: "10^"+m[1].translate(sup), s)
    s = s.translate(sup).replace("^{", "^").replace("}", "")
    s = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?:\D|$))", "", s)
    num = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
    scientific = re.fullmatch(rf"(?:(?P<c>{num})\s*[*×x]\s*)?10\^\s*\(?(?P<e>[+-]?\d+)\)?\s*(?P<u>.*)", s)
    scalar = re.fullmatch(rf"(?P<v>{num}(?:[eE][+-]?\d+)?)\s*(?P<u>.*)", s)
    if scientific:
        try:
            value = float(scientific['c'] or 1) * 10.0**int(scientific['e'])
        except (ValueError, OverflowError):
            return failed("parse_error")
        unit = scientific['u'].strip()
    elif scalar:
        value, unit = float(scalar['v']), scalar['u'].strip()
    else:
        return failed("ambiguous_or_non_scalar")
    if not math.isfinite(value):
        return failed("non_finite")
    unit = re.sub(r"\s+", " ", unit)
    canonical = record.get('canonical_unit')
    # Hệ số tỉ lệ và độ lệch đưa giá trị về đơn vị chuẩn.
    units = {
        'K': (1,0,'temperature'), 'kelvin': (1,0,'temperature'),
        '°C': (1,273.15,'temperature'), 'độ C': (1,273.15,'temperature'),
        's': (1,0,'time'), 'giây': (1,0,'time'), 'min': (60,0,'time'), 'phút': (60,0,'time'),
        'N': (1,0,'force'), 'mN': (.001,0,'force'), 'newton': (1,0,'force'),
        'A': (1,0,'current'), 'mA': (.001,0,'current'), 'ampe': (1,0,'current'),
        'W': (1,0,'power'), 'mW': (.001,0,'power'), 'MW': (1e6,0,'power'), 'kW': (1e3,0,'power'),
        'm': (1,0,'length'), 'cm': (.01,0,'length'), 'mm': (.001,0,'length'), 'mét': (1,0,'length'),
        'mL': (.001,0,'volume'), 'ml': (.001,0,'volume'), 'cm3': (.001,0,'volume'),
        'cm^3': (.001,0,'volume'), 'L': (1,0,'volume'), 'l': (1,0,'volume'), 'lít': (1,0,'volume'),
        'Hz': (1,0,'frequency'), 'hertz': (1,0,'frequency'), 'kHz': (1e3,0,'frequency'),
        'deg': (1,0,'angle'), '°': (1,0,'angle'), 'độ': (1,0,'angle'), 'rad': (180/math.pi,0,'angle'),
        '%': (1,0,'percent'), 'phần trăm': (1,0,'percent'),
    }
    required = bool(record.get('unit_required'))
    converted = value
    if canonical:
        if not unit and not required:
            unit_ok = True  # Đọc số theo đơn vị chuẩn đã khai báo.
        elif unit in units and canonical in units:
            a,b = units[unit], units[canonical]
            unit_ok = a[2] == b[2]
            if unit_ok:
                converted = (value*a[0]+a[1]-b[1])/b[0]
        else:
            unit_ok = unit == canonical
    else:
        unit_ok = unit in {'', 'hạt', 'hạt nhân', 'proton', 'neutron', 'electron', 'cái'}
    tolerance = max(float(record.get('absolute_tolerance') or 0),
                    float(record.get('relative_tolerance') or 0)*abs(float(record['numeric_value'])))
    value_ok = abs(converted-float(record['numeric_value'])) <= tolerance
    return dict(parsed=True, correct=bool(value_ok and unit_ok), pred_val=converted,
                pred_unit=unit, val_ok=value_ok, unit_ok=unit_ok,
                reason='ok' if value_ok and unit_ok else 'wrong_unit' if value_ok else 'wrong_value')


def compute_corpus_bleu4(preds: list[str], golds: list[str], tokenizer=tokenize_ws) -> float:
    """Tính BLEU-4 trên toàn bộ tập với trọng số đều, không làm trơn. Thiếu một bậc n-gram thì điểm bằng 0."""
    clipped_counts = [0, 0, 0, 0]
    total_counts = [0, 0, 0, 0]
    pred_len = 0
    ref_len = 0

    for p_str, g_str in zip(preds, golds):
        p_toks = tokenizer(p_str)
        g_toks = tokenizer(g_str)
        pred_len += len(p_toks)
        ref_len += len(g_toks)
        for n in range(1, 5):
            p_ngrams = Counter(tuple(p_toks[i : i + n]) for i in range(max(0, len(p_toks) - n + 1)))
            g_ngrams = Counter(tuple(g_toks[i : i + n]) for i in range(max(0, len(g_toks) - n + 1)))
            clipped_counts[n - 1] += sum((p_ngrams & g_ngrams).values())
            total_counts[n - 1] += sum(p_ngrams.values())

    if pred_len == 0 or any(c == 0 for c in clipped_counts) or any(t == 0 for t in total_counts):
        return 0.0

    bp = 1.0 if pred_len > ref_len else math.exp(1.0 - (ref_len / pred_len))
    log_sum = sum(0.25 * math.log(clipped_counts[i] / total_counts[i]) for i in range(4))
    return float(bp * math.exp(log_sum))


def lcs_length(a: list[str], b: list[str]) -> int:
    """Tính độ dài dãy con chung dài nhất của hai dãy."""
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def compute_rouge_l(pred: str, gold: str, tokenizer=tokenize_ws) -> float:
    """Tính ROUGE-L F1 từ dãy con chung dài nhất của hai dãy token."""
    p_toks = tokenizer(pred)
    g_toks = tokenizer(gold)
    if not p_toks or not g_toks:
        return 0.0
    lcs = lcs_length(p_toks, g_toks)
    if lcs == 0:
        return 0.0
    prec = lcs / len(p_toks)
    rec = lcs / len(g_toks)
    return 2 * prec * rec / (prec + rec)


