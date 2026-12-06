"""Chấm đáp án tiếng Anh theo phiên bản 4. Giữ dấu trừ để phân biệt số âm và các kí hiệu như beta trừ."""
import re
import unicodedata

SUBSUP = str.maketrans('₀₁₂₃₄₅₆₇₈₉₊₋⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻−–', '0123456789+-0123456789+---')
ARTICLES = {'a', 'an', 'the'}
NUMBER_WORDS = {'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6',
                'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10'}
STOP = ARTICLES | {'of', 'to', 'in', 'on', 'at', 'by', 'with', 'and', 'it', 'its', 'is', 'are', 'be', 'as', 'from'}
UNIT_WORDS = {'second', 'seconds', 'meter', 'meters', 'metre', 'metres', 'volt', 'volts', 'ampere', 'amperes', 'amp',
              'amps', 'joule', 'joules', 'newton', 'newtons', 'kelvin', 'kelvins', 'degree', 'degrees', 'hertz',
              'watt', 'watts', 'pascal', 'pascals', 'tesla', 'teslas', 'gram', 'grams', 'kilogram', 'kilograms',
              'celsius', 'percent', 'minute', 'minutes', 'hour', 'hours', 'litre', 'litres', 'liter', 'liters'}


def _singular(word):
    """Bỏ đuôi s ở những từ đủ dài, trừ các đuôi ss, us và is."""
    if len(word) >= 4 and word.endswith('s') and not word.endswith(('ss', 'us', 'is')):
        return word[:-1]
    return word


def tokens(text, keep_marks=False):
    """Tách từ và giữ dấu phân cách khi cần nhận biết hai phương án trong câu hỏi."""
    s = unicodedata.normalize('NFC', str(text)).translate(SUBSUP)
    if keep_marks:
        s = re.sub(r'([:,?])', r' \1 ', s)
    else:
        s = re.sub(r'[:,?]', ' ', s)
    s = re.sub(r'[.;!"“”‘’\'()\[\]{}]', ' ', s)
    out = []
    for raw in s.split():
        if raw in {':', ',', '?'}:
            out.append(raw); continue
        if not raw.strip('-'):
            continue
        t = raw
        if len(t) > 1 and t.isalpha():
            t = _singular(t.casefold())
            t = NUMBER_WORDS.get(t, t)
        out.append(t)
    # Bỏ mạo từ thường. Chỉ coi chữ A hoa là mạo từ khi nó đứng đầu cụm từ.
    if len(out) > 1 and out[0] == 'A':
        out = out[1:]
    return [t for t in out if t not in ARTICLES]


def canonical_match(prediction, answer):
    """So hai dãy từ sau chuẩn hóa và loại dự đoán rỗng."""
    p, r = tokens(prediction), tokens(answer)
    return bool(p) and p == r


def choice_options(question):
    """Lấy hai từ hai bên chữ or cuối cùng nếu câu hỏi nêu hai lựa chọn."""
    q = tokens(question, keep_marks=True)
    if '?' not in q or 'or' not in q:
        return None
    i = len(q) - 1 - q[::-1].index('or')
    left = []
    for t in reversed(q[:i]):
        if t in {':', ',', '?'} or len(left) == 4:
            break
        left.insert(0, t)
    right = []
    for t in q[i + 1:]:
        if t in {':', ',', '?'} or len(right) == 4:
            break
        right.append(t)
    lw = [t for t in left if t not in STOP]
    rw = [t for t in right if t not in STOP]
    lw_only = [t for t in lw if t not in rw]
    rw_only = [t for t in rw if t not in lw]
    if not lw_only or not rw_only:
        return None
    return lw_only[-1], rw_only[0]


def chosen_option(text, options):
    """Trả về chỉ số của phương án xuất hiện sớm nhất trong câu, hoặc None nếu không tìm thấy."""
    t = tokens(text)
    hits = [(t.index(o), k) for k, o in enumerate(options) if o in t]
    return min(hits)[1] if hits else None


def choice_match(prediction, reference):
    """Kiểm tra dự đoán và đáp án có chọn cùng phương án trong câu hỏi hay không."""
    options = choice_options(reference.get('question', ''))
    if not options:
        return False
    gold = chosen_option(reference['answer'], options)
    return gold is not None and chosen_option(prediction, options) == gold


BARE = re.compile(r'\s*([+−-]?\d+(?:[.,]\d+)?)\s*\.?\s*')
COUNT = re.compile(r'\s*([+−-]?\d+(?:[.,]\d+)?)\s+([A-Za-z][A-Za-z -]*?)\s*\.?\s*')


def bare_count_match(prediction, reference):
    """So số đếm trong dự đoán với giá trị tham chiếu theo sai số cho phép khi đơn vị là 1."""
    if reference.get('numeric', {}).get('unit') != '1':
        return False
    gold = BARE.fullmatch(reference['answer'])
    pred = COUNT.fullmatch(prediction)
    if not gold or not pred:
        return False
    if any(w.casefold() in UNIT_WORDS for w in pred[2].split()):
        return False
    from decimal import Decimal
    tol = Decimal(str(reference['numeric'].get('absolute_tolerance', 0)))
    return abs(Decimal(pred[1].replace(',', '.').replace('−', '-')) - Decimal(str(reference['numeric']['value']))) <= tol
