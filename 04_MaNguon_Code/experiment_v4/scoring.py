"""Phân tích câu trả lời rồi đối chiếu với tham chiếu theo loại đáp án, đơn vị và dữ kiện đã quy định."""
import ast
from collections import Counter
from decimal import Decimal, DecimalException, Inexact, localcontext
import re
import unicodedata

D = Decimal
LEGACY_SCORER = 'answer-contract-2026-11-02-r4'
CANDIDATE_SCORER = 'answer-contract-2026-11-10-en-candidate-v1'
# Ở các phiên bản đầu, tên vật đi với số đếm có thể bị bỏ qua.
# Các phiên bản sau kiểm tra cả đối tượng được đếm.
# Giữ quy tắc cũ để tái lập cách chọn checkpoint trước đây.
R5_SCORER = 'answer-contract-2026-11-13-r5'
CANDIDATE_V2_SCORER = 'answer-contract-2026-11-13-en-candidate-v2'
# Bản 3 ghi riêng tên từng quy tắc mới cho đáp án tiếng Anh.
# Tham chiếu tiếng Việt vẫn dùng cách chấm như bản 2.
CANDIDATE_V3_SCORER = 'answer-contract-2026-11-13-en-candidate-v3'
# Bản 4 sửa xử lí dấu trừ và giữ bản 3 để đối chiếu.
CANDIDATE_V4_SCORER = 'answer-contract-2026-11-14-en-candidate-v4'
SCORER_REVISIONS = (LEGACY_SCORER, CANDIDATE_SCORER, R5_SCORER, CANDIDATE_V2_SCORER, CANDIDATE_V3_SCORER,
                    CANDIDATE_V4_SCORER)
ENGLISH_CANDIDATES = (CANDIDATE_SCORER, CANDIDATE_V2_SCORER, CANDIDATE_V3_SCORER, CANDIDATE_V4_SCORER)
COUNTED_OBJECT_CHECK = (R5_SCORER, CANDIDATE_V2_SCORER, CANDIDATE_V3_SCORER, CANDIDATE_V4_SCORER)
NUMERIC_LITERAL = r'(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
SUP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺', '0123456789-+')
UNITS = {
    '1': ('ratio', '1', '0'), '%': ('ratio', '.01', '0'),
    's': ('time', '1', '0'), 'ms': ('time', '.001', '0'),
    'µs': ('time', '.000001', '0'), 'min': ('time', '60', '0'),
    'Hz': ('frequency', '1', '0'), 'kHz': ('frequency', '1000', '0'),
    'Pa': ('pressure', '1', '0'), 'kPa': ('pressure', '1000', '0'),
    'MPa': ('pressure', '1000000', '0'), 'bar': ('pressure', '100000', '0'),
    'mL': ('volume', '.000001', '0'), 'L': ('volume', '.001', '0'),
    'm^3': ('volume', '1', '0'),
    'A': ('current', '1', '0'), 'mA': ('current', '.001', '0'),
    'V': ('voltage', '1', '0'), 'mV': ('voltage', '.001', '0'),
    'W': ('power', '1', '0'), 'kW': ('power', '1000', '0'),
    'J': ('energy', '1', '0'), 'kJ': ('energy', '1000', '0'),
    'N': ('force', '1', '0'),
    'T': ('magnetic_field', '1', '0'), 'mT': ('magnetic_field', '.001', '0'),
    'T/s': ('magnetic_field_rate', '1', '0'), 'mT/s': ('magnetic_field_rate', '.001', '0'),
    'K': ('temperature', '1', '0'), '°C': ('temperature', '1', '273.15'),
    'MeV/nucleon': ('energy_per_nucleon', '1.602176634e-13', '0'),
    'keV/nucleon': ('energy_per_nucleon', '1.602176634e-16', '0'),
    'eV/nucleon': ('energy_per_nucleon', '1.602176634e-19', '0'),
    'J/nucleon': ('energy_per_nucleon', '1', '0'),
}
COUNTERS = {'', '1', 'lần', 'dải', 'khối', 'cụm', 'bản', 'hạt', 'electron', 'neutron',
            'nucleon', 'tháp', 'cánh', 'người', 'quả nặng', 'khung dây', 'nhiệt kế',
            'đồng hồ', 'mũi tên', 'cực từ', 'hạt nhân', 'chu kì', 'chu kỳ', 'dao động',
            'vành khuyên', 'cụm van', 'nhóm màu', 'đồng hồ đo', 'phân tử'}


def normalize_text(text):
    """Chuẩn hóa Unicode và khoảng trắng để so khớp chính xác, giữ nguyên hoa thường và dấu câu."""
    return ' '.join(unicodedata.normalize('NFC', str(text)).split())


def canonical_text(text):
    """So khớp bổ sung nhưng giữ phân biệt chữ hoa, chữ thường và chỉ số."""
    return normalize_text(text).replace('−', '-').rstrip('.;')


def numeric_notation(text):
    """Chuẩn hóa dấu, số mũ và kí hiệu phép nhân để tách giá trị số khỏi đơn vị."""
    s = unicodedata.normalize('NFC', str(text)).replace('−', '-').replace('–', '-')
    s = re.sub(r'[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+', lambda m: '^'+m[0].translate(SUP), s)
    s = s.replace(',', '.').replace('×', '*').replace('·', '*').replace('⋅', '*').strip().rstrip('.;')
    return re.sub(r'^(?:khoảng|xấp xỉ|gần bằng|≈|~)\s*', '', s, flags=re.I)


def number(expression):
    """Chỉ phân tích các phép tính số cho phép. Từ chối tên biến, thuộc tính và lũy thừa quá lớn."""
    if len(expression) > 80:
        raise ValueError('numeric expression too long')
    source = expression.replace('^', '**')
    node = ast.parse(source, mode='eval').body
    def visit(n):
        """Tính giá trị của nút biểu thức số và báo lỗi nếu gặp phép toán ngoài danh sách cho phép."""
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            # Dạng số thực của Python có thể làm mất giá trị ngay khi phân tích.
            # Chẳng hạn số mũ âm rất lớn có thể bị làm tròn về 0.
            # Đọc cách viết gốc trước khi chuyển sang Decimal.
            literal = ast.get_source_segment(source, n)
            if not literal or not re.fullmatch(NUMERIC_LITERAL, literal):
                raise ValueError('unsupported numeric literal')
            return D(literal)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            return visit(n.operand) * (-1 if isinstance(n.op, ast.USub) else 1)
        if isinstance(n, ast.BinOp):
            a, b = visit(n.left), visit(n.right)
            if isinstance(n.op, ast.Add): return a+b
            if isinstance(n.op, ast.Sub): return a-b
            if isinstance(n.op, ast.Mult): return a*b
            if isinstance(n.op, ast.Div):
                with localcontext() as approximation:
                    approximation.traps[Inexact] = False
                    return a/b
            if isinstance(n.op, ast.Pow) and b == int(b) and abs(b) <= 20:
                return a ** int(b)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'sqrt'
                and len(n.args) == 1 and not n.keywords):
            operand = visit(n.args[0])
            with localcontext() as approximation:
                approximation.traps[Inexact] = False
                return operand.sqrt()
        raise ValueError('unsupported numeric syntax')
    with localcontext() as ctx:
        ctx.prec = 120
        # Từ chối phép cộng hoặc nhân nếu độ chính xác hữu hạn làm mất chênh lệch.
        # Phép chia và căn bậc hai được xử lí như phép xấp xỉ.
        ctx.traps[Inexact] = True
        result = visit(node)
    if not result.is_finite() or abs(result) > D('1e50'):
        raise ValueError('nonfinite or out-of-range value')
    return result


def parse_numeric(text):
    """Tách một đáp án số thành giá trị và đơn vị, báo lỗi nếu chuỗi không có dạng được hỗ trợ."""
    s = numeric_notation(text)
    # Đọc hết phần mũ trước khi tìm đơn vị để tránh nhầm chữ e với eV.
    scientific = re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+)\s*(.*)', s)
    if scientific:
        return number(scientific[1]), scientific[2].strip()
    # Chỉ nhận kết quả khi toàn bộ hậu tố là đơn vị hoặc tên vật hợp lệ.
    # Đọc liền phần mũ kể cả khi biểu thức có ngoặc.
    # Tách ngay tại chữ e sẽ làm sai các số như (1e-3).
    m = re.fullmatch(r'((?:sqrt|'+NUMERIC_LITERAL+r'|[+*/^()\-\s])+?)\s*([A-Za-zµμ°%][^\n]*|1)?', s)
    if not m:
        # Tìm chữ cái đầu tiên sau giá trị để nhận tên vật tiếng Việt.
        m = re.fullmatch(r'([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(.*)', s)
    if not m:
        raise ValueError('not a single numeric answer')
    return number(m[1].strip()), (m[2] or '').strip()


def unit_info(unit, temperature_difference=False):
    """Tra loại đại lượng, hệ số và độ dịch của đơn vị, bỏ độ dịch khi xét chênh lệch nhiệt độ."""
    unit = unit.replace('μ', 'µ').replace(' ', '')
    scaled = re.fullmatch(r'10\^([+-]?\d+)Pa', unit)
    if scaled:
        power = int(scaled[1])
        if abs(power) > 20: raise ValueError('unit scale too large')
        return 'pressure', D(10)**power, D(0)
    if unit not in UNITS:
        raise ValueError('unsupported unit')
    dimension, factor, offset = UNITS[unit]
    return dimension, D(factor), D(0 if temperature_difference and dimension == 'temperature' else offset)


def numeric_match(prediction, reference, policy=None, counted_object_check=False):
    # Dùng độ chính xác riêng cho phép đổi đơn vị và tính chênh lệch.
    # Làm tròn quá sớm có thể biến sai số khác 0 thành 0.
    """So đáp án số với tham chiếu trong ngữ cảnh số thập phân có độ chính xác cao."""
    with localcontext() as ctx:
        ctx.prec = 120
        ctx.traps[Inexact] = True
        return _numeric_match(prediction, reference, policy, counted_object_check)


def reference_counter(reference):
    """Lấy tên vật được đếm từ tham chiếu. Trả về chuỗi rỗng nếu chỉ có số."""
    try:
        return parse_numeric(reference.get('answer', ''))[1].casefold().strip()
    except (ValueError, SyntaxError, DecimalException, ZeroDivisionError, OverflowError):
        return ''


def _numeric_match(prediction, reference, policy=None, counted_object_check=False):
    """Kiểm tra đơn vị, quy đổi và áp dụng dung sai, trả về lí do nếu không đọc được số hoặc đơn vị."""
    policy = policy or {}
    ref = reference['numeric']
    try:
        value, unit = parse_numeric(prediction)
        target_unit = ref['unit']
        if target_unit == '1' and unit.casefold() in COUNTERS:
            if counted_object_check and unit.casefold() not in ('', '1'):
                expected = reference_counter(reference)
                if expected not in ('', '1') and unit.casefold().strip() != expected:
                    return {'correct': False, 'reason': 'wrong_counted_object'}
            unit = '1'
        elif not unit and policy.get('allow_implicit_unit'):
            unit = target_unit
        elif not unit and policy.get('allow_dimensionless_ratio'):
            unit = '1'
        rd, rf, ro = unit_info(target_unit, policy.get('temperature_difference', False))
        pd, pf, po = unit_info(unit, policy.get('temperature_difference', False))
        if pd != rd:
            return {'correct': False, 'reason': 'wrong_dimension'}
        delta = abs((value*pf+po) - (D(str(ref['value']))*rf+ro))
        relative = D(str(policy.get('relative_tolerance', ref.get('relative_tolerance', 0))))
        absolute = D(str(ref['absolute_tolerance']))
        if not relative.is_finite() or not absolute.is_finite() or min(relative,absolute) < 0:
            raise ValueError('Tolerances must be finite and nonnegative.')
        # Tính sai số tương đối theo độ lớn trong đơn vị đã khai báo.
        # Dùng hệ số tỉ lệ để tránh cộng độ lệch nhiệt độ vào mẫu số.
        tolerance = max(absolute, relative*abs(D(str(ref['value']))))*abs(rf)
        return {'correct': delta <= tolerance, 'reason': 'within_tolerance' if delta <= tolerance else 'outside_tolerance',
                'absolute_error_canonical': str(delta), 'tolerance_canonical': str(tolerance)}
    except (ValueError, SyntaxError, DecimalException, ZeroDivisionError, OverflowError):
        return {'correct': False, 'reason': 'parse_or_unit_error'}


INSUFFICIENCY_MARKERS = ('insufficient information', 'insufficient data', 'not enough information', 'not enough data',
                         'cannot be determined', 'can not be determined', 'không đủ dữ kiện', 'chưa đủ dữ kiện',
                         'không đủ thông tin', 'chưa đủ thông tin')


def expresses_insufficiency(text):
    """Nhận các cách diễn đạt đã quy định cho câu trả lời thiếu dữ kiện."""
    s = canonical_text(text).casefold()
    return any(m in s for m in INSUFFICIENCY_MARKERS)


def boolean_value(text):
    """Nhận diện đáp án có hoặc không trong hai ngôn ngữ và trả về None nếu không nhận diện được."""
    s = canonical_text(text).casefold()
    if s in {'có', 'đúng', 'yes', 'true'}: return True
    if s in {'không', 'sai', 'no', 'false'}: return False
    return None


def score_answer(prediction, reference, policy=None, *, scorer_revision=LEGACY_SCORER,
                 reference_language=None):
    """Chấm câu trả lời theo loại đáp án và phiên bản bộ chấm rồi trả về các điểm cùng quy tắc đã dùng."""
    if scorer_revision not in SCORER_REVISIONS:
        raise ValueError('Unknown scorer revision')
    if scorer_revision in ENGLISH_CANDIDATES and reference_language not in ('en', 'vi'):
        raise ValueError('Candidate requires explicit reference language')
    policy = policy or {}
    p, r = normalize_text(prediction), normalize_text(reference['answer'])
    em = p == r
    pc, rc = Counter(p.split()), Counter(r.split())
    overlap = sum((pc & rc).values())
    f1 = (2*overlap/(sum(pc.values())+sum(rc.values()))) if pc or rc else 1.0
    cp, cr = canonical_text(prediction), canonical_text(reference['answer'])
    primary, method = bool(cp) and cp == cr, 'case_preserving_canonical_match'
    numeric = None
    if reference['answer_type'] == 'numeric':
        numeric = numeric_match(prediction, reference, policy,
                                counted_object_check=scorer_revision in COUNTED_OBJECT_CHECK)
        if (scorer_revision in ENGLISH_CANDIDATES and reference_language == 'en'
                and not numeric['correct']):
            from .numeric_english_candidate import additional_numeric_match
            additional = additional_numeric_match(prediction, reference, policy)
            if additional is not None:
                numeric = additional
        primary, method = numeric['correct'], 'numeric_value_unit'
    elif reference['answer_type'] == 'boolean':
        pv = boolean_value(prediction)
        rv = policy.get('boolean_target', boolean_value(reference['answer']))
        # Đối chiếu cả câu tham chiếu để tránh nhận nhầm tiền tố của đáp án sai.
        if cp == cr and isinstance(rv, bool): pv = rv
        primary, method = pv is not None and rv is not None and pv == rv, 'boolean'
        # Khi nhãn xác nhận hình thiếu dữ kiện, chấm theo trạng thái đó.
        # Các cách diễn đạt được khai báo đều có thể được tính đúng.
        # Chỉ áp dụng quy tắc này cho câu có nhãn tương ứng.
        if (not primary and rv is False and expresses_insufficiency(reference['answer'])
                and expresses_insufficiency(prediction)):
            primary, method = True, 'answerability_class'
    elif cp and any(cp == canonical_text(a) for a in policy.get('accepted_aliases', [])):
        primary, method = True, 'preregistered_alias'
    en_canonical = None
    if scorer_revision in (CANDIDATE_V3_SCORER, CANDIDATE_V4_SCORER) and reference_language == 'en':
        if scorer_revision == CANDIDATE_V4_SCORER:
            from . import en_canonical_v4 as v3
        else:
            from . import en_canonical_v3 as v3
        if reference['answer_type'] in ('text', 'symbolic'):
            en_canonical = int(v3.canonical_match(prediction, reference['answer']))
            if not primary and en_canonical:
                primary, method = True, 'en_canonical_match'
            elif not primary and v3.choice_match(prediction, reference):
                primary, method = True, 'en_choice_option'
        elif reference['answer_type'] == 'numeric' and not primary and v3.bare_count_match(prediction, reference):
            primary, method = True, 'en_bare_count_noun'
    return {'en_canonical_match': en_canonical,'exact_match': int(em), 'token_f1': f1,
            'canonical_exact_match': int(bool(cp) and (cp == cr or
                any(cp == canonical_text(a) for a in policy.get('accepted_aliases', [])))),
            'primary_correct': bool(primary),
            'primary_method': method, 'numeric': numeric}


def fact_retention(reference, judgments):
    """Kiểm tra đủ nhãn đánh giá cho các chi tiết bắt buộc trong ảnh rồi đếm số giữ đúng, đọc sai và bỏ sót."""
    required = set(reference['required_visual_fact_ids'])
    if set(judgments) != required or any(v not in {'kept','misread','omitted'} for v in judgments.values()):
        raise ValueError('Exactly one explicit kept/misread/omitted judgment per required fact is needed')
    counts = Counter(judgments.values())
    return {'required': len(required), 'kept': counts['kept'], 'misread': counts['misread'],
            'omitted': counts['omitted'], 'retained_fraction': counts['kept']/len(required) if required else None}
