"""Đối chiếu các cặp từ chỉ hướng Việt và Anh để báo trường hợp bản dịch có dấu hiệu đảo hướng."""
from __future__ import annotations
import re

# Cố định thứ tự hai hướng trong mỗi cặp để so sánh hai ngôn ngữ.
# Nhận cụm dài rồi đánh dấu phần đã khớp
# để không đếm một phần của cụm như một hướng thứ hai.
VI = {
    'clockwise': r'cùng chiều kim đồng hồ|theo chiều kim đồng hồ|chiều kim đồng hồ',
    'counterclockwise': r'ngược chiều kim đồng hồ|ngược kim đồng hồ',
    'into_page': r'đi vào trong trang|vào trong trang|hướng vào trong|vào mặt phẳng hình|vuông góc.{0,12}đi vào',
    'out_of_page': r'ra khỏi trang|hướng ra ngoài|hướng ra khỏi|đi ra khỏi trang',
    'left': r'(?:bên|phía|sang|về|qua|đầu|tay|ở)\s+(?:phía\s+|bên\s+)?trái(?!\s+đất)|\bcực\s+trái|\btrái\.?$',
    'right': r'(?:bên|phía|sang|về|qua|đầu|tay|ở)\s+(?:phía\s+|bên\s+)?phải|\bcực\s+phải|\bphải\.?$',
    'up': r'(?:hướng|chiều|phía|bên|ở)\s+(?:lên|trên)|đi\s+lên|\blên\s+trên|trên\s+cùng|chiều\s+từ\s+dưới\s+lên',
    'down': r'(?:hướng|chiều|phía|bên|ở)\s+(?:xuống|dưới)|đi\s+xuống|dưới\s+cùng|chiều\s+từ\s+trên\s+xuống',
    'same_direction': r'cùng chiều|cùng hướng|cùng phương chiều',
    'opposite_direction': r'ngược chiều|ngược hướng',
    'increase': r'\btăng\b',
    'decrease': r'\bgiảm\b',
    'greater': r'lớn hơn|nhiều hơn|cao hơn|mạnh hơn',
    'smaller': r'nhỏ hơn|ít hơn|thấp hơn|yếu hơn',
    'toward': r'về phía|lại gần|tiến lại|hướng tới|hướng về',
    'away': r'ra xa|rời xa|ra khỏi vùng|xa dần',
    'north': r'cực\s+bắc',
    'south': r'cực\s+nam\b',
    'positive': r'\bdương\b|tích điện dương',
    'negative': r'\bâm\b|tích điện âm',
    'parallel': r'song song',
    'perpendicular': r'vuông góc',
}
EN = {
    'clockwise': r'(?<!counter)(?<!counter-)(?<!anti)(?<!anti-)clockwise',
    'counterclockwise': r'counter-?clockwise|anti-?clockwise',
    'into_page': r'into the (?:page|plane|paper|screen)|going into|inward',
    'out_of_page': r'out of the (?:page|plane|paper|screen)|coming out|outward',
    'left': r'\bleft(?:ward|wards)?\b',
    'right': r'\bright(?:ward|wards)?\b(?!-hand)(?! answer)(?! hand)',
    'up': r'\bupward(?:s)?\b|\bup\b|\bupper\b|\babove\b|\btop\b',
    'down': r'\bdownward(?:s)?\b|\bdown\b|\blower\b|\bbelow\b|\bbottom\b',
    'same_direction': r'same direction|same way|in the same',
    'opposite_direction': r'opposite direction|opposite way|opposite to|in opposite|opposite',
    'increase': r'\bincreas\w*|\brise[sn]?\b|\brising\b|\bgrows?\b|\bgrew\b',
    'decrease': r'\bdecreas\w*|\bfall[s]?\b|\bfalling\b|\bdrops?\b|\breduc\w*',
    'greater': r'\bgreater\b|\blarger\b|\bbigger\b|\bhigher\b|\bmore than\b|\bstronger\b',
    'smaller': r'\bsmaller\b|\bless\b|\bfewer\b|\blower than\b|\bweaker\b',
    'toward': r'\btoward(?:s)?\b|\bcloser\b|\bapproach\w*',
    'away': r'\baway from\b|\bfarther\b|\bfurther from\b|\bmoving away\b',
    'north': r'\bnorth\b',
    'south': r'\bsouth\b',
    'positive': r'\bpositive(?:ly)?\b',
    'negative': r'\bnegative(?:ly)?\b',
    'parallel': r'\bparallel\b',
    'perpendicular': r'\bperpendicular\b|\bat right angles?\b|\borthogonal\b',
}
PAIRS = [('clockwise', 'counterclockwise'), ('into_page', 'out_of_page'), ('left', 'right'), ('up', 'down'),
         ('same_direction', 'opposite_direction'), ('increase', 'decrease'), ('greater', 'smaller'),
         ('toward', 'away'), ('north', 'south'), ('positive', 'negative'), ('parallel', 'perpendicular')]

# Xét khái niệm cụ thể trước để tránh lấy mất chữ của cụm dài.
ORDER = ['counterclockwise', 'clockwise', 'into_page', 'out_of_page', 'same_direction', 'opposite_direction']
ORDER += [k for k in VI if k not in ORDER]


def count_terms(text, language):
    """Đếm số lần mỗi khái niệm xuất hiện. Che đoạn đã khớp để mỗi cụm chỉ được tính một lần."""
    patterns = VI if language == 'vi' else EN
    working = text.lower().strip()
    counts = {}
    for concept in ORDER:
        found = list(re.finditer(patterns[concept], working))
        if found:
            counts[concept] = len(found)
            for m in reversed(found):
                working = working[:m.start()] + ' ' * (m.end() - m.start()) + working[m.end():]
    return counts


def direction_flags(source, output, target):
    """Trả về dấu hiệu cần xem lại theo ngôn ngữ đích của bản dịch."""
    source_language, output_language = ('vi', 'en') if target == 'English' else ('en', 'vi')
    s, o = count_terms(source, source_language), count_terms(output, output_language)
    flags = []
    for first, second in PAIRS:
        sf, ss, of, os_ = s.get(first, 0), s.get(second, 0), o.get(first, 0), o.get(second, 0)
        if not (sf or ss):
            continue
        if sf and not ss and os_ and not of:
            flags.append(f'flipped:{first}->{second}')
        elif ss and not sf and of and not os_:
            flags.append(f'flipped:{second}->{first}')
        elif not (of or os_):
            flags.append(f'lost:{first}/{second}')
        elif (sf, ss) != (of, os_) and not (sf and ss):
            flags.append(f'count_changed:{first}/{second}:{sf},{ss}->{of},{os_}')
    return flags
