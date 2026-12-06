"""Điền số liệu CSV vào các bảng của luận văn rồi lưu sang một tệp Word mới."""
from __future__ import annotations
import csv
import re
import sys
import zipfile
from pathlib import Path
from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
q = lambda tag: f'{{{W}}}{tag}'
PENDING = 'Chờ'


def text(e):
    """Ghép các đoạn chữ trong phần tử Word và bỏ khoảng trắng ở hai đầu."""
    return ''.join(t.text or '' for t in e.iter(q('t'))).strip()


def find_table(body, number):
    """Tìm bảng sau chú thích mang số đã cho và báo lỗi nếu không thấy bảng tương ứng."""
    caption = re.compile(rf'^Bảng {re.escape(number)}\.\s')
    for p in body.iter(q('p')):
        if not caption.match(text(p)):
            continue
        sibling = p.getnext()
        for _ in range(2):  # Tìm bảng ngay sau chú thích, có thể có một đoạn trống ở giữa.
            if sibling is None:
                break
            if sibling.tag == q('tbl'):
                return sibling
            sibling = sibling.getnext()
    raise ValueError(f'No table follows the caption "Bảng {number}."')


def set_cell(tc, value):
    """Thay nội dung chữ trong ô nhưng giữ các phần tử định dạng của Word."""
    runs = [t for t in tc.iter(q('t'))]
    if not runs:
        raise ValueError('Cell has no text run to keep the formatting from.')
    runs[0].text = value
    for t in runs[1:]:
        t.text = ''


def fill(table, rows, number, force=False):
    """Điền giá trị vào các ô khớp nhãn hàng và tiêu đề cột rồi trả về danh sách thay đổi."""
    trs = table.findall(q('tr'))
    header = [text(tc) for tc in trs[0].findall(q('tc'))]
    by_label = {text(tr.findall(q('tc'))[0]): tr for tr in trs[1:]}
    changed = []
    for row in rows:
        label, *_ = row.values()
        if label not in by_label:
            raise ValueError(f'Bảng {number}: row "{label}" not in the Word table.')
        cells = by_label[label].findall(q('tc'))
        for column, value in list(row.items())[1:]:
            if column not in header:
                raise ValueError(f'Bảng {number}: column "{column}" not in the Word table header {header}.')
            tc = cells[header.index(column)]
            current = text(tc)
            if current == value or value == PENDING:
                continue
            if current != PENDING and not force:
                raise ValueError(f'Bảng {number}, {label} / {column}: cell already holds "{current}"; not overwriting.')
            set_cell(tc, value)
            changed.append((label, column, current, value))
    return changed


def main(argv):
    """Điền số liệu vào các bảng của tài liệu Word và trả về nhật kí các ô đã sửa."""
    if len(argv) < 3:
        raise SystemExit(__doc__)
    source, target, *specs = argv
    source, target = Path(source), Path(target)
    if target.exists():
        raise SystemExit('Output exists; choose a new file.')
    with zipfile.ZipFile(source) as z:
        entries = {i.filename: z.read(i.filename) for i in z.infolist()}
        infos = z.infolist()
    root = etree.fromstring(entries['word/document.xml'])
    body = root.find(q('body'))
    log = []
    for spec in specs:
        number, path = spec.split('=', 1)
        with open(path, newline='', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        log += [(number, *c) for c in fill(find_table(body, number), rows, number)]
    entries['word/document.xml'] = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)
    with zipfile.ZipFile(target, 'x', zipfile.ZIP_DEFLATED) as z:
        for info in infos:
            z.writestr(info, entries[info.filename])
    for number, label, column, old, new in log:
        print(f'Bảng {number} | {label} | {column}: {old} -> {new}')
    print(f'{len(log)} cells filled.')
    return log


if __name__ == '__main__':
    main(sys.argv[1:])
