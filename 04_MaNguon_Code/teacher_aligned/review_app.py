"""Mở trang duyệt các cặp Việt, Anh của Train và Validation trên máy cục bộ rồi lưu quyết định của người duyệt."""
from __future__ import annotations
import argparse
import csv
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from core import ROOT, read_json, write_json, resolve_image_path
from translation_review import COLUMNS, source_digest, apply_sheet
from recovery import check_translation


class ReviewSession:
    """Quản lí phiếu duyệt bản dịch, từ đối chiếu nguồn đến lưu quyết định và xuất dữ liệu."""
    def __init__(self, source: Path, sheet: Path):
        """Nạp mẫu Train và Validation rồi đối chiếu từng bản ghi trong phiếu với nguồn."""
        self.source, self.sheet = source, sheet
        self.rows = {r['id']: r for r in read_json(source) if r['split'] in {'train', 'validation'}}
        with sheet.open(encoding='utf-8-sig', newline='') as stream:
            self.records = list(csv.DictReader(stream, delimiter='\t'))
        if len(self.records) != len(self.rows) or {r['id'] for r in self.records} != set(self.rows):
            raise ValueError('Sheet must contain exactly Train/Validation once.')
        for record in self.records:
            source_row = self.rows[record['id']]
            if source_digest(source_row) != record['source_sha256'] or source_row['split'] != record['split']:
                raise ValueError(f'{record["id"]}: sheet does not match source.')

    def progress(self):
        """Hiển thị số mục đã duyệt và số mục còn lại."""
        approved = sum(r['status'] == 'approved' for r in self.records)
        return f'Đã duyệt: {approved}/{len(self.records)} • Còn lại: {len(self.records)-approved}'

    def view(self, index):
        """Trả về ảnh, văn bản gốc, bản dịch và trạng thái duyệt của mục đang xem."""
        index = max(0, min(int(index), len(self.records)-1))
        record = self.records[index]
        row = self.rows[record['id']]
        image = resolve_image_path(row['image_path'], root=ROOT)
        if not image.is_relative_to((ROOT / '03_DuLieu').resolve()):
            raise ValueError('Image path outside project dataset.')
        original = f'Câu hỏi: {row["question"]}\n\nĐáp án: {row["answer"]}\n\nGiải thích: {row.get("explanation", "")}'
        return (index, str(image), f'{index+1}/{len(self.records)} — {record["id"]} — {record["split"]} — {record["status"]}',
                original, record['question_en'], record['answer_en'], record['explanation_en'], record['notes'], self.progress())

    def save(self, index, question, answer, explanation, reviewer, notes, approve=False):
        """Lưu nội dung bản dịch và quyết định duyệt rồi hiển thị mục được chọn tiếp theo."""
        index = int(index)
        record = dict(self.records[index])
        row = self.rows[record['id']]
        if approve:
            if not reviewer.strip():
                raise ValueError('Nhập tên người trực tiếp kiểm tra trước khi duyệt.')
            for field, text in [('question', question), ('answer', answer), ('explanation', explanation)]:
                check_translation(row.get(field, ''), text.strip(), 'English', field)
        record.update(question_en=question.strip(), answer_en=answer.strip(), explanation_en=explanation.strip(),
                      notes=notes, status='approved' if approve else 'pending',
                      reviewer=reviewer.strip() if approve else '',
                      reviewed_at=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat() if approve else '')
        self.records[index] = record
        temp = self.sheet.with_suffix('.writing.tsv')
        with temp.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, delimiter='\t')
            writer.writeheader(); writer.writerows(self.records)
        os.replace(temp, self.sheet)
        if approve:
            order = list(range(index+1, len(self.records))) + list(range(index))
            index = next((i for i in order if self.records[i]['status'] != 'approved'), index)
        return self.view(index)

    def export(self):
        """Áp dụng phiếu duyệt lên dữ liệu nguồn và trả về đường dẫn tệp xuất có ghi thời điểm."""
        rows = apply_sheet(read_json(self.source), self.sheet)
        target = self.sheet.parent / f'eduvqa_trainval_en_reviewed_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.json'
        write_json(target, rows)
        return str(target)


def build_review_app(session):
    """Tạo giao diện Gradio để xem ảnh, chỉnh bản dịch, lưu quyết định và xuất dữ liệu."""
    import gradio as gr
    first = next((i for i, r in enumerate(session.records) if r['status'] != 'approved'), 0)
    initial = session.view(first)
    with gr.Blocks(title='Duyệt bản dịch EduVQA') as app:
        gr.Markdown('# Duyệt bản dịch Train / Validation\n'
            'Bản nháp do máy dịch tạo, có thể sai. Đối chiếu ảnh và tiếng Việt, sửa tiếng Anh rồi mới duyệt. '
            'Nếu chưa chắc, lưu nháp và để người có chuyên môn kiểm tra. Tập Test không có trong màn hình này.')
        progress = gr.Textbox(value=initial[-1], label='Tiến độ', interactive=False)
        reviewer = gr.Textbox(label='Tên người trực tiếp duyệt', placeholder='Nhập tên của bạn; không tự điền tên người khác')
        index = gr.State(first)
        record_id = gr.Textbox(value=initial[2], label='Bản ghi hiện tại', interactive=False)
        with gr.Row():
            image = gr.Image(value=initial[1], label='Ảnh gốc để đối chiếu', interactive=False)
            original = gr.Textbox(value=initial[3], label='Nội dung gốc tiếng Việt', lines=10, interactive=False)
        question = gr.Textbox(value=initial[4], label='Câu hỏi tiếng Anh — chỉnh sửa tại đây', lines=2)
        answer = gr.Textbox(value=initial[5], label='Đáp án tiếng Anh — chỉnh sửa tại đây', lines=2)
        explanation = gr.Textbox(value=initial[6], label='Giải thích tiếng Anh — chỉnh sửa tại đây', lines=4)
        notes = gr.Textbox(value=initial[7], label='Ghi chú / lỗi cần kiểm tra', lines=2)
        with gr.Row():
            previous = gr.Button('Câu trước')
            following = gr.Button('Câu tiếp — không lưu chỉnh sửa')
            save = gr.Button('Lưu nháp — chưa duyệt')
            approve = gr.Button('Lưu và duyệt câu này', variant='primary')
        outputs = [index, image, record_id, original, question, answer, explanation, notes, progress]
        def safe_save(*values, approve=False):
            """Lưu thay đổi trên giao diện và hiển thị thông báo nếu dữ liệu người duyệt nhập chưa hợp lệ."""
            try:
                saved_id = session.records[int(values[0])]['id']
                result = session.save(*values, approve=approve)
                if approve:
                    gr.Info(f'Đã lưu duyệt {saved_id}. '+session.progress())
                else:
                    gr.Info(f'Đã lưu nháp {saved_id}; chưa đánh dấu duyệt.')
                return result
            except ValueError as error:
                raise gr.Error(str(error))
        args = [index, question, answer, explanation, reviewer, notes]
        save.click(safe_save, args, outputs, api_name=False)
        approve.click(lambda *values: safe_save(*values, approve=True), args, outputs, api_name=False)
        previous.click(lambda i: session.view(i-1), [index], outputs, api_name=False)
        following.click(lambda i: session.view(i+1), [index], outputs, api_name=False)
        export = gr.Button(f'Tạo file train sau khi đủ {len(session.records)} câu được duyệt')
        exported = gr.File(label='Dataset đã duyệt — lưu file này để chạy kiểm tra trước train')
        def safe_export():
            """Xuất dữ liệu từ phiên duyệt và hiển thị lỗi kiểm tra ngay trên giao diện."""
            try: return session.export()
            except ValueError as error: raise gr.Error(str(error))
        export.click(safe_export, outputs=[exported], api_name=False)
    return app


def main():
    """Mở phiên duyệt bản dịch trên máy cục bộ với tệp nguồn và phiếu đã chỉ định."""
    p = argparse.ArgumentParser()
    # Dùng đường dẫn được truyền vào để người duyệt mở đúng bản dữ liệu.
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--sheet', type=Path, required=True)
    p.add_argument('--port', type=int, default=7861)
    p.add_argument('--open-browser', action='store_true')
    args = p.parse_args()
    session = ReviewSession(args.data, args.sheet)
    build_review_app(session).queue(default_concurrency_limit=1).launch(
        server_name='127.0.0.1', server_port=args.port, inbrowser=args.open_browser, share=False)


if __name__ == '__main__': main()
