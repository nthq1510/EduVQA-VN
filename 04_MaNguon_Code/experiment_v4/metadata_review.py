"""Xuất phiếu cho các mục siêu dữ liệu chờ duyệt và nhập lại quyết định có tên người duyệt."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_v4.prepare import ROOT, SOURCE, OUT, read, write, digest


def row_hash(row):
    """Băm bản ghi JSON sau khi sắp xếp khóa để thứ tự trường không ảnh hưởng đến kết quả."""
    return sha256(json.dumps(row,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def prepare_reviews():
    """Ghép câu hỏi với ảnh và tạo danh sách cùng trang HTML cho người duyệt thay đổi nhãn."""
    qa=read(OUT/'qa_reviewed.json');images={i['image_id']:i for i in read(OUT/'images.json')['images']}
    with ZipFile(ROOT/'03_DuLieu/LUU_TRU/nhan_3.1_truoc_chinh_5_viec.zip') as z:
        before={q['id']:q for q in json.loads(z.read('qa_reviewed.json'))}
    queue=[]
    for row in qa:
        if not row['revision_events']:continue
        fields=row['revision_events'][0]['changed_fields']
        checks={'fact_ids_unique':len({f['id'] for f in row['visual_facts']})==len(row['visual_facts']),
            'required_facts_exist':set(row['required_visual_fact_ids'])<={f['id'] for f in row['visual_facts']},
            'question_answer_explanation_unchanged':all(row[k]==before[row['id']][k]
                for k in ('question','answer','explanation')),
            'no_new_human_approval':all(not e['human_reapproval'] for e in row['revision_events'])}
        queue.append({'id':row['id'],'split':row['split'],'source_row_sha256':row_hash(row),
            'image_path':images[row['image_id']]['image_path'],
            'question':row['question'],'answer':row['answer'],'explanation':row['explanation'],
            'changed_fields':fields,'before':{k:before[row['id']][k] for k in fields},
            'after':{k:row[k] for k in fields},'automated_checks':checks,
            'ai_review_scope':'schema/lineage/label-rule audit only; not a new visual physics certification',
            'human_status':'pending','reviewer':'','reviewed_at':'','notes':''})
    write(OUT/'review/metadata_71.json',queue)
    # Trang chỉ để đọc. Quyết định phải đến từ phiếu đã điền.
    from html import escape
    cards=[]
    for r in queue:
        cards.append('<article><h2>'+escape(r['id'])+' · '+escape(r['split'])+'</h2>'
            '<img loading="lazy" src="../../../'+escape(r['image_path'],quote=True)+'">'
            '<p>'+escape(r['question'])+'</p><p><b>Đáp án:</b> '+escape(r['answer'])+'</p>'
            '<p>'+escape(r['explanation'])+'</p><h3>Trước sửa</h3><pre>'+
            escape(json.dumps(r['before'],ensure_ascii=False,indent=2))+'</pre><h3>Sau sửa</h3><pre>'+
            escape(json.dumps(r['after'],ensure_ascii=False,indent=2))+'</pre></article>')
    (OUT/'review/metadata_71.html').write_text('<!doctype html><meta charset="utf-8">'
        '<title>71 QA cần duyệt metadata</title><style>body{font:16px system-ui;max-width:1100px;'
        'margin:32px auto;padding:0 20px}article{border-top:2px solid #bbb;padding:24px 0;'
        'display:flow-root}img{max-width:45%;max-height:420px;float:right;margin:0 0 20px 24px}'
        'pre{white-space:pre-wrap;background:#f3f5f7;padding:16px}</style>'
        '<h1>71 QA đã sửa metadata — chờ người duyệt</h1><p>Trang đối chiếu chỉ để đọc. '
        'Nội dung câu hỏi, đáp án, lời giải đã giữ nguyên. Quyết định được nhập trong '
        'metadata_71.json với tên và thời điểm thực; AI không được tính là người duyệt.</p>'+
        ''.join(cards),encoding='utf-8')
    return queue


def apply_reviews(queue):
    """Kiểm tra danh sách quyết định duyệt, kể cả thời điểm duyệt, rồi lập bảng tra theo mã câu hỏi."""
    qa={q['id']:q for q in read(OUT/'qa_reviewed.json')}
    expected={k for k,v in qa.items() if v['revision_events']}
    ids=[r['id'] for r in queue]
    if len(set(ids))!=len(ids) or set(ids)!=expected:raise ValueError('Review must cover exactly 71 IDs')
    for r in queue:
        if r['source_row_sha256']!=row_hash(qa[r['id']]):raise ValueError('Review content changed')
        if r['human_status']!='approved' or not r['reviewer'].strip():raise ValueError('Named approval missing')
        when=datetime.fromisoformat(r['reviewed_at'].replace('Z','+00:00'))
        if when.tzinfo is None:raise ValueError('Review needs timezone')
    return {r['id']:r for r in queue}


def serve_review(path, port):
    """Mở trang xem nhãn trên máy cục bộ để người duyệt đối chiếu."""
    import gradio as gr
    import os
    from zoneinfo import ZoneInfo
    rows=read(path)
    def view(index):
        """Hiển thị ảnh, nội dung trước và sau đề xuất cùng tiến độ duyệt tại vị trí đã chọn."""
        index=max(0,min(int(index),len(rows)-1));r=rows[index]
        done=sum(x['human_status']=='approved' for x in rows)
        text=f"{r['question']}\n\nĐáp án: {r['answer']}\n\n{r['explanation']}"
        if r.get('reason'):
            text += '\n\nLý do đề xuất: ' + r['reason']
        return (index,str(ROOT/r['image_path']),f"{index+1}/{len(rows)} · {r['id']} · {r['human_status']} · đã duyệt {done}",
                text,json.dumps(r['before'],ensure_ascii=False,indent=2),
                json.dumps(r['after'],ensure_ascii=False,indent=2),r['notes'])
    def approve(index,reviewer,notes):
        """Ghi quyết định của người duyệt bằng thao tác thay tệp rồi mở mục kế tiếp."""
        if not reviewer.strip():raise gr.Error('Nhập tên người thực sự đang duyệt.')
        r=rows[int(index)]
        if r['source_row_sha256']!=row_hash(next(q for q in read(OUT/'qa_reviewed.json') if q['id']==r['id'])):
            raise gr.Error('Nội dung đã đổi; cần xuất lại phiếu duyệt.')
        r.update(human_status='approved',reviewer=reviewer.strip(),
                 reviewed_at=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),notes=notes)
        temp=path.with_suffix('.writing.json');write(temp,rows);os.replace(temp,path)
        return view(min(int(index)+1,len(rows)-1))
    first=next((i for i,r in enumerate(rows) if r['human_status']!='approved'),0)
    initial=view(first)
    with gr.Blocks(title=f'Duyệt {len(rows)} sửa đổi metadata') as app:
        gr.Markdown('# Duyệt metadata EduVQA\nĐối chiếu ảnh và thay đổi trước/sau. '
            'Chỉ bấm duyệt khi đồng ý; chưa chắc thì chuyển câu và ghi lại ID. '
            'Mỗi lần duyệt được lưu trực tiếp vào file JSON trên máy. Đây không phải demo mô hình.')
        reviewer=gr.Textbox(label='Tên người trực tiếp duyệt')
        index=gr.State(first);status=gr.Textbox(value=initial[2],interactive=False,label='Tiến độ')
        with gr.Row():
            image=gr.Image(value=initial[1],interactive=False,label='Ảnh nguồn')
            original=gr.Textbox(value=initial[3],interactive=False,lines=9,label='Nội dung đã duyệt trước đây')
        with gr.Row():
            before=gr.Textbox(value=initial[4],interactive=False,lines=10,label='Metadata trước sửa')
            after=gr.Textbox(value=initial[5],interactive=False,lines=10,label='Metadata sau sửa')
        notes=gr.Textbox(value=initial[6],label='Ghi chú khi đồng ý')
        outputs=[index,image,status,original,before,after,notes]
        with gr.Row():
            prev=gr.Button('Câu trước');following=gr.Button('Câu tiếp — chưa duyệt');ok=gr.Button('Đồng ý và lưu',variant='primary')
        prev.click(lambda i:view(i-1),[index],outputs,api_name=False)
        following.click(lambda i:view(i+1),[index],outputs,api_name=False)
        ok.click(approve,[index,reviewer,notes],outputs,api_name=False)
    app.queue(default_concurrency_limit=1).launch(server_name='127.0.0.1',server_port=port,
                                                 inbrowser=True,share=False)


def main():
    """Chuẩn bị danh sách, mở giao diện hoặc xuất dữ liệu đã duyệt theo chế độ được chọn."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','apply','serve'])
    p.add_argument('--review',type=Path,default=OUT/'review/metadata_71.json')
    p.add_argument('--output',type=Path);p.add_argument('--port',type=int,default=7863);a=p.parse_args()
    if a.mode=='prepare':
        if a.review.exists():p.error('Review already exists; never overwrite decisions')
        print('pending_metadata_reviews',len(prepare_reviews()))
    elif a.mode=='serve':serve_review(a.review,a.port)
    else:
        if not a.output or a.output.exists():p.error('Choose new --output path')
        approvals=apply_reviews(read(a.review));rows=read(OUT/'trainer/train_validation_vi.json')
        for r in rows:
            if r['id'] in approvals:
                r['metadata_reapproval_pending']=False
                r['metadata_approval_record']={k:approvals[r['id']][k] for k in
                    ('reviewer','reviewed_at','source_row_sha256')}
        write(a.output,rows)
        write(a.output.with_suffix('.approval.json'),{'review_sha256':digest(a.review),'reviewed_ids':sorted(approvals)})


if __name__=='__main__':main()
