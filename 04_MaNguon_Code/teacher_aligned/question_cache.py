"""Dịch tự động câu hỏi Validation và ghi bản dịch cố định cho mọi checkpoint. Bộ dịch chỉ nhận câu hỏi."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
from core import read_json, write_json

VERSION='eduvqa-auto-validation-questions-v1'


def payload_digest(value):
    """Băm dữ liệu JSON với thứ tự khóa cố định để đối chiếu nội dung."""
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def validation_questions(rows):
    """Lấy và sắp xếp câu hỏi Validation theo mã, từ chối đầu vào ngoài Train và Validation."""
    if any(r.get('split') not in {'train','validation'} for r in rows):
        raise ValueError('Question-cache preparation accepts Train/Validation only; never Test.')
    result=[]
    for r in rows:
        if r['split']!='validation':continue
        if (r.get('dataset')!='eduvqa' or not isinstance(r.get('question_vi'),str)
                or not r['question_vi'].strip()):raise ValueError('Missing Vietnamese Validation question.')
        result.append({k:r[k] for k in ['id','split','question_vi','image_sha256','source_group_id']})
    if not result or len({r['id'] for r in result})!=len(result):raise ValueError('Empty/duplicate Validation questions.')
    return sorted(result,key=lambda r:r['id'])


def _questions(rows):
    # Giữ tên bộ dữ liệu trong bản ghi chỉ có đầu vào để dùng chung bước kiểm cấu trúc.
    """Trả về danh sách câu hỏi Validation đã được kiểm tra để tạo hoặc áp dụng bộ nhớ đệm."""
    return validation_questions(rows)


def assert_profile(cache,profile):
    """So cấu hình bộ dịch và mã băm với bản đã khóa, báo lỗi nếu thay đổi."""
    if cache.get('execution_profile')!=profile or cache.get('profile_sha256')!=payload_digest(profile):
        raise ValueError('Frozen question translator profile changed.')


def build_cache(rows,translator):
    """Dịch trước câu hỏi Validation và lưu kết quả cùng cấu hình bộ dịch để dùng lại."""
    questions=_questions(rows)
    profile=copy.deepcopy(translator.execution_profile())
    if (not re.fullmatch('[0-9a-f]{40}',str(profile.get('resolved_revision','')))
            or not profile.get('model_id') or profile.get('do_sample') is not False):
        raise ValueError('An exact translator revision and deterministic generation are required.')
    entries=[]
    for q in questions:
        entry=dict(q,translated_question='',error=None)
        try:
            text=translator.translate(q['question_vi'],'English',kind='question')
            if not isinstance(text,str) or not text.strip():raise ValueError('Empty question translation.')
            entry['translated_question']=text
        except (ValueError,RuntimeError,OSError) as error:entry['error']=f'{type(error).__name__}: {error}'
        entries.append(entry)
    cache={'format':VERSION,'execution_profile':profile,'profile_sha256':payload_digest(profile),
        'source_questions_sha256':payload_digest(questions),'entries':entries,
        'input_scope':'automatic_vi_to_en_validation_questions','translator_quality_certified':False,
        'human_approval_added':False,'test_used':False}
    assert_profile(cache,translator.execution_profile())
    return cache


def apply_cache(rows,cache):
    """Đối chiếu phiên bản và mã băm nguồn rồi ghép bản dịch đã lưu vào các mẫu tương ứng."""
    questions=_questions(rows)
    if cache.get('format')!=VERSION or cache.get('source_questions_sha256')!=payload_digest(questions):
        raise ValueError('Frozen cache source questions changed.')
    assert_profile(cache,cache.get('execution_profile'))
    entries=cache.get('entries',[])
    if (len(entries)!=len(questions) or len({e['id'] for e in entries})!=len(entries)
            or {e['id'] for e in entries}!={q['id'] for q in questions}):
        raise ValueError('Question cache must contain exactly the Validation IDs, including failures.')
    by_id={e['id']:e for e in entries};cache_hash=payload_digest(cache);result=[]
    for r in rows:
        if r['split']!='validation':continue
        e=by_id[r['id']]
        allowed={'id','split','question_vi','image_sha256','source_group_id','translated_question','error'}
        if set(e)!=allowed or any(e[k]!=r[k] for k in ['split','question_vi','image_sha256','source_group_id']):
            raise ValueError('Question-cache entry identity changed or unexpected target field present.')
        if not isinstance(e['translated_question'],str) or (not e['translated_question'].strip() and not e['error']):
            raise ValueError('Invalid cached question or missing failure state.')
        copied=copy.deepcopy(r)
        if 'translation_review' in copied:
            copied['approved_reference_translation_review']=copied.pop('translation_review')
        copied['translation_reviewed']=False
        copied['input_translation_scope']='automatic_unedited_question; approved reference targets retained'
        copied.update(question='' if e['error'] else e['translated_question'],
                      _selection_input_mode='frozen_auto_vi',_question_cache_sha256=cache_hash,
                      _input_translation_error=e['error'])
        result.append(copied)
    return result


def main():
    """Nạp đúng phiên bản bộ dịch đã chỉ định và ghi bộ nhớ đệm câu hỏi ra tệp."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-inputs-only',action='store_true')
    p.add_argument('--revision',help='Exact translator model commit; no default branch.')
    p.add_argument('--translator',choices=['qwen','qwen7b','qwen7b-bf16','vinai','vinai-tuned','nllb'],default='qwen')
    a=p.parse_args()
    if a.output.exists():p.error('Use a new cache/input version; never overwrite.')
    rows=read_json(a.data)
    if a.prepare_inputs_only:
        questions=validation_questions(rows)
        write_json(a.output,[dict(q,dataset='eduvqa') for q in questions]);return
    if not a.revision or not re.fullmatch('[0-9a-f]{40}',a.revision):p.error('Execution requires a fixed translator commit.')
    from translate import load_translator
    translator=load_translator(a.translator,a.revision)
    if translator.execution_profile()['resolved_revision']!=a.revision:raise ValueError('Translator revision mismatch.')
    write_json(a.output,build_cache(rows,translator))


if __name__=='__main__':main()
