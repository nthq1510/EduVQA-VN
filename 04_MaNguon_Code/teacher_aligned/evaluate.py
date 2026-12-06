"""Chấm dự đoán theo quy tắc của từng bộ dữ liệu rồi xuất điểm đáp án và lời giải."""
from __future__ import annotations
import argparse
import json
import sys
import types
import hashlib
from pathlib import Path
from core import ROOT, read_json, write_json, sha256, align_predictions


def official_vqa(rows: list[dict], predictions: list[dict], source: Path) -> dict:
    """Chạy bộ chấm VQA chính thức từ nguồn cục bộ. Chuyển cú pháp Python 2 nếu cần."""
    code = source.read_text(encoding='utf-8')
    try:
        compiled = compile(code, str(source), 'exec')
    except SyntaxError:
        # Bộ chấm gốc dùng cú pháp Python 2.
        # Chuyển cú pháp bằng công cụ của Python 3.11 để giữ quy tắc tính điểm gốc.
        from lib2to3.refactor import RefactoringTool, get_fixers_from_package
        code = str(RefactoringTool(get_fixers_from_package('lib2to3.fixes')).refactor_string(code+'\n', str(source)))
        compiled = compile(code, str(source), 'exec')
    module = types.ModuleType('official_vqa_eval')
    exec(compiled, module.__dict__)
    qa = {int(r['question_id']): r['annotation'] for r in rows}
    class LocalVqa:
        """Cung cấp bản ghi và mã câu hỏi theo giao diện mà bộ chấm VQA sử dụng."""
        def __init__(self, records: dict):
            """Lưu bảng bản ghi để bộ chấm truy cập theo mã câu hỏi."""
            self.qa = records
        def getQuesIds(self) -> list[int]:
            """Trả về danh sách mã câu hỏi có trong bảng bản ghi."""
            return list(self.qa)
    res = {int(r['question_id']): {'question_id': int(r['question_id']),
        'answer': p.get('parsed_answer', '')} for r, p in zip(rows, predictions)}
    evaluator = module.VQAEval(LocalVqa(qa), LocalVqa(res), n=2)
    evaluator.evaluate(list(qa))
    return {'metric': 'official VQA Accuracy', 'accuracy': evaluator.accuracy,
            'per_question_accuracy_pct': {str(k):v for k,v in evaluator.evalQA.items()},
            'evaluator_source_sha256': sha256(source), 'evaluated_questions': len(rows),
            'scope': 'selected validation IDs; not full validation unless all IDs were prepared'}


def main() -> None:
    """Chấm tệp dự đoán trên tập và ngôn ngữ tham chiếu được chọn rồi ghi kết quả."""
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--references', type=Path,
                   help='Separate sealed references; --data remains the exact prediction input file.')
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--split', choices=['validation', 'test'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--official-vqa-eval', type=Path)
    p.add_argument('--reference-language', choices=['vi', 'en'], default='vi')
    p.add_argument('--expected-references-sha256',
                   help='Pin the reference file (or --data when no --references) to this SHA-256 before scoring.')
    sys.path.insert(0, str(ROOT/'04_MaNguon_Code'))
    from experiment_v4.scoring import SCORER_REVISIONS, LEGACY_SCORER
    p.add_argument('--scorer-revision', choices=SCORER_REVISIONS, default=LEGACY_SCORER)
    a = p.parse_args()
    if a.output.exists():
        p.error('Choose a new metric artifact path.')
    if a.expected_references_sha256 and sha256(a.references or a.data) != a.expected_references_sha256:
        p.error('Reference file hash differs from the pinned --expected-references-sha256.')
    rows = [r for r in read_json(a.data) if r['split'] == a.split]
    if not rows:
        p.error('Empty evaluation set.')
    if a.references:
        # Đọc cả JSON và JSON Lines để hỗ trợ các bản tham chiếu đã chốt.
        references = (read_json(a.references) if a.references.suffix != '.jsonl' else
                      [json.loads(x) for x in a.references.read_text(encoding='utf-8-sig').splitlines() if x.strip()])
        references = [r for r in references if r.get('split', a.split) == a.split]
        # Khi ghép bản ghi, trường ngôn ngữ có thể còn ghi tiếng Anh
        # dù đáp án mới là tiếng Việt. Cần chặn trường hợp này khi chấm mức A.
        if a.reference_language == 'en' and any(r.get('language') != 'en' for r in references):
            p.error('Level A (--reference-language en) needs English reference rows with language "en".')
        aligned = align_predictions(rows, references)
        merged = []
        for source, reference in zip(rows, aligned):
            for key in ['split','source_group_id','image_id','image_sha256','dataset']:
                if key in source and key in reference and source[key] != reference[key]:
                    p.error('Separate reference identity mismatch: '+key)
            merged.append(dict(source, **reference))
        rows = merged
    predictions = align_predictions(rows, read_json(a.predictions))
    # Giữ đầu ra lỗi trong mẫu số và tính 0 cho đáp án cũng như lời giải.
    predictions = [dict(r, parsed_answer='', parsed_explanation='') if r.get('error')
                   else r for r in predictions]
    datasets = {r['dataset'] for r in rows}
    if len(datasets) != 1:
        p.error('Report each dataset separately.')
    dataset = next(iter(datasets))
    if a.scorer_revision != LEGACY_SCORER and (dataset != 'eduvqa' or any(
            r.get('scoring_contract') != 'eduvqa-v4' for r in rows)):
        p.error('Candidate scorer requires EduVQA v4 records.')
    if dataset == 'eduvqa' and a.reference_language == 'en' and any(
            r.get('language') != 'en' or not (r.get('translation_reviewed') is True
                or (r.get('translation_review') or {}).get('status') == 'approved') for r in rows):
        p.error('Level A needs reviewed English EduVQA references (language "en" and an approved translation).')
    if dataset == 'eduvqa' and a.reference_language == 'vi' and any(
            not isinstance(r.get('answer_vi'), str) and r.get('language') != 'vi' for r in rows):
        p.error('Vietnamese evaluation requires explicit Vietnamese references; no English fallback.')
    if dataset == 'vqav2':
        if not a.official_vqa_eval:
            p.error('Supply the local official vqaEval.py; no approximate normalization fallback.')
        result = official_vqa(rows, predictions, a.official_vqa_eval)
    else:
        sys.path.insert(0, str(ROOT/'04_MaNguon_Code'))
        from experiment_v4 import text_metrics as scorer
        golds = [r.get('answer_vi', r['answer']) if a.reference_language == 'vi' else r['answer'] for r in rows]
        explanations = [r.get('explanation_vi', r.get('explanation', '')) if a.reference_language == 'vi'
                        else r.get('explanation', '') for r in rows]
        answers = [r.get('parsed_answer', '') for r in predictions]
        if dataset == 'scienceqa':
            # Dùng cùng ánh xạ với bước chọn checkpoint trên câu sinh thực tế.
            # Đáp án gốc có thể là chữ cái hoặc nội dung phương án.
            from recovery import generation_score, CHOICE_MATCH_VERSION
            accuracy = generation_score(rows, predictions)['score'] * 100
            result = {'scienceqa_image_subset_choice_accuracy_pct': accuracy,
                      'choice_match_revision': CHOICE_MATCH_VERSION}
        elif all(r.get('scoring_contract') == 'eduvqa-v4' for r in rows):
            from experiment_v4.metrics import score_rows
            refs = [dict(r, answer=gold) for r, gold in zip(rows, golds)]
            summary = score_rows(refs, predictions, scorer_revision=a.scorer_revision,
                                 reference_language=a.reference_language)
            result = {'scoring_contract':'eduvqa-v4',
                'scorer_revision':summary['scorer_revision'],
                'strict_em_pct':summary['exact_match']*100,
                'canonical_em_pct':summary['canonical_exact_match']*100,
                'type_aware_accuracy_pct':summary['type_aware_accuracy']*100,
                'token_f1_pct':summary['token_f1']*100,
                'numeric_n':summary['numeric_n'],
                'numeric_accuracy_pct':summary['numeric_accuracy']*100
                    if summary['numeric_accuracy'] is not None else None}
            from experiment_v4.scoring import normalize_text
            result['per_qa'] = [dict(score, split=row['split'], source_group_id=row['source_group_id'],
                error=prediction.get('error'), image_id=row.get('image_id'),
                reference_answer_sha256=hashlib.sha256(normalize_text(gold).encode()).hexdigest())
                for score,row,prediction,gold in zip(summary['scores'],rows,predictions,golds)]
        else:
            mean = lambda xs: sum(xs)/len(xs)*100
            numeric = [(r, answer) for r, answer in zip(rows, answers) if r.get('numeric_scoring_supported')]
            result = {'strict_em_pct': mean([scorer.compute_exact_match(x, y) for x, y in zip(answers, golds)]),
                'canonical_em_pct': mean([scorer.compute_canonical_match(x, y, r) for x, y, r in zip(answers, golds, rows)]),
                'token_f1_pct': mean([scorer.compute_token_f1(x, y) for x, y in zip(answers, golds)]),
                'numeric_n': len(numeric), 'numeric_accuracy_pct':
                    mean([float(scorer.score_numeric_sample(ans, row)['correct']) for row, ans in numeric]) if numeric else None}
        from experiment_v4.scoring import normalize_text
        tokens = lambda text: normalize_text(text).split()
        result['bleu4_explanation_pct'] = scorer.compute_corpus_bleu4(
            [r.get('parsed_explanation', '') for r in predictions], explanations, tokenizer=tokens) * 100
        result['rougeL_explanation_pct'] = sum(scorer.compute_rouge_l(r.get('parsed_explanation', ''), gold, tokenizer=tokens)
                                             for r, gold in zip(predictions, explanations))/len(rows)*100
        result['explanation_normalization'] = 'NFC_whitespace_case_preserving'
        result['n'] = len(rows)
    result.update(dataset=dataset, split=a.split, prediction_sha256=sha256(a.predictions),
                  dataset_sha256=sha256(a.data), reference_language=a.reference_language, failed_n=sum(bool(r.get('error')) for r in predictions))
    result['references_sha256'] = sha256(a.references) if a.references else sha256(a.data)
    if result.get('per_qa'):
        from experiment_v4.reporting import VERSION
        result['reporting_format'] = VERSION
        run_path = a.predictions.with_suffix('.run.json')
        result['comparison_profile'] = None
        if run_path.is_file():
            run = read_json(run_path)
            if run['data_sha256'] != sha256(a.data) or run['split'] != a.split:
                p.error('Prediction sidecar data/split differs from evaluated data.')
            result['prediction_run_sha256'] = sha256(run_path)
            result['adapter_weights_sha256'] = run.get('adapter_weights_sha256')
            result['comparison_profile'] = dict(dataset_sha256=sha256(a.data), split=a.split,
                references_sha256=result['references_sha256'],
                reference_language=a.reference_language, scorer_revision=summary['scorer_revision'],
                **{k:run.get(k) for k in ['prompt_version','prompt_builder_source_sha256',
                   'parser_revision','max_input','max_new_tokens','answer_only','to_vietnamese',
                   'full_precision_baseline','weights_manifest','translation_model','translation_revision',
                   'question_translation_mode','output_translation_policy','prompt_style','output_parse_mode']},
                image_condition=run.get('image_condition', 'original'))
    write_json(a.output, result)
    print(result)


if __name__ == '__main__':
    main()
