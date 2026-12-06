"""Huấn luyện adapter trên ScienceQA hoặc EduVQA-VN từ Train và chọn checkpoint trên Validation."""
from __future__ import annotations
import argparse
import math
import random
import subprocess
import shutil
import signal
import uuid
import hashlib
from telemetry import PhaseRecorder
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from core import (ROOT, BACKBONE, read_json, write_json, sha256, audit_rows,
                  assert_train_only, reviewed, resolve_image_path)
from model import load_model, environment
from answer_weighting import answer_token_weights
from visual_facts import apply_reviewed_facts
from recovery import (encode_training_row, training_row, translation_review_valid,
                      checkpoint_improves, require_official_selection)
from validation import generated_validation
from checkpointing import (atomic_json, run_lock, append_event, save_checkpoint,
                           latest_checkpoint, restore_training_state, epoch_order,
                           export_best, digest, console_log, prune_recovery)


class VqaDataset(Dataset):
    """Cung cấp ảnh, câu hỏi và nhãn đã mã hóa cho từng mẫu huấn luyện."""
    def __init__(self, rows: list[dict], model: object, max_input: int, max_target: int, symbol_map: str | None = None,
                 answer_loss_weight: float = 1.0):
        """Lưu dữ liệu, mô hình, giới hạn token và trọng số mất mát của phần đáp án."""
        self.rows, self.model, self.symbol_map = rows, model, symbol_map
        self.qformer_text = bool(getattr(model, 'qformer_text', False))
        self.max_input, self.max_target = max_input, max_target
        self.answer_loss_weight = answer_loss_weight

    def __len__(self) -> int:
        """Trả về số mẫu có thể lấy từ tập huấn luyện."""
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        """Đọc ảnh và mã hóa văn bản của mẫu tại chỉ số đã cho, thêm trọng số token khi cần."""
        row = self.rows[index]
        path = resolve_image_path(row['image_path'], root=ROOT)
        if sha256(path) != row['image_sha256']:
            raise ValueError(f'Image hash mismatch: {row["id"]}')
        with Image.open(path) as im:
            pixels = self.model.processor(im.convert('RGB'))
        tokenizer = self.model.backbone.t5_tokenizer
        inputs, labels = encode_training_row(row, tokenizer, self.max_input, self.max_target,
                                             symbol_map=self.symbol_map, return_tensors='pt')
        target = labels[0]
        item = {'images': pixels, 'input_ids': inputs.input_ids[0], 'labels': target}
        if self.qformer_text:
            # Nhánh Q-Former có đọc chữ dùng câu hỏi tiếng Anh gốc, trước khi thêm mẫu nhắc cho T5.
            item['qformer_input_ids'] = self.model.qformer_tokens([row['question']], device='cpu')['qformer_input_ids'][0]
        if self.answer_loss_weight != 1:
            item['token_weights'] = answer_token_weights(row, tokenizer, target.tolist(),
                                                         self.symbol_map, self.answer_loss_weight)
        return item


def collate(items: list[dict], pad_id: int) -> dict:
    """Ghép mẫu thành lô và đệm các chuỗi có độ dài khác nhau, kể cả trọng số token nếu có."""
    from torch.nn.utils.rnn import pad_sequence
    ids = pad_sequence([x['input_ids'] for x in items], batch_first=True, padding_value=pad_id)
    batch = {'images': torch.stack([x['images'] for x in items]), 'input_ids': ids,
        'attention_mask': ids.ne(pad_id).long(),
        'labels': pad_sequence([x['labels'] for x in items], batch_first=True, padding_value=-100)}
    if 'qformer_input_ids' in items[0]:
        q = pad_sequence([x['qformer_input_ids'] for x in items], batch_first=True, padding_value=0)
        batch['qformer_input_ids'], batch['qformer_attention_mask'] = q, q.ne(0).long()
    if 'token_weights' in items[0]:
        batch['token_weights'] = pad_sequence([x['token_weights'] for x in items],
                                              batch_first=True, padding_value=0)
    return batch


def move(batch: dict) -> dict:
    """Chuyển lô sang GPU, dùng số thực 16 bit cho ảnh và giữ kiểu của các tensor còn lại."""
    return {k: v.to('cuda', dtype=torch.float16 if k == 'images' else v.dtype) for k, v in batch.items()}


def main() -> None:
    """Đọc cấu hình, khóa thư mục đầu ra và khởi động lượt học mới hoặc tiếp tục từ bản lưu."""
    p = argparse.ArgumentParser()
    p.add_argument('--resume', action='store_true', help='Resume the same verified run, not adapter-only warm-start.')
    p.add_argument('--save-every-steps', type=int, default=10, help='Recovery interval in optimizer updates; epoch boundaries also save.')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--adapter-init', type=str)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--max-input', type=int, default=384)
    p.add_argument('--max-target', type=int, default=512)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--allow-unreviewed-exploratory', action='store_true')
    p.add_argument('--scienceqa-answer-format', choices=['text', 'letter'], default='text')
    p.add_argument('--generation-validation-limit', type=int, default=0, help='0 evaluates all Validation rows.')
    p.add_argument('--generation-max-new-tokens', type=int, default=192)
    p.add_argument('--vietnamese-selection', action='store_true',
                   help='Bounded smoke only: score Vietnamese answers after output translation; not runtime certification.')
    p.add_argument('--selection-input-mode',choices=['reviewed_en_diagnostic','frozen_auto_vi'],default='reviewed_en_diagnostic')
    p.add_argument('--question-cache',type=Path,help='Frozen automatic Validation question cache; never Test.')
    p.add_argument('--output-translator-revision', help='Exact 40-character model commit for Vietnamese selection.')
    p.add_argument('--output-translator', choices=['qwen', 'qwen7b', 'qwen7b-bf16', 'vinai', 'vinai-tuned', 'nllb'], default='qwen',
                   help='Translator backend; must be the one that built --question-cache.')
    p.add_argument('--eduvqa-selection', choices=['strict_em', 'type_aware'], default='strict_em',
                   help='EduVQA checkpoint criterion: strict EM (legacy) or type-aware accuracy (canonical EM + value-unit + answerability class); token F1 then loss break ties.')
    p.add_argument('--protocol-amendment-date', help='YYYY-MM-DD the selection criterion was decided, before any Test result.')
    p.add_argument('--protocol-amendment-ref', type=Path, help='File recording the decision (its hash is stored in run.json).')
    p.add_argument('--preflight-only', action='store_true', help='Check review and token budgets on CPU; do not train.')
    p.add_argument('--symbol-map', choices=['none', 't5-tags-v1'], default='none',
                   help='Rewrite characters Flan-T5 maps to <unk> as reversible tags in row fields (symbol_map.py); none keeps earlier runs.')
    p.add_argument('--seed', type=int, default=42, help='Seeds Python/torch RNG, epoch order and loaders; 42 reproduces earlier runs.')
    p.add_argument('--early-stop-patience', type=int, default=0,
                   help='Stop after this many consecutive epochs without lower Validation loss; 0 runs all --epochs.')
    p.add_argument('--checkpoint-rule', choices=['score', 'validation_loss'], default='score',
                   help='score: declared generation metric, then F1/loss ties (earlier runs). validation_loss: lowest Validation token loss.')
    p.add_argument('--keep-recovery', type=int, default=0,
                   help='Keep only the newest N recovery checkpoints plus the selected and epoch-end ones; 0 keeps all (earlier runs).')
    p.add_argument('--answer-loss-weight', type=float, default=1.0,
                   help='Separate EduVQA S3 experiment. Weight Answer content during training.')
    p.add_argument('--visual-facts', type=Path,
                   help='Separate S3 experiment. Use a named-reviewed Train/Validation facts overlay.')
    p.add_argument('--qformer-lora', action='store_true',
                   help='Separate S3 experiment (branch E). Add LoRA to Q-Former query/value; ViT stays frozen.')
    p.add_argument('--qformer-rank', type=int, default=8)
    p.add_argument('--qformer-text', action='store_true',
                   help='Separate S3 experiment (branch G). With --qformer-lora: the English question also enters '
                        'the Q-Former (BLIP-2 Sec. 4.3, InstructBLIP); text path from the ViT-L stage-1 checkpoint.')
    p.add_argument('--vit-layers', type=int, choices=[21, 23], default=21,
                   help='CLIP ViT-L blocks run before the Q-Former. 21 = pinned LAVIS 8491f1d (all earlier runs); '
                        '23 = LAVIS fix 42fb6076/a9939492, second-last layer as in BLIP-2 Sec. 3.1.')
    p.add_argument('--t5-lora-targets', choices=['qv', 'all-linear'], default='qv',
                   help='Separate S3 experiment (branch C). all-linear = q,k,v,o,wi_0,wi_1,wo of every Flan-T5 block.')
    args = p.parse_args()
    if args.resume:
        if args.preflight_only or not (args.output/'run.json').is_file():
            p.error('--resume requires an existing run.json and cannot be combined with --preflight-only.')
    elif args.output.exists() and any(f.name!='.run.lock' for f in args.output.iterdir()):
        p.error('Choose a new output directory or explicitly --resume the same verified run.')
    if (args.epochs < 1 or args.accumulation < 1 or args.max_steps < 0
            or args.save_every_steps < 1 or not math.isfinite(args.lr) or args.lr<=0
            or min(args.max_input, args.max_target, args.generation_max_new_tokens) < 1
            or args.generation_validation_limit < 0 or args.seed < 0 or args.early_stop_patience < 0
            or args.keep_recovery == 1 or args.keep_recovery < 0):
        p.error('Invalid epoch/accumulation/step settings.')
    if args.preflight_only:
        return run(args, p)
    with run_lock(args.output):
        with console_log(args.output) as log_path:
            attempt=uuid.uuid4().hex
            with PhaseRecorder(args.output/'phases.jsonl',attempt).phase('training_attempt_wall',reset_peak=False):
                return run(args, p, log_path, attempt=attempt)


def run(args, p, log_path=None, attempt=None):
    """Huấn luyện theo từng vòng, đánh giá trên Validation và lưu tiến độ để có thể chạy tiếp."""
    symbol_map = None if getattr(args, 'symbol_map', 'none') == 'none' else args.symbol_map
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_json(args.data)
    audit = audit_rows(rows)
    answer_weight = getattr(args, 'answer_loss_weight', 1.0)
    fact_path = getattr(args, 'visual_facts', None)
    if not math.isfinite(answer_weight) or answer_weight < 1:
        p.error('--answer-loss-weight must be finite and at least 1.')
    qformer_lora = getattr(args, 'qformer_lora', False)
    t5_targets = getattr(args, 't5_lora_targets', 'qv')
    interventions = sum([answer_weight != 1, bool(fact_path), bool(qformer_lora), t5_targets != 'qv'])
    if interventions and (
            interventions > 1 or args.adapter_init or args.vietnamese_selection
            or any(r.get('dataset') != 'eduvqa' for r in rows)):
        p.error('Run one EduVQA S3 intervention at a time with a fresh adapter and reviewed English input.')
    qformer_text = getattr(args, 'qformer_text', False)
    vit_layers = getattr(args, 'vit_layers', 21)
    if qformer_text and not qformer_lora:
        p.error('--qformer-text (branch G) requires --qformer-lora.')
    if qformer_lora and getattr(args, 'qformer_rank', 8) < 1:
        p.error('--qformer-rank must be positive.')
    if any(row['split'] not in {'train','validation'} for row in rows):
        p.error('The training runner accepts Train/Validation files only; never load Test targets.')
    if args.vietnamese_selection:
        import re
        if not args.output_translator_revision or not re.fullmatch('[0-9a-f]{40}', args.output_translator_revision):
            p.error('Vietnamese selection requires an immutable output translator commit.')
        if any(r.get('dataset') != 'eduvqa' or r.get('scoring_contract') != 'eduvqa-v4'
               or not isinstance(r.get('answer_vi'), str) or not r['answer_vi'].strip() for r in rows):
            p.error('Vietnamese selection requires EduVQA v4 rows with Vietnamese reference answers.')
    elif args.output_translator_revision:
        p.error('--output-translator-revision requires --vietnamese-selection.')
    if args.selection_input_mode=='frozen_auto_vi' and (not args.vietnamese_selection or not args.question_cache):
        p.error('Automatic question selection requires --vietnamese-selection and --question-cache.')
    if args.question_cache and args.selection_input_mode!='frozen_auto_vi':
        p.error('--question-cache requires --selection-input-mode frozen_auto_vi.')
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'validation']
    assert_train_only(train)
    if not val:
        p.error('Validation split is required for checkpoint selection.')
    if any(r.get('scoring_contract') == 'eduvqa-v4' and r.get('metadata_reapproval_pending')
           for r in train + val):
        p.error('EduVQA v4 metadata revisions still require actual reviewer approval; '
                'do not auto-promote AI review to human approval.')
    pending = [r['id'] for r in train + val if r['dataset'] == 'eduvqa' and not reviewed(r)]
    untranslated_review = [r['id'] for r in train + val if r['dataset'] == 'eduvqa'
                           and (r.get('language') != 'en' or not translation_review_valid(r))]
    if untranslated_review:
        p.error(f'{len(untranslated_review)} Train/Val translations lack a valid named approval tied to their content. '
                'Use translation_review.py; exploratory mode does not bypass this requirement.')
    if pending and not args.allow_unreviewed_exploratory:
        p.error(f'{len(pending)} Train/Val labels lack named human review.')
    facts_hash = None
    if fact_path:
        try:
            modified, facts_hash = apply_reviewed_facts(rows, args.data, fact_path)
        except (ValueError, OSError, KeyError, TypeError) as error:
            p.error(f'Invalid visual facts overlay: {error}')
        train = [r for r in modified if r['split'] == 'train']
        val = [r for r in modified if r['split'] == 'validation']
    train = [training_row(r, args.scienceqa_answer_format) for r in train]
    val = [training_row(r, args.scienceqa_answer_format) for r in val]
    question_cache=None
    if args.selection_input_mode=='frozen_auto_vi':
        from question_cache import apply_cache
        question_cache=read_json(args.question_cache)
        val=apply_cache(val,question_cache)
        if any(r.get('_input_translation_error') for r in val):
            p.error('Frozen question cache contains failures; keep all IDs and review the translator before training.')
    checked_images = {}
    for row in train + val:
        path = resolve_image_path(row['image_path'], root=ROOT)
        if path not in checked_images:
            if not path.is_file():
                p.error(f'Missing image before training: {row["id"]}')
            checked_images[path] = sha256(path)
        if checked_images[path] != row['image_sha256']:
            p.error(f'Image changed before training: {row["id"]}')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-xl')
    token_errors = []
    for row in train + val:
        try:
            _, labels = encode_training_row(row, tokenizer, args.max_input, args.max_target, symbol_map=symbol_map)
            if answer_weight != 1 and row['split'] == 'train':
                answer_token_weights(row, tokenizer, labels, symbol_map, answer_weight)
        except ValueError as error:
            token_errors.append(str(error))
    if token_errors:
        p.error(f'{len(token_errors)} examples exceed token budgets. No model loaded, no labels truncated. '
                + '; '.join(token_errors[:10]))
    if args.preflight_only:
        print({'ready_for_gpu_smoke_test': True, 'train': len(train), 'validation': len(val),
               'max_input': args.max_input, 'max_target': args.max_target})
        return
    amendment = None
    if args.protocol_amendment_date or args.protocol_amendment_ref:
        if not (args.protocol_amendment_date and args.protocol_amendment_ref and args.protocol_amendment_ref.is_file()):
            p.error('A protocol amendment needs both --protocol-amendment-date and an existing --protocol-amendment-ref file.')
        amendment = {'date': args.protocol_amendment_date, 'selection_metric': args.eduvqa_selection,
                     'selection_input_mode': args.selection_input_mode, 'checkpoint_rule': args.checkpoint_rule,
                     'early_stop_patience': args.early_stop_patience, 'max_epochs': args.epochs,
                     'reference_sha256': sha256(args.protocol_amendment_ref)}
    try:
        require_official_selection(rows, args.max_steps, amendment)
    except ValueError as error:
        p.error(str(error))
    # Kiểm thông tin nhận diện lượt chạy trước khi nạp trọng số lớn.
    # Đường dẫn có thể đổi nhưng dữ liệu, mã, tham số học và adapter đầu phải khớp.
    source_hashes = {f.name:sha256(f) for f in Path(__file__).parent.glob('*.py')}
    if symbol_map:
        source_hashes['symbol_map_t5_v1.json']=sha256(Path(__file__).with_name('symbol_map_t5_v1.json'))
    for name in ['metrics.py','scoring.py']:
        source_hashes['experiment_v4/'+name]=sha256(ROOT/'04_MaNguon_Code/experiment_v4'/name)
    previous_run=read_json(args.output/'run.json') if args.resume else None
    initial_hash=(previous_run['initial_adapter_sha256'] if args.resume else
                  sha256(Path(args.adapter_init)/'adapter_model.safetensors') if args.adapter_init else None)
    if args.resume and args.adapter_init and sha256(Path(args.adapter_init)/'adapter_model.safetensors')!=initial_hash:
        p.error('Initial adapter changed; this is not the same run.')
    contract={'format':'eduvqa-training-contract-v1','backbone':BACKBONE,
        'data_sha256':sha256(args.data),'source_hashes':source_hashes,'initial_adapter_sha256':initial_hash,
        'settings':{k:v for k,v in vars(args).items() if k not in
                    {'data','output','adapter_init','resume','preflight_only','question_cache','protocol_amendment_ref','visual_facts'}},
        'question_cache_sha256':sha256(args.question_cache) if args.question_cache else None,
        'protocol_amendment':amendment,'seed':args.seed}
    if facts_hash:
        contract['visual_facts_sha256'] = facts_hash
    recovery=None
    if args.resume:
        if previous_run['recovery_contract']['run']!=contract:
            p.error('Resume contract changed (data/code/settings); use a separate new run.')
        for name,h in previous_run['snapshot_files'].items():
            file=(args.output/name).resolve()
            if not file.is_relative_to(args.output.resolve()) or digest(file)!=h:
                p.error('Run provenance snapshot is missing or changed: '+name)
        recovery=latest_checkpoint(args.output,previous_run['recovery_contract'])
    adapter=str(recovery['path']/'adapter') if recovery else args.adapter_init
    attempt=attempt or uuid.uuid4().hex
    recorder=PhaseRecorder(args.output/'phases.jsonl',attempt=attempt)
    def save_recovery(*positional,**keywords):
        """Lưu bản phục hồi với đúng các thành phần đã tinh chỉnh và ghi thời gian thao tác."""
        if qformer_lora and 'save_adapter' not in keywords:
            from model import save_qformer_lora
            def save_both(folder):
                """Lưu cả bộ trọng số tinh chỉnh của T5 và LoRA của Q-Former vào cùng thư mục."""
                model.t5.save_pretrained(str(folder),safe_serialization=True)
                save_qformer_lora(model.backbone.Qformer,folder,args.qformer_rank,text_input=qformer_text)
            keywords['save_adapter']=save_both
        if vit_layers!=21:
            from model import save_vit_layers
            inner=keywords.get('save_adapter') or (lambda folder: model.t5.save_pretrained(str(folder),safe_serialization=True))
            def save_with_vit(folder,inner=inner):
                """Lưu bộ trọng số rồi ghi thêm số tầng thị giác để nạp lại đúng kiến trúc."""
                inner(folder);save_vit_layers(folder,vit_layers)
            keywords['save_adapter']=save_with_vit
        with recorder.phase('checkpoint_io',reset_peak=False):
            return save_checkpoint(*positional,**keywords)
    def prune(progress):
        # Giữ checkpoint cuối epoch đã được chọn để có thể phục hồi cùng lịch sử Validation.
        """Dọn các bản phục hồi cũ theo số lượng cần giữ và ghi sự kiện khi có bản bị xóa."""
        if not args.keep_recovery:return
        protected={progress.get('best_checkpoint')}|{read_json(f)['checkpoint'] for f in (args.output/'epochs').glob('epoch-*[0-9].json')}
        removed=prune_recovery(args.output,args.keep_recovery,protected)
        if removed:append_event(args.output,'recovery_pruned',attempt=attempt,removed=len(removed),kept=args.keep_recovery)
    with recorder.phase('load_vqa_model'):
        model = load_model(train=True, adapter=adapter, rank=args.rank,
                           qformer_lora=qformer_lora, qformer_rank=getattr(args,'qformer_rank',8),
                           t5_targets=t5_targets, qformer_text=qformer_text,
                           vit_layers=vit_layers)
    output_translator, output_profile = None, None
    if args.vietnamese_selection:
        from translate import load_translator
        with recorder.phase('load_translator'):
            output_translator = load_translator(args.output_translator, args.output_translator_revision)
        output_profile = output_translator.execution_profile()
        if output_profile['resolved_revision'] != args.output_translator_revision:
            raise ValueError('Loaded translator revision differs from the declared commit.')
        if question_cache is not None:
            from question_cache import assert_profile
            assert_profile(question_cache,output_profile)
    tokenizer_backend=getattr(model.backbone.t5_tokenizer,'backend_tokenizer',None)
    runtime={'environment':environment(),'compute_dtype':str(model.compute_dtype),
             'base_t5_revision':getattr(model.t5.config,'_commit_hash',None),
             'tokenizer_backend_sha256':hashlib.sha256(tokenizer_backend.to_str().encode()).hexdigest()
                if tokenizer_backend is not None else None,
             'weights_manifest':model.backbone.weights_manifest,'output_translator_profile':output_profile,
             'trainable_parameters':[(n,list(v.shape)) for n,v in model.named_parameters() if v.requires_grad]}
    # Chuẩn hóa tuple qua JSON để so đúng với hồ sơ đã đọc lại.
    import json
    recovery_contract=json.loads(json.dumps({'run':contract,'runtime':runtime}))
    if args.resume and previous_run['recovery_contract']!=recovery_contract:
        raise ValueError('Runtime/base/translator differs from the saved run; do not silently resume.')
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.resume:
        shutil.copy2(args.data,args.output/'data_snapshot.json')
        if args.question_cache:
            shutil.copy2(args.question_cache,args.output/'question_cache_snapshot.json')
        if fact_path:
            snapshot = args.output/'visual_facts_snapshot.json'
            shutil.copy2(fact_path, snapshot)
            if sha256(snapshot) != facts_hash:
                raise ValueError('Visual facts changed during snapshot.')
        source_dir=args.output/'source_snapshot';source_dir.mkdir()
        for source in Path(__file__).parent.glob('*.py'):
            shutil.copy2(source,source_dir/source.name)
        shutil.copytree(ROOT/'04_MaNguon_Code/experiment_v4',source_dir/'experiment_v4',
                        ignore=shutil.ignore_patterns('__pycache__'))
        try:
            commit=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
        except (subprocess.CalledProcessError,FileNotFoundError):commit=None
        atomic_json(args.output/'run.json',{'backbone':BACKBONE,'data_sha256':sha256(args.data),
            'audit':audit,'unreviewed_ids':pending,'exploratory':bool(pending or args.max_steps or fact_path or answer_weight != 1),
            'environment':runtime['environment'],'code_commit':commit,'t5_compute_dtype':str(model.compute_dtype),
            'source_hashes':source_hashes,
            'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'base_t5_revision':getattr(model.t5.config,'_commit_hash',None),
            'initial_adapter_sha256':initial_hash,'output_translator_profile':output_profile,
            'selection_input_mode':args.selection_input_mode,
            'question_cache_payload_sha256':val[0].get('_question_cache_sha256') if question_cache is not None else None,
            'protocol_amendment':amendment,
            'selection_metric':('type_aware_accuracy_v4_reviewed_english; token_f1 then loss break ties; protocol amendment '+amendment['date'] if amendment and args.eduvqa_selection=='type_aware'
                else 'strict_em_vi_frozen_auto_questions_v2; smoke only' if args.selection_input_mode=='frozen_auto_vi'
                else 'strict_em_vi_after_output_translation_v1; reviewed English diagnostic; smoke only' if args.vietnamese_selection
                else 'strict_em_v4; loss breaks ties' if any(r.get('scoring_contract')=='eduvqa-v4' for r in rows)
                else 'generated_validation_answer_score; loss breaks ties'),
            'checkpoint_rule':('lowest validation token loss; generation metric reported only' if args.checkpoint_rule=='validation_loss'
                               else 'declared generation metric, then token F1, then loss'),
            'stopping_rule':{'max_epochs':args.epochs,'early_stop_patience':args.early_stop_patience,
                             'monitor':'validation_token_loss' if args.early_stop_patience else None},
            'translation_policy':'named approval required for EduVQA; no exploratory bypass',
            'weights_manifest':model.backbone.weights_manifest,
            'vision_config':{'vit_model':'clip_L','patch_size':14,'num_queries':32},
            'trainable_parameter_count':sum(v.numel() for v in model.parameters() if v.requires_grad),
            'parameter_count':sum(v.numel() for v in model.parameters()),
            'trainable_parameters':[n for n,v in model.named_parameters() if v.requires_grad],
            'recovery_contract':recovery_contract,
            'snapshot_files':{str(f.relative_to(args.output)):sha256(f) for f in args.output.rglob('*')
                if f.is_file() and (f.name in {'data_snapshot.json','question_cache_snapshot.json','visual_facts_snapshot.json'} or 'source_snapshot' in f.relative_to(args.output).parts)}})
    pad=model.backbone.t5_tokenizer.pad_token_id
    from functools import partial
    pack=partial(collate,pad_id=pad)
    train_data=VqaDataset(train,model,args.max_input,args.max_target,symbol_map,answer_weight)
    val_data=VqaDataset(val,model,args.max_input,args.max_target,symbol_map)
    val_loader=DataLoader(val_data,batch_size=1,shuffle=False,num_workers=0,collate_fn=pack,
                          generator=torch.Generator().manual_seed(1000000+args.seed))
    parameters=[v for v in model.parameters() if v.requires_grad]
    if not parameters or any('lora_' not in n for n,v in model.named_parameters() if v.requires_grad):
        raise RuntimeError('Only LoRA parameters may be trainable.')
    optimizer=torch.optim.AdamW(parameters,lr=args.lr)
    scaler=torch.cuda.amp.GradScaler(enabled=model.compute_dtype==torch.float16)
    generation_rows=sorted(val,key=lambda row:row['id'])
    if args.generation_validation_limit:generation_rows=generation_rows[:args.generation_validation_limit]
    atomic_json(args.output/'generation_validation_scope.json',{'ids':[r['id'] for r in generation_rows],
        'n':len(generation_rows),'full_validation_n':len(val),'split':'validation',
        'is_full_validation':len(generation_rows)==len(val)})
    def evaluate_generation():
        """Sinh và chấm dự đoán Validation để so các vòng học, báo lỗi nếu cấu hình bộ dịch thay đổi."""
        if output_translator is not None and output_translator.execution_profile()!=output_profile:
            raise ValueError('Output translator profile changed during checkpoint comparison.')
        with recorder.phase('validation_generation'):
            extra={'selection_metric':args.eduvqa_selection} if args.eduvqa_selection!='strict_em' else {}
            if symbol_map:extra['symbol_map']=symbol_map
            predictions,report=generated_validation(model,generation_rows,args.max_input,
                                                     args.generation_max_new_tokens,output_translator,**extra)
        if output_profile is not None:
            from vietnamese_selection import profile_digest
            report['translator_profile_sha256']=profile_digest(output_profile)
        return predictions,report
    append_event(args.output,'attempt_start',attempt=attempt,resume=args.resume,
                 console_log=log_path.name if log_path else None)
    stop_requested=[False]
    prior_sigterm=signal.signal(signal.SIGTERM,lambda *_:stop_requested.__setitem__(0,True))
    progress=None
    try:
        if recovery:
            progress=restore_training_state(recovery,optimizer,scaler)
            append_event(args.output,'resumed',attempt=attempt,checkpoint=recovery['path'].name,
                         optimizer_steps=progress['optimizer_steps'],rejected=recovery['rejected'])
        else:
            baseline_predictions,baseline=evaluate_generation()
            atomic_json(args.output/'baseline_validation_predictions.json',baseline_predictions)
            atomic_json(args.output/'baseline_validation.json',baseline)
            if baseline.get('runtime_failed_n', baseline['failed_n']):
                raise RuntimeError('Baseline validation has runtime failures; inspect artifacts.')
            progress={'epoch':0,'next_batch':0,'optimizer_steps':0,'epoch_loss_sum':0.,'epoch_loss_n':0,
                      'epoch_token_loss_sum':0.,'epoch_tokens':0,
                      'history':[],'baseline':baseline,'best_score':baseline['score'],'best_loss':None,
                      'selected_epoch':0,'best_checkpoint':None,'training_done':False,'selection_records':[]}
            save_recovery(args.output,recovery_contract,model,optimizer,scaler,progress,best_is_current=True,
                artifacts={'baseline_validation_predictions.json':baseline_predictions,'baseline_validation.json':baseline})
        atomic_json(args.output/'history.json',progress['history'])
        export_best(args.output,recovery_contract,progress)
        torch.cuda.reset_peak_memory_stats()
        while progress['epoch']<args.epochs and not progress['training_done']:
            epoch=progress['epoch'];start=progress['next_batch'];size=len(train_data)
            if not 0<=start<=size or (start<size and start%args.accumulation):
                raise ValueError('Recovery cursor is not a valid accumulation boundary.')
            model.train();optimizer.zero_grad(set_to_none=True)
            order=epoch_order(size,args.seed,epoch)
            loader=DataLoader(train_data,batch_size=1,sampler=order[start:],num_workers=0,collate_fn=pack,
                              generator=torch.Generator().manual_seed(args.seed+epoch))
            with recorder.phase('training_epoch_including_checkpoint_io',epoch=epoch+1,
                                resumed_from_batch=start) as train_measurement:
                for i,batch in enumerate(loader,start=start):
                    batch=move(batch)
                    window_start=(i//args.accumulation)*args.accumulation
                    window_size=min(args.accumulation,size-window_start)
                    with torch.autocast('cuda',dtype=model.compute_dtype):loss=model(**batch)
                    if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss; roll back to committed recovery.')
                    scaler.scale(loss/window_size).backward()
                    progress['epoch_loss_sum']+=loss.item();progress['epoch_loss_n']+=1
                    token_n=batch['labels'].ne(-100).sum().item()
                    progress['epoch_token_loss_sum']+=loss.item()*token_n
                    progress['epoch_tokens']+=token_n
                    if (i+1)%args.accumulation==0 or i+1==size:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
                        scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                        progress['optimizer_steps']+=1;progress['next_batch']=i+1
                        append_event(args.output,'optimizer_step',attempt=attempt,epoch=epoch+1,
                            optimizer_steps=progress['optimizer_steps'],next_batch=i+1,loss=loss.item(),
                            loss_scope='last_microbatch_in_accumulation_window; not update_mean')
                        reached_limit=bool(args.max_steps and progress['optimizer_steps']>=args.max_steps)
                        if progress['optimizer_steps']%args.save_every_steps==0 or i+1==size or reached_limit or stop_requested[0]:
                            saved=save_recovery(args.output,recovery_contract,model,optimizer,scaler,progress)
                            append_event(args.output,'recovery_saved',attempt=attempt,checkpoint=saved.name,
                                         optimizer_steps=progress['optimizer_steps'])
                            prune(progress)
                        if stop_requested[0]:
                            atomic_json(args.output/'run_status.json',{'status':'paused_at_optimizer_boundary',
                                'optimizer_steps':progress['optimizer_steps'],'attempt':attempt})
                            return
                        if reached_limit:break
            model.eval();val_sum,val_tokens=0.,0
            with recorder.phase('validation_loss',epoch=epoch+1) as validation_measurement:
                with torch.no_grad():
                    for batch in val_loader:
                        batch=move(batch)
                        with torch.autocast('cuda',dtype=model.compute_dtype):loss=model(**batch)
                        tokens=batch['labels'].ne(-100).sum().item();val_sum+=loss.item()*tokens;val_tokens+=tokens
            if not val_tokens or not math.isfinite(val_sum/val_tokens):raise RuntimeError('Invalid validation token loss.')
            val_loss=val_sum/val_tokens
            predictions,generation=evaluate_generation()
            record={'epoch':epoch+1,'epoch_completed':progress['next_batch']==size,
                'optimizer_steps':progress['optimizer_steps'],
                'train_loss_mean':progress['epoch_loss_sum']/progress['epoch_loss_n'],
                'train_token_loss':progress['epoch_token_loss_sum']/progress['epoch_tokens'],
                'train_tokens':progress['epoch_tokens'],'validation_tokens':val_tokens,
                'loss_aggregation':('train losses include Answer weighting; validation loss is unweighted by field'
                                    if answer_weight != 1 else
                                    'train_token_loss and validation_token_loss are token weighted; train_loss_mean is sample weighted'),
                'validation_token_loss':val_loss,'generation':generation,
                'peak_vram_mb':max(train_measurement['peak_allocated_mb'],validation_measurement['peak_allocated_mb'],
                    torch.cuda.max_memory_allocated()/2**20) if torch.cuda.is_available() else None,
                'peak_vram_scope':'max of current attempt epoch training/validation phases; see phases.jsonl for resume segments'}
            best_loss=math.inf if progress['best_loss'] is None else progress['best_loss']
            if args.checkpoint_rule=='validation_loss':
                improved=(not generation.get('runtime_failed_n',generation['failed_n'])) and val_loss<best_loss
            else:
                improved=checkpoint_improves(generation,progress['best_score'],val_loss,best_loss,
                    progress['selected_epoch'],progress.get('best_f1',progress['baseline'].get('token_f1')))
            if improved:
                progress.update(best_score=generation['score'],best_loss=val_loss,selected_epoch=epoch+1,
                                best_f1=generation.get('token_f1'))
            # Theo dõi loss Validation để dừng sớm độc lập với điểm chọn checkpoint.
            lowest=progress.get('lowest_val_loss')
            if lowest is None or val_loss<lowest:
                progress.update(lowest_val_loss=val_loss,epochs_since_loss_improved=0)
            else:
                progress['epochs_since_loss_improved']=progress.get('epochs_since_loss_improved',0)+1
            record['epochs_since_validation_loss_improved']=progress['epochs_since_loss_improved']
            stopped_early=bool(args.early_stop_patience
                               and progress['epochs_since_loss_improved']>=args.early_stop_patience)
            progress['history'].append(record)
            progress.update(epoch=epoch+1,next_batch=0,epoch_loss_sum=0.,epoch_loss_n=0,
                            epoch_token_loss_sum=0.,epoch_tokens=0,stopped_early=stopped_early)
            progress['training_done']=(progress['epoch']>=args.epochs or stopped_early or
                bool(args.max_steps and progress['optimizer_steps']>=args.max_steps))
            saved=save_recovery(args.output,recovery_contract,model,optimizer,scaler,progress,
                best_is_current=improved,artifacts={'validation_predictions.json':predictions,'epoch_record.json':record})
            atomic_json(args.output/'epochs'/f'epoch-{epoch+1:03d}.validation_predictions.json',predictions)
            atomic_json(args.output/'epochs'/f'epoch-{epoch+1:03d}.json',{'checkpoint':saved.name,'record':record})
            atomic_json(args.output/'history.json',progress['history'])
            prune(progress)
            export_best(args.output,recovery_contract,progress)
            print(record,flush=True)
        selection_complete=not any(r['generation'].get('runtime_failed_n',r['generation']['failed_n'])
                                   for r in progress['history'])
        atomic_json(args.output/'complete.json',{'selected_epoch':progress['selected_epoch'],
            'baseline_generation_score':progress['baseline']['score'],'best_generation_score':progress['best_score'],
            'improved_over_initial':progress['best_score']>progress['baseline']['score'],
            'selection_complete':selection_complete,
            'status':('selection_incomplete_runtime_failures' if not selection_complete else
                      'improved_on_declared_validation_metric' if progress['selected_epoch'] else 'no_improvement_over_initial'),
            'optimizer_steps':progress['optimizer_steps'],'checkpoint_rule':args.checkpoint_rule,
            'epochs_run':progress['epoch'],'max_epochs':args.epochs,'early_stop_patience':args.early_stop_patience,
            'stopped_early':progress.get('stopped_early',False),'seed':args.seed,
            'test_used_for_training_or_selection':False})
        atomic_json(args.output/'run_status.json',{'status':'complete','attempt':attempt,
                                                  'optimizer_steps':progress['optimizer_steps']})
        append_event(args.output,'attempt_complete',attempt=attempt,optimizer_steps=progress['optimizer_steps'])
    except BaseException as error:
        # Chỉ lưu sau khi cập nhật xong để tránh phục hồi tham số hoặc gradient đang ghi dở.
        append_event(args.output,'attempt_interrupted',attempt=attempt,error_type=type(error).__name__,
                     recovery_policy='resume latest committed optimizer-boundary checkpoint')
        atomic_json(args.output/'run_status.json',{'status':'interrupted','attempt':attempt,
                                                  'error_type':type(error).__name__})
        raise
    finally:signal.signal(signal.SIGTERM,prior_sigterm)


if __name__ == '__main__':
    main()
