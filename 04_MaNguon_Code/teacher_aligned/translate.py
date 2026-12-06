"""Dịch câu hỏi và từng trường đầu ra giữa tiếng Việt và tiếng Anh. Mỗi lần dịch đều kiểm và phục hồi các kí hiệu đã che."""
from __future__ import annotations
import argparse
import re
import time
from pathlib import Path
import torch
from core import read_json, write_json, sha256
from recovery import check_translation
from shielding import shield, restore, VERSION as SHIELD_VERSION


SOURCE_NORMALIZATION = 'vi-letter-digit-spacing-v1'
# Chỉ tách số dính vào từ tiếng Việt có dấu
# để giữ nguyên cách viết đơn vị như cm3 hoặc m2.
_GLUED = re.compile(r'(?<![A-Za-z0-9_])([A-Za-zà-ỹÀ-Ỹ]*[à-ỹÀ-Ỹ][A-Za-zà-ỹÀ-Ỹ]*)(?=\d)')


def normalize_vietnamese_spacing(text: str) -> str:
    """Thêm khoảng trắng giữa từ tiếng Việt và chữ số dính liền."""
    return _GLUED.sub(lambda m: m.group(1) + ' ', text)


class Translator:
    """Dịch văn bản Anh và Việt bằng mô hình sinh và kiểm tra kết quả trước khi trả về."""
    QUANTIZATION = 'bnb-4bit'

    def __init__(self, model_id: str = 'Qwen/Qwen2.5-3B-Instruct', revision: str | None = None):
        """Nạp bộ tách token và mô hình dịch Qwen trên CUDA theo phiên bản đã chọn."""
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for the translation execution profile.')
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if self.QUANTIZATION == 'bnb-4bit':
            self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map={'': 0},
                revision=revision,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True), torch_dtype=torch.float16)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map={'': 0},
                revision=revision, torch_dtype=torch.bfloat16)
        self.model.eval()
        self.model_id = model_id
        self.requested_revision = revision

    def execution_profile(self):
        """Ghi cấu hình đã dùng để truy nguyên bản dịch."""
        return {'model_id': self.model_id,
                'requested_revision': self.requested_revision,
                'resolved_revision': getattr(self.model.config, '_commit_hash', None),
                'shielding_version': SHIELD_VERSION,
                'shielding_source_sha256': sha256(Path(__file__).with_name('shielding.py')),
                'translator_source_sha256': sha256(Path(__file__)),
                'do_sample': False, 'max_new_tokens': 768, 'max_input_tokens': 2048,
                'quantization': self.QUANTIZATION,
                'source_normalization': SOURCE_NORMALIZATION,
                'status': 'candidate_requires_runtime_and_semantic_validation'}

    def translate(self, text: str, target: str, kind: str = 'text') -> str:
        """Dịch trường văn bản sang tiếng Anh hoặc tiếng Việt và kiểm tra bản dịch trước khi trả về."""
        if target not in {'English', 'Vietnamese'}:
            raise ValueError('Only English/Vietnamese translation is declared.')
        if not text.strip():
            return ''
        if kind == 'answer' and re.fullmatch(r'[A-E]|[QBEFINSTVptαβγλθ]|[+-]?\d+(?:[.,]\d+)?\s*%?', text.strip()):
            return text.strip()
        if target == 'English':
            text = normalize_vietnamese_spacing(text)
        masked, spans = shield(text)
        translated = restore(self._generate_translation(masked, target, kind), spans)
        check_translation(text, translated, target, kind)
        return translated

    @staticmethod
    def _translation_messages(text: str, target: str, kind: str) -> list[dict]:
        """Tạo chỉ dẫn và tin nhắn chứa văn bản cần dịch, yêu cầu giữ nguyên số, biến và đơn vị."""
        system = (f'Translate the supplied {kind} into {target}. '
            'Return only its translation. Preserve every number, sign, variable and unit. '
            'A question must remain a question: never answer it or supply missing information. '
            'Do not solve, correct, add commentary, change left/right, reverse comparisons, or invent context. '
            'Use only the requested language; keep physics symbols unchanged.')
        if 'ZXQPHYS' in text:
            # Chỉ nhắc thẻ giữ chỗ khi văn bản thực sự có thẻ để tránh mô hình tự sinh thêm.
            system += ' Copy every ZXQPHYS placeholder exactly once, unchanged and in its original order.'
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': text}]

    def _generate_translation(self, text: str, target: str, kind: str) -> str:
        """Sinh bản dịch từ mẫu hội thoại và chỉ giải mã các token mới."""
        messages = self._translation_messages(text, target, kind)
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors='pt', truncation=False).to('cuda')
        if inputs.input_ids.shape[1] > 2048:
            raise ValueError('Translation input exceeds the declared 2048-token budget.')
        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=768, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        new = ids[0, inputs.input_ids.shape[1]:]
        eos = self.tokenizer.eos_token_id
        if len(new) >= 768 and int(new[-1]) != eos:
            raise ValueError('Truncated translation; review the field instead of accepting partial text.')
        translated = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        return translated


NLLB_MODEL_ID = 'facebook/nllb-200-distilled-600M'
NLLB_LANGUAGE = {'English': 'eng_Latn', 'Vietnamese': 'vie_Latn'}
SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+(?=[A-ZÀ-Ỹ])')


def split_sentences(text: str) -> list[str]:
    """Tách văn bản theo ranh giới câu và bỏ những đoạn trống."""
    return [s for s in SENTENCE_BREAK.split(text) if s.strip()]


class NLLBTranslator(Translator):
    """Dịch bằng NLLB trên cùng bộ thử cố định. Dùng chung quy tắc che, khôi phục và kiểm bản dịch."""
    NUM_BEAMS = 2
    MAX_NEW_TOKENS = 256
    MAX_INPUT_TOKENS = 512

    def __init__(self, model_id: str = NLLB_MODEL_ID, revision: str | None = None):
        """Nạp NLLB và bộ tách token trên GPU cho phiên bản mô hình đã chọn."""
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for the translation execution profile.')
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id, revision=revision,
            torch_dtype=torch.float16).to('cuda').eval()
        self.model_id = model_id
        self.requested_revision = revision

    def execution_profile(self):
        """Ghi cấu hình đã dùng để truy nguyên bản dịch."""
        return {'model_id': self.model_id,
                'requested_revision': self.requested_revision,
                'resolved_revision': getattr(self.model.config, '_commit_hash', None),
                'shielding_version': SHIELD_VERSION,
                'shielding_source_sha256': sha256(Path(__file__).with_name('shielding.py')),
                'translator_source_sha256': sha256(Path(__file__)),
                'do_sample': False, 'num_beams': self.NUM_BEAMS,
                'max_new_tokens': self.MAX_NEW_TOKENS, 'max_input_tokens': self.MAX_INPUT_TOKENS,
                'sentence_segmentation': True, 'glossary_patches': False,
                'source_normalization': SOURCE_NORMALIZATION,
                'status': 'candidate_requires_runtime_and_semantic_validation'}

    def _generate_translation(self, text: str, target: str, kind: str) -> str:
        """Dịch từng câu với NLLB rồi ghép lại, báo lỗi nếu chuỗi đầu ra bị cắt."""
        sentences = split_sentences(text)
        if not sentences:
            return ''
        self.tokenizer.src_lang = NLLB_LANGUAGE['Vietnamese' if target == 'English' else 'English']
        inputs = self.tokenizer(sentences, padding=True, truncation=False, return_tensors='pt')
        if inputs.input_ids.shape[1] > self.MAX_INPUT_TOKENS:
            raise ValueError('Translation input exceeds the declared 512-token budget.')
        inputs = inputs.to('cuda')
        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=self.MAX_NEW_TOKENS,
                num_beams=self.NUM_BEAMS, do_sample=False,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(NLLB_LANGUAGE[target]))
        end = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}
        if any(int(row[-1]) not in end for row in ids):
            raise ValueError('Truncated translation; review the field instead of accepting partial text.')
        return ' '.join(t.strip() for t in self.tokenizer.batch_decode(ids, skip_special_tokens=True)).strip()


class Qwen7BTranslator(Translator):
    """Dùng Qwen 7B với cùng mẫu nhắc, cơ chế che và cách nạp 4 bit như bản 3B."""
    def __init__(self, model_id: str = 'Qwen/Qwen2.5-7B-Instruct', revision: str | None = None):
        """Khởi tạo bộ dịch Qwen với mô hình 7 tỉ tham số mặc định."""
        super().__init__(model_id=model_id, revision=revision)


class Qwen7BBf16Translator(Qwen7BTranslator):
    """Nạp bản Qwen 7B ở BF16 để khảo sát ảnh hưởng của lượng tử hóa."""
    QUANTIZATION = 'bf16'


class VinAITranslator(Translator):
    """Dịch câu hỏi bằng VinAI vi2en và dịch hai trường đầu ra bằng en2vi. Ghi rõ phiên bản mô hình cho mỗi chiều dịch."""
    VI2EN_ID = 'vinai/vinai-translate-vi2en-v2'
    EN2VI_ID = 'vinai/vinai-translate-en2vi-v2'
    EN2VI_REVISION = '82f8c91bd22e82085186b45a8a76373f5a79f667'
    NUM_BEAMS = 5
    MAX_NEW_TOKENS = 256
    MAX_INPUT_TOKENS = 512
    QUANTIZATION = 'fp16'

    def __init__(self, model_id: str | None = None, revision: str | None = None):
        """Nạp hai mô hình VinAI riêng cho chiều Việt sang Anh và Anh sang Việt."""
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for the translation execution profile.')
        self.tokenizer_vi = AutoTokenizer.from_pretrained(self.VI2EN_ID, revision=revision, src_lang='vi_VN')
        self.tokenizer_en = AutoTokenizer.from_pretrained(self.EN2VI_ID, revision=self.EN2VI_REVISION, src_lang='en_XX')
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.VI2EN_ID, revision=revision,
            torch_dtype=torch.float16).to('cuda').eval()
        self.model_en2vi = AutoModelForSeq2SeqLM.from_pretrained(self.EN2VI_ID, revision=self.EN2VI_REVISION,
            torch_dtype=torch.float16).to('cuda').eval()
        self.model_id = self.VI2EN_ID + '+' + self.EN2VI_ID
        self.requested_revision = revision

    def execution_profile(self):
        """Ghi cấu hình đã dùng để truy nguyên bản dịch."""
        return {'model_id': self.model_id,
                'requested_revision': self.requested_revision,
                'resolved_revision': getattr(self.model.config, '_commit_hash', None),
                'en2vi_revision': self.EN2VI_REVISION,
                'en2vi_resolved_revision': getattr(self.model_en2vi.config, '_commit_hash', None),
                'shielding_version': SHIELD_VERSION,
                'shielding_source_sha256': sha256(Path(__file__).with_name('shielding.py')),
                'translator_source_sha256': sha256(Path(__file__)),
                'do_sample': False, 'num_beams': self.NUM_BEAMS,
                'max_new_tokens': self.MAX_NEW_TOKENS, 'max_input_tokens': self.MAX_INPUT_TOKENS,
                'sentence_segmentation': True, 'glossary_patches': False, 'quantization': self.QUANTIZATION,
                'source_normalization': SOURCE_NORMALIZATION,
                'status': 'candidate_requires_runtime_and_semantic_validation'}

    def _generate_translation(self, text: str, target: str, kind: str) -> str:
        """Chọn bộ dịch VinAI đúng chiều rồi dịch từng câu, báo lỗi nếu đầu ra bị cắt."""
        sentences = split_sentences(text)
        if not sentences:
            return ''
        to_en = target == 'English'
        tokenizer, model = (self.tokenizer_vi, self.model) if to_en else (self.tokenizer_en, self.model_en2vi)
        inputs = tokenizer(sentences, padding=True, truncation=False, return_tensors='pt')
        if inputs.input_ids.shape[1] > self.MAX_INPUT_TOKENS:
            raise ValueError('Translation input exceeds the declared 512-token budget.')
        inputs = inputs.to('cuda')
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=self.MAX_NEW_TOKENS, num_beams=self.NUM_BEAMS,
                do_sample=False, early_stopping=True,
                decoder_start_token_id=tokenizer.convert_tokens_to_ids('en_XX' if to_en else 'vi_VN'))
        end = {tokenizer.eos_token_id, tokenizer.pad_token_id}
        if any(int(row[-1]) not in end for row in ids):
            raise ValueError('Truncated translation; review the field instead of accepting partial text.')
        return ' '.join(t.strip() for t in tokenizer.batch_decode(ids, skip_special_tokens=True)).strip()


class VinAITunedTranslator(VinAITranslator):
    """Nạp thêm adapter LoRA đã học từ Train cho từng chiều dịch. Ghi mã băm adapter để phân biệt các bản dịch lưu sẵn."""
    def __init__(self, model_id: str | None = None, revision: str | None = None):
        """Nạp và hợp nhất trọng số LoRA đã tinh chỉnh vào mô hình VinAI của mỗi chiều."""
        import os
        from peft import PeftModel
        super().__init__(model_id=model_id, revision=revision)
        self.adapter_vi2en = Path(os.environ['VINAI_ADAPTER_VI2EN'])
        self.adapter_en2vi = Path(os.environ['VINAI_ADAPTER_EN2VI'])
        self.model = PeftModel.from_pretrained(self.model, str(self.adapter_vi2en)).merge_and_unload().eval()
        self.model_en2vi = PeftModel.from_pretrained(self.model_en2vi, str(self.adapter_en2vi)).merge_and_unload().eval()
        self.model_id += '+lora-train-only'

    def execution_profile(self):
        """Bổ sung mã băm của hai bộ trọng số tinh chỉnh vào cấu hình dùng để đối chiếu."""
        profile = super().execution_profile()
        profile.update(adapter_vi2en_sha256=sha256(self.adapter_vi2en / 'adapter_model.safetensors'),
                       adapter_en2vi_sha256=sha256(self.adapter_en2vi / 'adapter_model.safetensors'))
        return profile


# Tra lớp bộ dịch tại thời điểm gọi để bộ kiểm thử có thể thay bằng bộ dịch giả.
TRANSLATORS = {'qwen': 'Translator', 'qwen7b': 'Qwen7BTranslator', 'qwen7b-bf16': 'Qwen7BBf16Translator', 'vinai': 'VinAITranslator', 'vinai-tuned': 'VinAITunedTranslator', 'nllb': 'NLLBTranslator'}


def load_translator(name: str, revision: str | None):
    """Khởi tạo bộ dịch theo tên và phiên bản, báo lỗi nếu tên chưa được khai báo."""
    if name not in TRANSLATORS:
        raise ValueError(f'Unknown translator {name!r}; choose from {sorted(TRANSLATORS)}.')
    return globals()[TRANSLATORS[name]](revision=revision)


def translate_record(row, translator):
    """Dịch riêng câu hỏi khi bản ghi suy luận không chứa nhãn."""
    r = dict(row)
    if r.get('language') != 'vi': return r
    if r['split'] == 'test' and any(k in r for k in ('answer','explanation','knowledge_facts','visual_facts')):
        raise ValueError('Use the target-free Test input file for question translation.')
    fields = ['question'] if r['split'] == 'test' else ['question','answer','explanation']
    errors = []
    for field in fields:
        r[field+'_vi'] = r.get(field,'')
        start = time.perf_counter()
        try:
            r[field] = translator.translate(r.get(field,''), 'English', kind=field)
        except (RuntimeError, ValueError, OSError) as error:
            r[field] = ''; errors.append({'field':field,'error':str(error)})
        if field == 'question':
            if torch.cuda.is_available():torch.cuda.synchronize()
            r['translation_question_ms'] = (time.perf_counter()-start)*1000
    r.update(language='en',translation_reviewed=False,
             translation_status='failed_checks' if errors else 'machine_draft_requires_human_review',
             translation_errors=errors)
    r.pop('translation_review',None)
    return r


def main() -> None:
    """Dịch các trường trong tập dữ liệu rồi ghi bản dịch cùng thông tin nguồn và phiên bản bộ dịch."""
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--include-test-questions', action='store_true',
                   help='Explicit post-freeze use only; Test targets are never translated.')
    p.add_argument('--translator', choices=sorted(TRANSLATORS), default='qwen')
    p.add_argument('--revision', required=True, help='Exact 40-character model commit.')
    a = p.parse_args()
    if a.output.exists():
        p.error('Use a new versioned translation output.')
    if not re.fullmatch('[0-9a-f]{40}', a.revision):
        p.error('A fixed 40-character translator commit is required.')
    rows = read_json(a.data)
    translator = load_translator(a.translator, a.revision)
    output = []
    for row in rows:
        if row['split'] == 'test' and not a.include_test_questions:
            continue
        output.append(translate_record(row, translator))
    write_json(a.output, output)
    write_json(a.output.with_suffix('.translation.json'), {'source_sha256': sha256(a.data),
        'translator': translator.model_id, 'revision': getattr(translator.model.config, '_commit_hash', None),
        'shielding_version': SHIELD_VERSION,
        'execution_profile': translator.execution_profile(),
        'status': 'machine_translation_requires_review', 'test_targets_translated': False,
        'test_questions_included': a.include_test_questions})


if __name__ == '__main__':
    main()
