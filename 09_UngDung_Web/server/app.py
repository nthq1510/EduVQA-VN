"""Nhận ảnh và câu hỏi tiếng Việt qua web. Chế độ mock trả thông báo thử giao diện. Chế độ real dùng CUDA, VinAI và adapter S3 để trả đáp án và lời giải."""
from __future__ import annotations
import io
import os
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
WEB = HERE.parent / 'web'
MAX_BYTES = 8 * 1024 * 1024
MAX_SIDE = 6000
QUESTION_MIN, QUESTION_MAX = 3, 400
FORMATS = {'PNG', 'JPEG', 'WEBP'}
CONFIDENCE_NOTE = ('Độ chắc chắn trung bình của mô hình khi viết câu trả lời. Chưa được hiệu chỉnh, '
                   'không phải xác suất câu trả lời đúng.')


def read_image(data: bytes) -> Image.Image:
    """Kiểm dung lượng, định dạng và kích thước trước khi giải mã toàn bộ ảnh."""
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Ảnh phải nhỏ hơn 8 MB.')
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in FORMATS:
            raise ValueError('Chỉ nhận ảnh PNG, JPEG hoặc WebP.')
        if max(image.size) > MAX_SIDE or min(image.size) < 32:
            raise ValueError('Kích thước ảnh nằm ngoài khoảng cho phép (32 đến 6000 điểm ảnh mỗi cạnh).')
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError('Không đọc được ảnh này.') from error
    return image.convert('RGB')


def clean_question(text: str) -> str:
    """Gộp khoảng trắng và báo lỗi nếu độ dài câu hỏi nằm ngoài giới hạn."""
    text = ' '.join((text or '').split())
    if not QUESTION_MIN <= len(text) <= QUESTION_MAX:
        raise ValueError(f'Câu hỏi cần từ {QUESTION_MIN} đến {QUESTION_MAX} ký tự.')
    return text


class MockEngine:
    """Cung cấp câu trả lời mẫu để chạy thử giao diện khi chưa nạp mô hình."""
    demo = True
    info = {'name': 'Chế độ thử giao diện', 'adapter': None, 'translator': None}

    def ask(self, image: Image.Image, question_vi: str) -> dict:
        """Trả về nội dung mẫu bằng tiếng Việt để giao diện hiển thị chế độ thử."""
        return {'question_en': None, 'answer_en': None, 'explanation_en': None,
                'answer_vi': 'Chưa có câu trả lời thật.',
                'explanation_vi': 'Máy chủ đang chạy ở chế độ thử giao diện nên chưa gọi mô hình. '
                                  'Khi kết nối GPU và chọn chế độ thật, lời giải sẽ xuất hiện ở đây.',
                'confidence': None, 'timings_ms': {}}


class RealEngine:
    """Quản lí mô hình VQA và bộ dịch để trả lời câu hỏi tiếng Việt theo ảnh."""
    demo = False

    def __init__(self):
        """Nạp mô hình thị giác, bộ trọng số tinh chỉnh và bộ dịch VinAI cho chế độ thật."""
        sys.path.insert(0, str(HERE.parents[1] / '04_MaNguon_Code' / 'teacher_aligned'))
        sys.path.insert(0, str(HERE.parents[1] / '04_MaNguon_Code'))
        import torch
        from model import load_model
        from translate import load_translator
        self.torch = torch
        adapter = os.environ.get('EDUVQA_ADAPTER')
        if not adapter or not Path(adapter).is_dir():
            raise RuntimeError('Set EDUVQA_ADAPTER to the folder of the chosen checkpoint (the "best" folder).')
        revision = os.environ.get('EDUVQA_TRANSLATOR_REVISION', 'ae7baa85da07dbe8e23ac26a9f5ef560c17e2138')
        # Dùng cùng thẻ kí hiệu T5 như khi huấn luyện để mô hình đọc đúng câu hỏi và khôi phục đúng đầu ra.
        symbol_map = os.environ.get('EDUVQA_SYMBOL_MAP', 't5-tags-v1')
        self.symbol_map = None if symbol_map == 'none' else symbol_map
        self.model = load_model(qlora=True, train=False, adapter=adapter)
        self.translator = load_translator('vinai', revision)
        self.info = {'name': 'BLIP-2 ViT-L/14 + Flan-T5-XL (QLoRA)', 'adapter': Path(adapter).parent.name,
                     'translator': 'VinAI Translate v2', 'symbol_map': self.symbol_map}

    def _sync(self):
        """Chờ GPU hoàn tất công việc để đo đúng thời gian xử lí."""
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def ask(self, image: Image.Image, question_vi: str) -> dict:
        """Dịch câu hỏi, sinh đáp án từ ảnh rồi dịch kết quả về tiếng Việt và ghi thời gian từng bước."""
        from core import build_prompt, parse_output_fields
        torch = self.torch
        from symbol_map import restore
        timings = {}
        self._sync()
        tick = time.perf_counter()
        question_en = self.translator.translate(question_vi, 'English', kind='question')
        self._sync()
        timings['translate_question'] = (time.perf_counter() - tick) * 1000
        tick = time.perf_counter()
        tokenizer = self.model.backbone.t5_tokenizer
        pixels = self.model.processor(image.convert('RGB')).unsqueeze(0).to('cuda', dtype=torch.float16)
        inputs = tokenizer(build_prompt({'question': question_en}, symbol_map=self.symbol_map), return_tensors='pt',
                           truncation=False).to('cuda')
        if inputs.input_ids.shape[1] > 768:
            raise ValueError('Câu hỏi quá dài sau khi dịch.')
        self._sync()
        timings['preprocess'] = (time.perf_counter() - tick) * 1000
        tick = time.perf_counter()
        with torch.inference_mode(), torch.autocast('cuda', dtype=self.model.compute_dtype):
            t5 = self.model.t5
            embeds = t5.get_input_embeddings()(inputs.input_ids)
            prefix = self.model.prefix(pixels).to(embeds.dtype)
            mask = torch.cat([torch.ones(prefix.shape[:2], device='cuda', dtype=inputs.attention_mask.dtype),
                              inputs.attention_mask], dim=1)
            out = t5.generate(inputs_embeds=torch.cat([prefix, embeds], dim=1), attention_mask=mask,
                              do_sample=False, num_beams=1, max_new_tokens=192,
                              output_scores=True, return_dict_in_generate=True)
        sequence = out.sequences[0]
        self._sync()
        timings['generate'] = (time.perf_counter() - tick) * 1000
        if int(sequence[-1]) != tokenizer.eos_token_id:
            raise ValueError('Câu trả lời bị cắt do quá dài; hãy hỏi ngắn gọn hơn.')
        scores = t5.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
        confidence = float(torch.exp(scores.float()).mean())
        raw = restore(tokenizer.decode(sequence, skip_special_tokens=True), self.symbol_map)
        fields = parse_output_fields(raw, 'answer_explanation')
        self._sync()
        tick = time.perf_counter()
        answer_vi = self.translator.translate(fields['answer'], 'Vietnamese', kind='answer') if fields['answer'] else ''
        explanation_vi = (self.translator.translate(fields['explanation'], 'Vietnamese', kind='explanation')
                          if fields['explanation'] else '')
        self._sync()
        timings['translate_answer'] = (time.perf_counter() - tick) * 1000
        return {'question_en': question_en, 'answer_en': fields['answer'], 'explanation_en': fields['explanation'],
                'answer_vi': answer_vi, 'explanation_vi': explanation_vi, 'confidence': confidence,
                'timings_ms': timings, 'parse_status': fields['parse_status']}


def make_app(engine=None) -> FastAPI:
    """Tạo ứng dụng FastAPI với các đường dẫn hỏi đáp, xem trạng thái và mở giao diện web."""
    app = FastAPI(title='EduVQA-VN', docs_url=None, redoc_url=None)
    state = {'engine': engine}
    gpu_lock = threading.Lock()   # Xử lí từng câu vì các yêu cầu dùng chung một mô hình trên GPU.

    def current():
        """Nạp bộ máy trả lời theo chế độ ở lần gọi đầu rồi dùng lại cho các yêu cầu tiếp theo."""
        if state['engine'] is None:
            state['engine'] = RealEngine() if os.environ.get('EDUVQA_MODE', 'mock') == 'real' else MockEngine()
        return state['engine']

    @app.get('/api/status')
    def status():
        """Trả về chế độ máy chủ, thông tin mô hình và giới hạn ảnh cùng độ dài câu hỏi."""
        e = current()
        return {'demo': e.demo, 'model': e.info, 'limits': {'max_image_mb': MAX_BYTES // 1048576,
                'question_chars': [QUESTION_MIN, QUESTION_MAX]}}

    @app.post('/api/ask')
    async def ask(image: UploadFile = File(...), question: str = Form(...)):
        """Kiểm tra ảnh và câu hỏi gửi lên rồi trả về kết quả, độ tin cậy và thời gian xử lí."""
        try:
            pic = read_image(await image.read(MAX_BYTES + 1))
            text = clean_question(question)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error))
        e = current()
        start = time.perf_counter()
        def run():
            """Giữ khóa trong khi trả lời để các yêu cầu đồng thời dùng GPU lần lượt."""
            with gpu_lock:
                return e.ask(pic, text)
        try:
            result = await run_in_threadpool(run)
        except (ValueError, RuntimeError) as error:
            return JSONResponse(status_code=502, content={'detail': f'Mô hình chưa trả lời được: {error}'})
        confidence = result.pop('confidence')
        return {'demo': e.demo, 'question_vi': text, 'steps': result,
                'confidence': None if confidence is None else {'value': round(confidence, 4), 'note': CONFIDENCE_NOTE},
                'total_ms': round((time.perf_counter() - start) * 1000, 1), 'model': e.info}

    if WEB.is_dir():
        app.mount('/vendor', StaticFiles(directory=WEB / 'vendor'), name='vendor') if (WEB / 'vendor').is_dir() else None
        app.mount('/assets', StaticFiles(directory=WEB / 'assets'), name='assets') if (WEB / 'assets').is_dir() else None

        @app.get('/')
        def index():
            """Gửi trang HTML chính của ứng dụng về trình duyệt."""
            return FileResponse(WEB / 'index.html')
    return app


app = make_app()

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host=os.environ.get('EDUVQA_HOST', '127.0.0.1'), port=int(os.environ.get('EDUVQA_PORT', '8000')))
