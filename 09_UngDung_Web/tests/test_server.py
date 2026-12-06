"""Gửi ảnh và câu hỏi qua API thử nghiệm rồi đối chiếu phản hồi, giới hạn đầu vào và cách xử lí yêu cầu đồng thời."""
import io, sys, unittest
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
import app as server


def png(size=(64, 48), fmt='PNG'):
    """Tạo ảnh màu trong bộ nhớ và trả về các byte theo kích thước, định dạng yêu cầu."""
    buffer = io.BytesIO(); Image.new('RGB', size, (200, 210, 190)).save(buffer, fmt); return buffer.getvalue()


class FakeEngine:
    """Bộ suy luận giả trả các bước trả lời cố định để kiểm tra giao diện máy chủ."""
    demo = False
    info = {'name': 'fake', 'adapter': 's2', 'translator': 'fake'}
    def __init__(self, error=None):
        """Lưu ngoại lệ tùy chọn để mô phỏng lỗi mô hình."""
        self.error = error
    def ask(self, image, question_vi):
        """Kiểm tra đầu vào rồi trả câu trả lời song ngữ cùng thời gian và độ tin cậy, hoặc gây lỗi đã định."""
        if self.error: raise self.error
        assert image.mode == 'RGB'
        return {'question_en': 'q', 'answer_en': 'a', 'explanation_en': 'e', 'answer_vi': 'đ', 'explanation_vi': 'g',
                'confidence': 0.4321, 'timings_ms': {'generate': 1.0}}


def post(client, data, question='Dòng điện chạy theo chiều nào?', name='x.png', kind='image/png'):
    """Gửi ảnh và câu hỏi tới điểm cuối hỏi đáp bằng máy khách kiểm thử."""
    return client.post('/api/ask', files={'image': (name, data, kind)}, data={'question': question})


class ServerTests(unittest.TestCase):
    """Kiểm tra phản hồi HTTP cho chế độ minh họa, suy luận và dữ liệu sai."""
    def test_mock_is_always_marked_as_demo(self):
        """Phản hồi minh họa phải mang cờ demo, để trống độ tin cậy và đáp án tiếng Anh."""
        client = TestClient(server.make_app())
        self.assertTrue(client.get('/api/status').json()['demo'])
        body = post(client, png()).json()
        self.assertTrue(body['demo'])
        self.assertIsNone(body['confidence'])
        self.assertIsNone(body['steps']['answer_en'])          # Chế độ thử giao diện chỉ trả thông báo mẫu.

    def test_real_engine_answer_carries_confidence_with_its_caveat(self):
        """Phản hồi suy luận phải kèm giá trị tin cậy, chú thích ý nghĩa và đáp án tiếng Việt."""
        body = post(TestClient(server.make_app(FakeEngine())), png()).json()
        self.assertFalse(body['demo'])
        self.assertEqual(body['confidence']['value'], 0.4321)
        self.assertIn('không phải xác suất', body['confidence']['note'])
        self.assertEqual(body['steps']['answer_vi'], 'đ')

    def test_bad_inputs_are_rejected_before_the_model(self):
        """Dữ liệu ảnh hoặc câu hỏi không hợp lệ phải bị từ chối trước khi gọi mô hình."""
        client = TestClient(server.make_app(FakeEngine(error=AssertionError('model must not run'))))
        self.assertEqual(post(client, b'not an image').status_code, 422)
        self.assertEqual(post(client, png(), question='  ').status_code, 422)
        self.assertEqual(post(client, png(), question='x' * 401).status_code, 422)
        self.assertEqual(post(client, png(size=(10, 10))).status_code, 422)          # Ảnh có cạnh ngắn hơn giới hạn cho phép.
        self.assertEqual(post(client, b'GIF89a' + b'0' * 50).status_code, 422)
        self.assertEqual(post(client, b'0' * (server.MAX_BYTES + 10)).status_code, 422)

    def test_gif_is_refused_even_if_valid(self):
        """Ảnh GIF hợp lệ vẫn phải nhận mã HTTP 422 vì định dạng này không được hỗ trợ."""
        buffer = io.BytesIO(); Image.new('P', (64, 64)).save(buffer, 'GIF')
        self.assertEqual(post(TestClient(server.make_app(FakeEngine())), buffer.getvalue(), name='a.gif').status_code, 422)

    def test_model_failure_is_a_clear_502(self):
        """Lỗi mô hình do đầu ra bị cắt phải trả HTTP 502 cùng thông báo nêu nguyên nhân."""
        client = TestClient(server.make_app(FakeEngine(error=ValueError('Câu trả lời bị cắt'))))
        response = post(client, png())
        self.assertEqual(response.status_code, 502)
        self.assertIn('bị cắt', response.json()['detail'])

    def test_question_whitespace_is_normalised(self):
        """Khoảng trắng và xuống dòng trong câu hỏi phải được rút gọn thành một khoảng trắng."""
        self.assertEqual(server.clean_question('  Chiều   của\n lực? '), 'Chiều của lực?')


class SlowEngine(FakeEngine):
    """Bộ suy luận chậm ghi nhận số lời gọi đồng thời để kiểm tra khóa truy cập."""
    def __init__(self):
        """Khởi tạo khóa cùng bộ đếm số lời gọi đang chạy và mức đồng thời cao nhất."""
        super().__init__(); self.active = 0; self.peak = 0; import threading; self.guard = threading.Lock()
    def ask(self, image, question_vi):
        """Tăng bộ đếm khi bắt đầu xử lí, chờ ngắn rồi giảm bộ đếm trước khi trả đáp án mẫu."""
        import time
        with self.guard:
            self.active += 1; self.peak = max(self.peak, self.active)
        time.sleep(0.15)
        with self.guard:
            self.active -= 1
        return super().ask(image, question_vi)


class ConcurrencyTests(unittest.TestCase):
    """Kiểm tra cách máy chủ chia sẻ mô hình giữa các yêu cầu đồng thời."""
    def test_two_requests_never_use_the_model_at_the_same_time(self):
        """Bốn yêu cầu gửi song song phải cùng thành công và mỗi lúc chỉ một yêu cầu được dùng mô hình."""
        import concurrent.futures as cf
        engine = SlowEngine(); client = TestClient(server.make_app(engine))
        with cf.ThreadPoolExecutor(4) as pool:
            codes = list(pool.map(lambda _: post(client, png()).status_code, range(4)))
        self.assertEqual(codes, [200] * 4)
        self.assertEqual(engine.peak, 1)

    def test_status_answers_while_the_model_is_busy(self):
        """Khi mô hình đang xử lí ảnh, điểm cuối trạng thái vẫn phải trả HTTP 200 trong chưa đầy 0,1 giây."""
        import concurrent.futures as cf, time
        engine = SlowEngine(); client = TestClient(server.make_app(engine))
        with cf.ThreadPoolExecutor(2) as pool:
            slow = pool.submit(lambda: post(client, png()))
            time.sleep(0.03)
            started = time.perf_counter(); ok = client.get('/api/status').status_code
            self.assertEqual(ok, 200); self.assertLess(time.perf_counter() - started, 0.1)
            slow.result()


if __name__ == '__main__':
    unittest.main()
