# EduVQA-VN · Hỏi đáp với hình Vật lí 12

> Bản đăng công khai này không kèm ảnh của bộ thử vì ảnh bắt nguồn từ sách giáo khoa. Bạn có thể thử web bằng một hình Vật lí bất kì. Ảnh bộ thử có trong tệp nén nộp khóa luận.

## Thử web

Giải nén gói. Trên macOS hoặc Linux, mở Terminal trong thư mục `EduVQA-VN_MaNguon` và chạy các lệnh sau với Python 3.11.

```sh
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r 09_UngDung_Web/requirements.txt 'Pillow==12.2.0'
EDUVQA_MODE=mock python -B 09_UngDung_Web/server/app.py
```

Mở `http://127.0.0.1:8000`, chọn ảnh `09_UngDung_Web/bo_thu_demo/anh/v3_p152_q01.png` và nhập “Dụng cụ nào trong hình dùng để theo dõi sự nóng lên của nước trong bình?”. Bấm gửi. Trang hiện “Chế độ thử giao diện”. Sau khi cài thư viện Python, bạn có thể thử ngoại tuyến trên CPU. Nhấn Ctrl+C trong Terminal để dừng máy chủ.

## Hệ thống hỏi đáp

Người dùng tải một hình minh họa Vật lí 12 và đặt câu hỏi bằng tiếng Việt. Hệ thống trả về đáp án ngắn, lời giải và bản tiếng Anh trung gian để người đọc xem lại bước dịch.

```text
Ảnh → ViT-L/14 → Q-Former → đặc trưng ảnh ──────────┐
Câu hỏi Việt → che kí hiệu → VinAI → câu hỏi Anh ──┴→ Flan-T5-XL + adapter
      → khôi phục kí hiệu → tách đáp án và lời giải → dịch từng phần về tiếng Việt
```

Để chạy ba bộ kiểm thử, xem mục 2 trong [hướng dẫn cài đặt](HUONG_DAN_CAI_DAT.md). Mục 3 hướng dẫn chạy mô hình thật trên RTX 4090. Mục 4 và 5 dành cho huấn luyện và chấm trên Validation.

## Tìm tệp

```text
HUONG_DAN_CAI_DAT.md                 Các lệnh cài đặt và chạy trên macOS hoặc Linux
requirements-cpu.txt                 Thư viện cho kiểm thử, xử lí dữ liệu và báo cáo
04_MaNguon_Code/teacher_aligned/      Mô hình, dịch, bảo vệ kí hiệu, huấn luyện và suy luận
04_MaNguon_Code/experiment_v4/        Chuẩn bị dữ liệu, bộ chấm, phân tích và tạo gói GPU
04_MaNguon_Code/experiment_v4/vast/   Môi trường đã khóa và các lệnh chạy theo pha
04_MaNguon_Code/tests/               Kiểm thử mô hình và quy trình thực nghiệm
09_UngDung_Web/server/               API nhận ảnh và câu hỏi
09_UngDung_Web/web/                  Trang hỏi đáp và tài nguyên trình duyệt
09_UngDung_Web/models/S3_seed42/best/ Adapter dùng trong demo
09_UngDung_Web/bo_thu_demo/           Ảnh Validation và câu hỏi để nhập thử
09_UngDung_Web/tests/                Kiểm thử máy chủ và kịch bản thử với mô hình thật
chain_r22.sh                         Chạy phép đối chứng dùng dữ kiện thị giác
chain_r25r26.sh                      Chạy hai phép đối chứng trên tập Train bổ sung
```

Đây là bản trình bày đã thêm chú thích tiếng Việt. Nhóm lưu riêng bản mã đúng từng byte đã chạy Test. Bộ dữ liệu và trọng số nền được cấp riêng. Demo đã chạy với S3 trên RTX 4090 trong khóa luận, xem mục 6.1 và Bảng 5.12. Mô hình vẫn có thể trả lời sai, kể cả khi hình thiếu dữ kiện.
