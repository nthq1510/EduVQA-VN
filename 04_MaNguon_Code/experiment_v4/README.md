# Chuẩn bị dữ liệu và chấm kết quả

`prepare.py` chia theo nhóm nguồn để các câu hỏi chung hình hoặc nguồn cùng thuộc một tập. `prepare_scienceqa.py` ghép dữ liệu ScienceQA với mã câu chính thức và ghi lại các ảnh trùng. `finalize.py` kiểm giới hạn đầu vào và đối chiếu ảnh giữa hai bộ. `translate_local.py` tạo bản dịch nháp cho bước duyệt.

`scoring.py` và `metrics.py` chấm đáp án theo loại, trong đó có số và đơn vị. `en_canonical_v4.py` giữ dấu âm khi chuẩn hóa văn bản tiếng Anh. `text_metrics.py` tính điểm văn bản. `reporting.py` lấy mẫu lại theo nhóm nguồn khi tính khoảng tin cậy. `cham_test.py` là mã đã dùng để chấm các lượt dự đoán lưu riêng sau thực nghiệm.

Các tệp `build_vast_*.py` dựng gói theo pha và kiểm mã băm của đầu vào trước khi chép. [Thư mục vast](vast/README.md) chứa các lệnh cho máy GPU. `test_*.py` là kiểm thử phần mềm, chủ yếu dùng ví dụ tổng hợp.
