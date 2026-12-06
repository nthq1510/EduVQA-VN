# Từ hình và câu hỏi đến lời giải

- `backbone.py` nạp các lớp thị giác của BLIP-2 từ LAVIS. `model.py` ghép đặc trưng ảnh với đầu vào Flan-T5-XL và nạp adapter.
- `shielding.py` che số, đơn vị và công thức khi dịch. `translate.py` gọi bộ dịch rồi kiểm việc khôi phục. `symbol_map.py` và `symbol_map_t5_v1.json` xử lí riêng các kí hiệu ngoài từ vựng của T5.
- `train.py` học adapter trên Train. `validation.py` sinh dự đoán trên Validation để chọn checkpoint. `checkpointing.py` ghi thêm trạng thái bộ tối ưu và vị trí đọc dữ liệu để tiếp tục một lượt bị ngắt.
- `predict.py` sinh dự đoán. `evaluate.py` đọc tệp dự đoán và đối chiếu tham chiếu. `core.py` quy định các trường được đưa vào mô hình và cách tách đáp án, lời giải.
- `review_app.py` mở giao diện duyệt bản dịch. `expert_review.py` kiểm và tổng hợp các phiếu đã điền.

S0 là mô hình nền. S1 học trên ScienceQA, S2 học tiếp từ S1 trên EduVQA-VN, còn S3 học trực tiếp trên EduVQA-VN. Xem các lệnh trong [hướng dẫn cài đặt](../../HUONG_DAN_CAI_DAT.md).
