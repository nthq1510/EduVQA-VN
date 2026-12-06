# Máy chủ

`app.py` phục vụ trang hỏi đáp. `GET /api/status` cho biết chế độ hiện tại. `POST /api/ask` nhận hai trường biểu mẫu `image` và `question`, trả về các bước xử lí và kết quả ở dạng JSON. `measure_latency.py` gửi câu hỏi Validation qua API trong cùng tiến trình để đo thời gian xử lí.
