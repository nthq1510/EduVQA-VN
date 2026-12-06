# Kiểm thử web

`test_server.py` dùng máy khách HTTP trong cùng tiến trình để kiểm tải ảnh, phản hồi, xử lí lỗi và yêu cầu đồng thời trên CPU. `kich_ban_demo.py` chạy với adapter thật trên GPU, cần dữ liệu Train/Validation đã duyệt và các ảnh mà bản dữ liệu trỏ đến. Thư mục `fixtures/` chứa hình thử và ánh xạ loại câu Validation cho kịch bản này.
