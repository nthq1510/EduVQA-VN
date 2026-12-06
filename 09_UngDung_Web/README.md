# Web hỏi đáp Vật lí 12

Chọn một ảnh PNG, JPEG hoặc WebP và nhập một câu hỏi tiếng Việt. Máy chủ nhận ảnh tới 8 MB, mỗi cạnh từ 32 đến 6.000 điểm ảnh, câu hỏi từ 3 đến 400 kí tự. [Bộ thử demo](bo_thu_demo/README.md) có các cặp ảnh và câu hỏi để nhập thử.

Ở chế độ `mock`, máy chủ xác nhận yêu cầu và trang hiển thị thông báo thử giao diện. Ở chế độ `real`, hệ thống xử lí từng yêu cầu trên GPU và hiển thị cả bản dịch trung gian. Chỉ số độ chắc chắn là trung bình xác suất các token đã sinh. Nhóm chưa hiệu chỉnh chỉ số này để ước lượng xác suất đáp án đúng.

Thực hiện mục 1 hoặc 3 của [hướng dẫn cài đặt](../HUONG_DAN_CAI_DAT.md) tùy máy. Mã máy chủ nằm trong `server/`, còn HTML, CSS và JavaScript nằm trong `web/`.
