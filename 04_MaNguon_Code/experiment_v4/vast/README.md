# Môi trường và lượt chạy trên RTX 4090

`lock-gpu.txt` khóa phiên bản cho huấn luyện và suy luận. `lock-lavis.txt` dành cho môi trường dựng kết quả tham chiếu. `setup_remote.sh` tạo hai môi trường riêng trong gói thực nghiệm có hồ sơ xác minh.

`run_s1.sh` học ScienceQA. `run_s23.sh` học S2 hoặc S3. Các pha `reference` và `parity` lần lượt xuất đầu ra LAVIS và đối chiếu với bản chuyển sang Transformers. Pha `train` kiểm lại điều kiện trước khi học, còn `pack` thu kết quả để mang về.

`run_diag.sh` đối chiếu mô hình nền và các điều kiện ảnh trên Validation. `run_r22.sh` thử thêm dữ kiện thị giác. `run_r25r26.sh` thử thêm dữ liệu và đưa câu hỏi vào Q-Former. `run_test.sh` lưu quy trình đánh giá cuối đã thực hiện của nhóm.
