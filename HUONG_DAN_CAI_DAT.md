# Cài đặt và chạy EduVQA-VN

## 1. Thử web

Giải nén gói. Trên macOS hoặc Linux, mở Terminal trong thư mục `EduVQA-VN_MaNguon` và chạy các lệnh sau với Python 3.11.

```sh
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r 09_UngDung_Web/requirements.txt 'Pillow==12.2.0'
EDUVQA_MODE=mock python -B 09_UngDung_Web/server/app.py
```

Mở `http://127.0.0.1:8000`, chọn ảnh `09_UngDung_Web/bo_thu_demo/anh/v3_p152_q01.png` và nhập “Dụng cụ nào trong hình dùng để theo dõi sự nóng lên của nước trong bình?”. Bấm gửi. Trang hiện “Chế độ thử giao diện”. Sau khi cài thư viện Python, bạn có thể thử ngoại tuyến trên CPU. Nhấn Ctrl+C trong Terminal để dừng máy chủ.

## 2. Chạy kiểm thử

Trong môi trường CPU ở trên, có thể chạy ngay kiểm thử máy chủ. Hai bộ còn lại dùng thêm PyTorch, Transformers, bộ xử lí ảnh, thư viện thống kê và thư viện đọc bảng. Phiên bản CPU lấy từ môi trường của nhóm.

```sh
source .venv-cpu/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python -B -m unittest discover -v -s 09_UngDung_Web/tests
python -m pip install -r requirements-cpu.txt
python -m pip check
python -B -m unittest discover -v -s 04_MaNguon_Code/tests
python -B -m unittest discover -v -s 04_MaNguon_Code/experiment_v4
```

Trong bộ `04_MaNguon_Code/tests`, bốn ca sau cần tài liệu hoặc dữ liệu được lưu riêng.

| Mô-đun | Ca cần hồ sơ gốc | Hồ sơ |
|---|---|---|
| test_build_vast_s23 | test_builder_expectations_match_the_active_release | Con trỏ dữ liệu hiện hành và tệp huấn luyện |
| test_build_vast_s23 | test_decision_is_locked_and_matches_the_script | Quyết định huấn luyện đã khóa ngày 08/11 |
| test_build_vast_s23 | test_gate_opens_only_with_the_amendment | Con trỏ dữ liệu, tệp huấn luyện và quyết định |
| test_review_protocol | test_real_split_history_reconstructs_without_test_references | Bản chia tập và lịch sử nhóm nguồn |

Hai ca `test_train_validation_has_no_unk_after_mapping` và `test_on_the_real_release_only_spaces_are_added` tự bỏ qua khi thiếu dữ liệu. Một số ca cần bộ tách từ Flan-T5 trong bộ nhớ đệm. Có thể dùng mẫu tên để chạy một nhóm ca, ví dụ nhóm kiểm tra phục hồi.

```sh
python -B -m unittest discover -v -s 04_MaNguon_Code/tests -p 'test_recovery*.py'
```

## 3. Chạy web với mô hình thật

Dùng Linux x86_64, Python 3.10, NVIDIA RTX 4090 24 GB và trình điều khiển hỗ trợ CUDA 12.4. Kiểm GPU bằng `nvidia-smi`. Cho phép tải trọng số ở lần đầu. Với môi trường thực nghiệm đầy đủ, hướng dẫn máy của nhóm dự trù ít nhất 120 GB dung lượng đĩa.

Cài môi trường riêng cho GPU. Các phiên bản PyTorch, torchvision và thư viện phụ thuộc lấy từ cấu hình đã khóa của dự án. Lệnh cài web dùng cùng bản Pillow với GPU.

```sh
python3.10 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install 'pip==24.3.1' 'setuptools==75.6.0' 'wheel==0.45.1'
python -m pip install 'torch==2.5.1' 'torchvision==0.20.1' --index-url https://download.pytorch.org/whl/cu124
V=04_MaNguon_Code/experiment_v4/vast
python -m pip install -r "$V/lock-gpu.txt"
python -m pip install -c "$V/lock-gpu.txt" -r 09_UngDung_Web/requirements.txt
python -m pip check
python -c 'import torch; print(torch.cuda.get_device_name(0))'
export EDUVQA_MODE=real
export EDUVQA_ADAPTER="$PWD/09_UngDung_Web/models/S3_seed42/best"
export EDUVQA_SYMBOL_MAP=t5-tags-v1
export EDUVQA_TRANSLATOR_REVISION=ae7baa85da07dbe8e23ac26a9f5ef560c17e2138
python -B 09_UngDung_Web/server/app.py
```

Máy chủ nghe tại `127.0.0.1:8000` trên máy GPU. Để dùng trình duyệt trên máy cá nhân, mở chuyển tiếp cổng qua kết nối SSH của người vận hành. Khi mở trang lần đầu, phần nạp mô hình có thể mất thời gian. `/api/status` phải báo `demo: false`, adapter `S3_seed42` và bản đồ kí hiệu `t5-tags-v1`. Bản đồ này khôi phục các kí hiệu mà bộ tách từ của T5 không đọc trực tiếp được.

Mô hình lấy hai tệp LAVIS `clip_vit_L.pth` và `blip2_pretrained_flant5xl_vitL.pth` vào `03_DuLieu/model_cache/blip2_vitL/` dưới gốc gói. Flan-T5-XL và hai chiều của VinAI dùng bộ nhớ đệm Hugging Face. Web có thể nhận ảnh do người dùng tải lên mà không cần đặt toàn bộ bộ dữ liệu vào máy.

## 4. Chuẩn bị dữ liệu và huấn luyện

Để dùng dữ liệu đã duyệt, giữ nguyên cây thư mục và tên tệp trong bản dữ liệu được cấp riêng.

| Đường dẫn dưới gốc làm việc | Dùng cho |
|---|---|
| `03_DuLieu/THUC_NGHIEM_CHINH/active_experiment_release.json` | Chọn đúng bản dữ liệu và danh mục mã băm |
| `03_DuLieu/THUC_NGHIEM_CHINH/scienceqa/train_validation.json` | Train và Validation của S1 |
| `03_DuLieu/THUC_NGHIEM_CHINH/releases/4.3_sgk_fix/trainer/train_validation_en_reviewed.json` | Train và Validation đã duyệt cho S2, S3 |
| `03_DuLieu/image_release_2026-10-22/` và các đường dẫn ảnh ghi trong bản dữ liệu | Nội dung ảnh cần cho học và dự đoán |
| `03_DuLieu/image_path_aliases.json` | Đối chiếu ảnh theo mã băm nếu tên lịch sử đã thay đổi |
| `07_BienBan_TraoDoi/QUYET_DINH_HUAN_LUYEN_LAI_2026-11-08.md` | Điều kiện chọn checkpoint S2, S3 |
| `s1_runs/s1/best/` trong gói học S2/S3 | Adapter S1 đã chọn để khởi tạo S2 |

Mã dựng dữ liệu từ đầu nằm ở `experiment_v4/prepare.py` và `prepare_scienceqa.py`. Bước ScienceQA cần dữ liệu Parquet cùng hai danh sách chính thức `scienceqa_problems.json`, `scienceqa_pid_splits.json`. Với EduVQA-VN, `prepare.py` đọc `03_DuLieu/NHAN_CHINH/`, chia theo nhóm nguồn rồi xuất bản cho huấn luyện. Với bản đã duyệt, dùng trực tiếp con trỏ và danh mục của bản đó.

Để chạy lại giao thức đã khóa, mở gói huấn luyện S1 hoặc S2/S3 tương ứng. Gói này cần có mã gốc nguyên byte, danh mục mã băm, bằng chứng CPU và dữ liệu của lượt chạy. Chú thích trong bản trình bày làm thay đổi mã băm. Khi cần dựng lại gói S2/S3, xem các tham số của bộ dựng bằng `python -B 04_MaNguon_Code/experiment_v4/build_vast_s23.py --help` trong dự án gốc.

Trong thư mục gốc của gói huấn luyện trên RTX 4090, chọn hai biến phù hợp. Ví dụ dưới đây dùng S2/S3. Với S1, đặt `RUN=run_s1.sh` và `TRAIN=train`.

```sh
V=04_MaNguon_Code/experiment_v4/vast
RUN=run_s23.sh
TRAIN=train_all
bash "$V/setup_remote.sh" gpu &&
bash "$V/setup_remote.sh" lavis &&
bash "$V/$RUN" preflight &&
bash "$V/$RUN" reference &&
bash "$V/$RUN" parity &&
bash "$V/$RUN" "$TRAIN" &&
bash "$V/$RUN" pack
```

## 5. Dự đoán và chấm trên Validation

Trong gốc gói mã, với môi trường GPU ở mục 3, đặt dữ liệu đã duyệt và ảnh như mục 4. Ví dụ dưới đây chạy mức A, tức dùng câu hỏi tiếng Anh đã duyệt và chấm bằng tham chiếu tiếng Anh. Dùng thư mục kết quả mới cho mỗi lần chạy.

```sh
source .venv-gpu/bin/activate
T=04_MaNguon_Code/teacher_aligned
DATA=03_DuLieu/THUC_NGHIEM_CHINH/releases/4.3_sgk_fix/trainer/train_validation_en_reviewed.json
OUT=ket_qua_validation
mkdir "$OUT" &&
python -B "$T/predict.py" --data "$DATA" --split validation \
  --adapter "$PWD/09_UngDung_Web/models/S3_seed42/best" \
  --symbol-map t5-tags-v1 --output "$OUT/S3_seed42_A.json" &&
python -B "$T/evaluate.py" --data "$DATA" --split validation \
  --predictions "$OUT/S3_seed42_A.json" --reference-language en \
  --scorer-revision answer-contract-2026-11-14-en-candidate-v4 \
  --output "$OUT/diem_A.json"
```

Để đọc quy trình đánh giá cuối trong luận văn, xem `experiment_v4/build_vast_test.py` (tách đầu vào suy luận khỏi nhãn), `vast/run_test.sh` (các điều kiện sinh) và `experiment_v4/cham_test.py` (chấm dự đoán đã lưu). Lượt demo, kiểm thử và ví dụ chấm ở trên đều độc lập với tập Test.

## Khi gặp lỗi

- **Web báo thiếu thư viện hoặc không nhận biểu mẫu.** Kích hoạt đúng môi trường rồi cài lại requirements của web cùng phiên bản Pillow ở mục tương ứng. Tên gói xử lí biểu mẫu là `python-multipart`.
- **Cổng 8000 đang dùng.** Đặt `EDUVQA_PORT=8001` trước lệnh chạy và mở lại đúng cổng. Nếu môi trường cấm mở cổng, chạy kiểm thử máy chủ ở mục 2.
- **Chế độ thật báo thiếu CUDA, adapter hoặc dung lượng.** Kiểm `nvidia-smi`, kết quả nhận GPU của PyTorch, quyền ghi bộ nhớ đệm và hai tệp `adapter_config.json`, `adapter_model.safetensors` trong thư mục `best/`.
- **Thiếu ảnh, bản dịch hoặc sai mã băm.** Kiểm con trỏ dữ liệu, vị trí ảnh và phiên bản mã theo hồ sơ thực nghiệm. Giữ nguyên mã băm đối chiếu. Nếu đang tiếp tục một lượt dở, dùng đúng snapshot mã và checkpoint phục hồi của lượt ấy.
- **Lệnh Bash dừng ở `/dev/fd`.** Pha ghi nhật kí của Bash cần quyền mở bộ mô tả tệp. Chạy các pha GPU và ca kiểm liên quan trong môi trường Linux cho phép thao tác này.
