# Adapter S3, seed 42

Đây là phần trọng số LoRA học trên EduVQA-VN và được chọn bằng Validation. `adapter_config.json` quy định cách gắn adapter vào Flan-T5, `adapter_model.safetensors` chứa trọng số và `selection.json` ghi checkpoint đã chọn. Đặt `EDUVQA_ADAPTER` trỏ tới thư mục này và `EDUVQA_SYMBOL_MAP=t5-tags-v1` khi chạy web thật.
