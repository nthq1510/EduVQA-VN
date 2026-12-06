#!/usr/bin/env bash
# Đọc câu hỏi đã tách nhãn và adapter đã chọn để tạo dự đoán theo từng cấu hình và điều kiện ảnh.
# Phạm vi suy luận đã được chốt trước khi mở kết quả.
# Gói chạy chỉ nhận câu hỏi. Chấm riêng sau khi thu dự đoán.
# Có thể gọi từng pha kiểm tra, dự đoán, đo độ trễ hoặc thu kết quả.
# Mức A dùng câu hỏi tiếng Anh đã khóa.
# Mức C dịch câu hỏi sang Anh và dịch riêng đáp án, lời giải về Việt.
set -euo pipefail
cd "$(dirname "$0")/../../.."
phase="${1:?Usage: run_test.sh preflight|reference|parity|predict|pack|latency|qwen|pack_extra|show}"
if [[ "$phase" != show ]]; then
  mkdir -p smoke_runs test_runs environment_reports
  exec > >(tee -a "test_runs/$phase.log") 2>&1
fi
PY="${PY:-.venv-gpu/bin/python}"
T=04_MaNguon_Code/teacher_aligned
DATA=test_inputs/test_inputs_en.json
VAL=03_DuLieu/THUC_NGHIEM_CHINH/releases/4.3_sgk_fix/trainer/train_validation_en_reviewed.json
VI2EN_REVISION=ae7baa85da07dbe8e23ac26a9f5ef560c17e2138   # Phiên bản bộ dịch Việt sang Anh đã khóa.
SEEDS=(42 43 44)
LEVEL_C=(--machine-question-translation --to-vietnamese --translator vinai --translator-revision "$VI2EN_REVISION")

# Liệt kê tên và đối số cho từng cấu hình suy luận Test theo định dạng bộ chấm đọc.
runs() {
  for level in A C; do
    printf '%s\t%s\n' "S0b_${level}" "--prompt-style blip2-short"
    for s in "${SEEDS[@]}"; do
      printf '%s\t%s\n' "S2_seed${s}_${level}" "--adapter s23_runs/S2_seed${s}/best --symbol-map t5-tags-v1"
      printf '%s\t%s\n' "S3_seed${s}_${level}" "--adapter s23_runs/S3_seed${s}/best --symbol-map t5-tags-v1"
      printf '%s\t%s\n' "S3_seed${s}_${level}_blank" "--adapter s23_runs/S3_seed${s}/best --symbol-map t5-tags-v1 --image-condition blank"
    done
  done
}

# Sinh dự đoán cho một cấu hình và bỏ qua nếu tệp kết quả đã có.
predict_one() {
  local out="test_runs/$1.json" level_args=()
  if [[ -f "$out" ]]; then echo "skip $1 (done)"; return 0; fi
  # Tách tệp của lần chạy dở để không ghi đè bằng chứng khi chạy lại.
  for f in "test_runs/$1.run.json" "test_runs/$1.phases.jsonl"; do [[ -e "$f" ]] && mv "$f" "$f.aborted-$(date +%s)"; done
  [[ "$1" == *_C || "$1" == *_C_blank ]] && level_args=("${LEVEL_C[@]}")
  echo "=== start $1 $(date -u +%FT%TZ)"
  # shellcheck disable=SC2086
  $PY $T/predict.py --data "$DATA" --split test --confirm-test --max-input 384 --max-new-tokens 192 --warmup 0 \
      --output "$out" $2 ${level_args[@]+"${level_args[@]}"}
  echo "=== done $1 $(date -u +%FT%TZ)"
}

case "$phase" in
  preflight)
    $PY 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    $PY $T/preflight.py
    for st in S2 S3; do for s in "${SEEDS[@]}"; do test -f "s23_runs/${st}_seed${s}/best/adapter_model.safetensors"; done; done
    $PY -B 04_MaNguon_Code/experiment_v4/vast/check_test_bundle.py
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv || true
    df -h .
    ;;
  reference)
    .venv-lavis/bin/python 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    .venv-lavis/bin/python $T/validate_backbone.py export-lavis --image "$(cat smoke_data/parity_image.txt)" --prompt-file smoke_data/parity_prompt.txt --reference smoke_runs/lavis_reference.pt
    ;;
  parity)
    $PY $T/validate_backbone.py check --image "$(cat smoke_data/parity_image.txt)" --prompt-file smoke_data/parity_prompt.txt --reference smoke_runs/lavis_reference.pt --report smoke_runs/parity.json
    ;;
  predict)
    $PY 04_MaNguon_Code/experiment_v4/vast/workflow.py parity
    while IFS=$'\t' read -r name extra; do predict_one "$name" "$extra"; done < <(runs)
    ;;
  show)
    runs
    ;;
  pack)
    while IFS=$'\t' read -r name _; do
      [[ -f "test_runs/$name.json" ]] || { echo "$name is not complete; nothing packed."; exit 2; }
    done < <(runs)
    tar -czf test_results.tar.gz --exclude=test_runs/pack.log test_runs smoke_runs environment_reports gpu_smoke_manifest.json
    sha256sum test_results.tar.gz | tee test_results.tar.gz.sha256
    ;;
  latency)
    # Đo web trên Validation với S3 seed 42, gửi từng câu sau khi làm nóng.
    test -f test_results.tar.gz || { echo 'Run pack first so the Test predictions are safe.'; exit 2; }
    $PY -m pip install -c 04_MaNguon_Code/experiment_v4/vast/lock-gpu.txt \
        'fastapi==0.136.3' 'httpx==0.28.1' 'python-multipart==0.0.29'
    $PY -m pip check
    $PY -m pip freeze > environment_reports/pip-freeze-gpu-after-web.txt
    out=test_runs/latency_web_S3_seed42.json
    [[ -f "$out" ]] && { echo "skip latency (done)"; exit 0; }
    EDUVQA_ADAPTER="$PWD/s23_runs/S3_seed42/best" EDUVQA_TRANSLATOR_REVISION="$VI2EN_REVISION" \
      $PY -B 09_UngDung_Web/server/measure_latency.py --data "$VAL" --output "$out" --mode real --n 30 --seed 42 --warmup 2
    ;;
  qwen)
    # Phép so sánh tùy chọn dùng Qwen2-VL với câu hỏi tiếng Việt và cùng cấu hình sinh đã thử trên Validation.
    test -f test_results.tar.gz || { echo 'Run pack first so the Test predictions are safe.'; exit 2; }
    $PY -B $T/qwen_test.py --data "$DATA" --output test_runs/qwen2vl_vi_test.json
    ;;
  pack_extra)
    files=(test_runs/latency_web_S3_seed42.json test_runs/latency.log environment_reports/pip-freeze-gpu-after-web.txt)
    for f in test_runs/qwen2vl_vi_test.json test_runs/qwen2vl_vi_test.run.json test_runs/qwen.log; do [[ -f "$f" ]] && files+=("$f"); done
    for f in "${files[@]}"; do test -f "$f" || { echo "missing $f"; exit 2; }; done
    tar -czf test_extra.tar.gz "${files[@]}"
    sha256sum test_extra.tar.gz | tee test_extra.tar.gz.sha256
    ;;
  *) printf '%s\n' 'Choose preflight, reference, parity, predict, pack, latency, qwen, pack_extra or show'; exit 2 ;;
esac
