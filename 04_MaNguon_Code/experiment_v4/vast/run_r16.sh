#!/usr/bin/env bash
# Đọc dữ liệu Validation, đối chiếu mô hình rồi ghi dự đoán, độ trễ web và gói kết quả.
set -euo pipefail
cd "$(dirname "$0")/../../.."
phase="${1:?Usage: run_r16.sh preflight|reference|parity|predict|web|pack}"
mkdir -p smoke_runs r16_runs/pred
exec > >(tee -a "r16_runs/$phase.log") 2>&1
PY=.venv-gpu/bin/python
T=04_MaNguon_Code/teacher_aligned
DATA=03_DuLieu/THUC_NGHIEM_CHINH/releases/4.1_review_complete/trainer/train_validation_en_reviewed.json
VINAI=ae7baa85da07dbe8e23ac26a9f5ef560c17e2138

# Bỏ qua lượt đã xong và tách lượt bị ngắt để có thể bắt đầu lại.
predict_one() {
  local name="$1"; shift
  local out="r16_runs/pred/$name.json"
  if [[ -f "$out" ]]; then echo "skip $name (done)"; return; fi
  for f in "${out%.json}.run.json" "${out%.json}.phases.jsonl"; do
    [[ -f "$f" ]] && mv "$f" "$f.aborted-$(date +%s)"
  done
  echo "=== $name $(date -u +%FT%TZ)"
  $PY $T/predict.py --data "$DATA" --split validation --output "$out" "$@"
  echo "=== $name done $(date -u +%FT%TZ)"
}

case "$phase" in
  preflight)
    $PY 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    $PY $T/preflight.py
    ;;
  reference)
    .venv-lavis/bin/python 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    .venv-lavis/bin/python $T/validate_backbone.py export-lavis --image "$(cat smoke_data/parity_image.txt)" --prompt-file smoke_data/parity_prompt.txt --reference smoke_runs/lavis_reference.pt
    .venv-lavis/bin/python $T/parity_multi.py export-lavis --samples r16_data/parity_samples.json --reference-dir r16_runs/lavis_multi
    ;;
  parity)
    $PY $T/validate_backbone.py check --image "$(cat smoke_data/parity_image.txt)" --prompt-file smoke_data/parity_prompt.txt --reference smoke_runs/lavis_reference.pt --report smoke_runs/parity.json
    # Ghi cả kết quả không đạt để tránh chọn lại ngưỡng sau khi biết kết quả.
    $PY $T/parity_multi.py check --samples r16_data/parity_samples.json --reference-dir r16_runs/lavis_multi --report r16_runs/parity_multi.json || echo "PARITY_MULTI_NOT_MET (report kept)"
    ;;
  predict)
    $PY 04_MaNguon_Code/experiment_v4/vast/workflow.py parity
    B=(--to-vietnamese --translator vinai --translator-revision "$VINAI")
    C=("${B[@]}" --machine-question-translation)
    # Ưu tiên mô hình đã học, sau đó tới mô hình nền và các lượt không dùng nội dung ảnh.
    for s in S2 S3; do
      predict_one "${s}_A" --adapter "adapters/$s/best"
      predict_one "${s}_B" --adapter "adapters/$s/best" "${B[@]}"
      predict_one "${s}_C" --adapter "adapters/$s/best" "${C[@]}"
    done
    predict_one S0_A
    predict_one S0_B "${B[@]}"
    predict_one S0_C "${C[@]}"
    predict_one S2_A_blank --adapter adapters/S2/best --image-condition blank
    predict_one S3_A_blank --adapter adapters/S3/best --image-condition blank
    ;;
  web)
    # Cài thư viện web sau cùng để môi trường dự đoán không đổi giữa chừng.
    $PY -m pip install 'fastapi==0.136.3' 'uvicorn==0.48.0' 'python-multipart==0.0.29' 'httpx==0.28.1'
    $PY -m pip check
    $PY -m pip freeze > environment_reports/pip-freeze-gpu-web.txt
    if [[ -f r16_runs/web_latency.json ]]; then echo "skip web (done)"; exit 0; fi
    EDUVQA_MODE=real EDUVQA_ADAPTER="$PWD/adapters/S3/best" EDUVQA_TRANSLATOR_REVISION="$VINAI" \
      $PY 09_UngDung_Web/server/measure_latency.py --data "$DATA" --mode real --n 50 --warmup 2 --output r16_runs/web_latency.json
    ;;
  pack)
    tar -czf r16_results.tar.gz --exclude=pack.log r16_runs smoke_runs environment_reports gpu_smoke_manifest.json
    sha256sum r16_results.tar.gz | tee r16_results.tar.gz.sha256
    ;;
  *) printf '%s\n' 'Choose preflight, reference, parity, predict, web, or pack'; exit 2 ;;
esac
