#!/usr/bin/env bash
# Dùng ảnh Validation và các adapter đã chọn để sinh kết quả so sánh S0 và S3 trên ảnh thật hoặc ảnh trắng.
# Chạy riêng từng pha để kiểm được môi trường và đối chiếu mô hình trước khi dự đoán.
# S0-a dùng mẫu hỏi và cách tách đáp án chung với các mô hình đã học.
# S0-b dùng mẫu hỏi ngắn của BLIP-2 và chỉ lấy đáp án.
set -euo pipefail
cd "$(dirname "$0")/../../.."
phase="${1:?Usage: run_diag.sh preflight|reference|parity|predict|pack|show}"
if [[ "$phase" != show ]]; then
  mkdir -p smoke_runs diag_runs environment_reports
  exec > >(tee -a "diag_runs/$phase.log") 2>&1
fi
PY="${PY:-.venv-gpu/bin/python}"
T=04_MaNguon_Code/teacher_aligned
DATA=03_DuLieu/THUC_NGHIEM_CHINH/releases/4.3_sgk_fix/trainer/train_validation_en_reviewed.json
SEEDS=(42 43 44)

# Liệt kê tên và tùy chọn dự đoán cho các cấu hình chẩn đoán.
runs() {
  printf '%s\t%s\n' S0a "--symbol-map t5-tags-v1"
  printf '%s\t%s\n' S0b "--prompt-style blip2-short"
  for s in "${SEEDS[@]}"; do
    printf '%s\t%s\n' "S3_seed${s}" "--adapter s23_runs/S3_seed${s}/best --symbol-map t5-tags-v1"
    printf '%s\t%s\n' "S3blank_seed${s}" "--adapter s23_runs/S3_seed${s}/best --symbol-map t5-tags-v1 --image-condition blank"
  done
}

# Chạy dự đoán cho cấu hình được chọn và bỏ qua nếu đã có tệp kết quả.
predict_one() {
  local out="diag_runs/$1.json"
  if [[ -f "$out" ]]; then echo "skip $1 (done)"; return 0; fi
  # Tách kết quả dở dang ra để lần chạy sau không ghi đè.
  for f in "diag_runs/$1.run.json" "diag_runs/$1.phases.jsonl"; do [[ -e "$f" ]] && mv "$f" "$f.aborted-$(date +%s)"; done
  echo "=== start $1 $(date -u +%FT%TZ)"
  # shellcheck disable=SC2086
  $PY $T/predict.py --data "$DATA" --split validation --max-input 384 --max-new-tokens 192 --warmup 0 --output "$out" $2
  echo "=== done $1 $(date -u +%FT%TZ)"
}

case "$phase" in
  preflight)
    $PY 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    $PY $T/preflight.py
    for s in "${SEEDS[@]}"; do test -f "s23_runs/S3_seed${s}/best/adapter_model.safetensors"; done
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
      [[ -f "diag_runs/$name.json" ]] || { echo "$name is not complete; nothing packed."; exit 2; }
    done < <(runs)
    tar -czf diag_results.tar.gz --exclude=diag_runs/pack.log diag_runs smoke_runs environment_reports gpu_smoke_manifest.json
    sha256sum diag_results.tar.gz | tee diag_results.tar.gz.sha256
    ;;
  *) printf '%s\n' 'Choose preflight, reference, parity, predict, pack or show'; exit 2 ;;
esac
