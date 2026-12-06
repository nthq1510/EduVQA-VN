#!/usr/bin/env bash
# Huấn luyện S1 từ ảnh và câu hỏi ScienceQA, lưu adapter và lịch sử Validation.
# Giới hạn 15 epoch và dừng khi loss trên Validation không giảm trong ba epoch.
# Cố định seed và giới hạn độ dài sinh để các lượt có thể đối chiếu.
set -euo pipefail
cd "$(dirname "$0")/../../.."
phase="${1:?Usage: run_s1.sh preflight|reference|parity|train|pack}"
mkdir -p smoke_runs s1_runs environment_reports
exec > >(tee -a "s1_runs/$phase.log") 2>&1
PY=.venv-gpu/bin/python
T=04_MaNguon_Code/teacher_aligned
DATA=03_DuLieu/THUC_NGHIEM_CHINH/scienceqa/train_validation.json
OUT=s1_runs/s1
S1_ARGS=(--data "$DATA" --output "$OUT" --epochs 15 --early-stop-patience 3 --checkpoint-rule score
         --max-input 768 --max-target 768 --generation-max-new-tokens 768 --seed 42
         --rank 8 --lr 0.0001 --accumulation 8 --save-every-steps 10 --keep-recovery 2)

case "$phase" in
  preflight)
    $PY 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    $PY $T/preflight.py
    $PY $T/train.py "${S1_ARGS[@]/#$OUT/s1_runs/preflight}" --preflight-only
    df -h .
    ;;
  reference)
    .venv-lavis/bin/python 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    .venv-lavis/bin/python $T/validate_backbone.py export-lavis --image "$(cat smoke_data/parity_image.txt)" --prompt-file smoke_data/parity_prompt.txt --reference smoke_runs/lavis_reference.pt
    ;;
  parity)
    $PY $T/validate_backbone.py check --image "$(cat smoke_data/parity_image.txt)" --prompt-file smoke_data/parity_prompt.txt --reference smoke_runs/lavis_reference.pt --report smoke_runs/parity.json
    ;;
  train)
    $PY 04_MaNguon_Code/experiment_v4/vast/workflow.py parity
    if [[ -f "$OUT/complete.json" ]]; then echo "skip train (complete)"; exit 0; fi
    if [[ -f "$OUT/run.json" ]]; then
      echo "=== resume $(date -u +%FT%TZ)"
      $PY $T/train.py "${S1_ARGS[@]}" --resume
    else
      # Tách thư mục của lần dừng quá sớm vì chưa có hồ sơ để tiếp tục.
      [[ -e "$OUT" ]] && mv "$OUT" "$OUT.aborted-$(date +%s)"
      echo "=== start $(date -u +%FT%TZ)"
      $PY $T/train.py "${S1_ARGS[@]}"
    fi
    echo "=== train done $(date -u +%FT%TZ)"
    ;;
  pack)
    [[ -f "$OUT/complete.json" ]] || { echo "S1 is not complete; nothing packed."; exit 2; }
    # Chỉ đóng gói adapter, lịch sử và dự đoán. Bản phục hồi đầy đủ ở lại máy chạy.
    tar -czf s1_results.tar.gz --exclude="$OUT/recovery" --exclude=s1_runs/pack.log \
        s1_runs smoke_runs environment_reports gpu_smoke_manifest.json
    sha256sum s1_results.tar.gz | tee s1_results.tar.gz.sha256
    ;;
  *) printf '%s\n' 'Choose preflight, reference, parity, train, or pack'; exit 2 ;;
esac
