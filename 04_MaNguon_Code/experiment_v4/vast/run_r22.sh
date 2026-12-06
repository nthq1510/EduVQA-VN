#!/usr/bin/env bash
# Dùng các dữ kiện thị giác chuẩn trên Train và Validation để học S3 và xuất adapter cùng kết quả đối chứng.
# Đối chiếu mô hình qua run_diag.sh trước khi học. Có thể tiếp tục lượt bị ngắt.
set -euo pipefail
cd "$(dirname "$0")/../../.."
phase="${1:?Usage: run_r22.sh preflight|smoke|train|pack}"
mkdir -p r22_runs
PY="${PY:-.venv-gpu/bin/python}"
T=04_MaNguon_Code/teacher_aligned/train.py
DATA=03_DuLieu/THUC_NGHIEM_CHINH/releases/4.3_sgk_fix/trainer/train_validation_en_reviewed.json
FACTS=05_KetQuaThucNghiem/07_ChanDoan_Validation/2026-11-10_s3_ablation/reviewed_facts.json
DECISION=07_BienBan_TraoDoi/QUYET_DINH_CHAY_S3_FACT_2026-11-13.md
ARGS=(--data "$DATA" --seed 42 --rank 8 --lr 0.0001 --epochs 20 --accumulation 8 --max-input 384
      --max-target 512 --generation-max-new-tokens 192 --eduvqa-selection type_aware
      --early-stop-patience 3 --checkpoint-rule score --keep-recovery 2 --save-every-steps 10
      --symbol-map t5-tags-v1 --protocol-amendment-date 2026-11-13 --protocol-amendment-ref "$DECISION"
      --visual-facts "$FACTS")
case "$phase" in
  preflight)
    "$PY" 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    "$PY" -B $T "${ARGS[@]}" --output r22_runs/_preflight --preflight-only
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv || true
    ;;
  smoke)
    "$PY" 04_MaNguon_Code/experiment_v4/vast/workflow.py parity
    rm -rf r22_runs/_smoke
    "$PY" -B $T "${ARGS[@]}" --epochs 1 --max-steps 2 --generation-validation-limit 4 --output r22_runs/_smoke
    test -f r22_runs/_smoke/visual_facts_snapshot.json
    echo "smoke S3-fact passed"
    ;;
  train)
    "$PY" 04_MaNguon_Code/experiment_v4/vast/workflow.py parity
    out=r22_runs/S3fact_seed42
    if [[ -f "$out/complete.json" ]]; then echo "skip (complete)"; exit 0; fi
    resume=(); [[ -f "$out/run.json" ]] && resume=(--resume)
    "$PY" -B $T "${ARGS[@]}" --output "$out" "${resume[@]}"
    ;;
  pack)
    [[ -f r22_manifest.sha256 ]] || sha256sum gpu_smoke_manifest.json chain_r22.sh 04_MaNguon_Code/experiment_v4/vast/*.sh 04_MaNguon_Code/teacher_aligned/*.py "$FACTS" > r22_manifest.sha256
    tar -czf r22_results.tar.gz --exclude='*/recovery' --exclude='r22_runs/_preflight' r22_runs smoke_runs environment_reports r22_manifest.sha256 gpu_smoke_manifest.json
    sha256sum r22_results.tar.gz | tee r22_results.tar.gz.sha256
    ;;
  *) echo 'Choose preflight, smoke, train or pack'; exit 2 ;;
esac
