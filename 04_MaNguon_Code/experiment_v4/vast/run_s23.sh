#!/usr/bin/env bash
# Huấn luyện S2 và S3 trên Train của EduVQA-VN và chọn adapter bằng Validation.
# Theo giao thức, mỗi lượt học tối đa 20 epoch và theo dõi loss để dừng sớm.
# Điểm chọn checkpoint được tính theo loại đáp án trên bản tiếng Anh đã duyệt.
# Các lượt dùng cùng bản đồ kí hiệu. S2 bắt đầu từ S1, còn S3 khởi tạo adapter mới.
set -euo pipefail
cd "$(dirname "$0")/../../.."
phase="${1:?Usage: run_s23.sh preflight|reference|parity|train <S2|S3> <seed>|train_all|pack|show <S2|S3> <seed>}"
if [[ "$phase" != show ]]; then
  mkdir -p smoke_runs s23_runs environment_reports
  exec > >(tee -a "s23_runs/$phase.log") 2>&1
fi
PY="${PY:-.venv-gpu/bin/python}"
T=04_MaNguon_Code/teacher_aligned
DATA=03_DuLieu/THUC_NGHIEM_CHINH/releases/4.3_sgk_fix/trainer/train_validation_en_reviewed.json
REF=07_BienBan_TraoDoi/QUYET_DINH_HUAN_LUYEN_LAI_2026-11-08.md
S1_ADAPTER=s1_runs/s1/best
SEEDS=(42 43 44)

# In các tham số huấn luyện chung theo thư mục đầu ra và hạt giống.
common_args() {
  printf '%s\n' --data "$DATA" --output "$1" --epochs 20 --early-stop-patience 3 --eduvqa-selection type_aware
  printf '%s\n' --symbol-map t5-tags-v1 --max-input 384 --max-target 512 --generation-max-new-tokens 192
  printf '%s\n' --rank 8 --lr 0.0001 --accumulation 8 --save-every-steps 10 --keep-recovery 2 --seed "$2"
  printf '%s\n' --protocol-amendment-date 2026-11-08 --protocol-amendment-ref "$REF"
}

# Ghép tham số chung với tùy chọn riêng của cấu hình để tạo danh sách đối số.
run_args() {
  RUN_ARGS=()
  while IFS= read -r line; do RUN_ARGS+=("$line"); done < <(common_args "$3" "$2")
  case "$1" in
    S2) RUN_ARGS+=(--adapter-init "$S1_ADAPTER") ;;
    S3) ;;
    *) echo "Unknown configuration $1 (use S2 or S3)"; exit 2 ;;
  esac
}

# Chạy huấn luyện một cấu hình với hạt giống đã chọn và lưu vào thư mục tương ứng.
train_one() {
  local out="s23_runs/${1}_seed${2}"
  run_args "$1" "$2" "$out"
  if [[ -f "$out/complete.json" ]]; then echo "skip $1 seed $2 (complete)"; return 0; fi
  if [[ -f "$out/run.json" ]]; then
    echo "=== resume $1 seed $2 $(date -u +%FT%TZ)"
    $PY $T/train.py "${RUN_ARGS[@]}" --resume
  else
    # Tách thư mục của lần dừng quá sớm vì chưa có hồ sơ để tiếp tục.
    [[ -e "$out" ]] && mv "$out" "$out.aborted-$(date +%s)"
    echo "=== start $1 seed $2 $(date -u +%FT%TZ)"
    $PY $T/train.py "${RUN_ARGS[@]}"
  fi
  echo "=== done $1 seed $2 $(date -u +%FT%TZ)"
}

case "$phase" in
  preflight)
    $PY 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    $PY $T/preflight.py
    for cfg in S2 S3; do
      run_args "$cfg" 42 "s23_runs/preflight_$cfg"
      $PY $T/train.py "${RUN_ARGS[@]}" --preflight-only
    done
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
    train_one "${2:?configuration S2 or S3}" "${3:?seed}"
    ;;
  train_all)
    $PY 04_MaNguon_Code/experiment_v4/vast/workflow.py parity
    for seed in "${SEEDS[@]}"; do
      train_one S2 "$seed"
      train_one S3 "$seed"
    done
    ;;
  show)  # In đối số của một lượt để kiểm trước khi học.
    run_args "${2:?S2 or S3}" "${3:?seed}" "s23_runs/${2}_seed${3}"
    printf '%s\n' "${RUN_ARGS[@]}"
    ;;
  pack)
    for cfg in S2 S3; do for seed in "${SEEDS[@]}"; do
      [[ -f "s23_runs/${cfg}_seed${seed}/complete.json" ]] || { echo "${cfg} seed ${seed} is not complete; nothing packed."; exit 2; }
    done; done
    # Đóng gói adapter, lịch sử và dự đoán từng epoch để đối chiếu. Giữ bản phục hồi tại máy chạy.
    tar -czf s23_results.tar.gz --exclude='s23_runs/*/recovery' --exclude=s23_runs/pack.log \
        s23_runs smoke_runs environment_reports gpu_smoke_manifest.json
    sha256sum s23_results.tar.gz | tee s23_results.tar.gz.sha256
    ;;
  *) printf '%s\n' 'Choose preflight, reference, parity, train <S2|S3> <seed>, train_all, or pack'; exit 2 ;;
esac
