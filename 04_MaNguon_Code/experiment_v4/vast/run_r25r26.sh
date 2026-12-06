#!/usr/bin/env bash
# Huấn luyện S3 trên dữ liệu bổ sung và so với Q-Former nhận câu hỏi. Ghi kết quả trên ảnh gốc và ảnh trắng.
# Hai nhánh dùng cùng seed và chỉ đánh giá trên Validation.
# Chọn nhánh và pha thực thi qua hai đối số của lệnh.
# Dùng bộ chấm bản 3 để chọn epoch trước khi đo với ảnh trắng.
set -euo pipefail
cd "$(dirname "$0")/../../.."
run="${1:?Usage: run_r25r26.sh r25|r26|all phase}"; phase="${2:?phase}"
mkdir -p r2526_runs
PY="${PY:-.venv-gpu/bin/python}"
T=04_MaNguon_Code/teacher_aligned/train.py
DATA=03_DuLieu/THUC_NGHIEM_CHINH/mo_rong_dot2_2026-11-13/train_validation_en_reviewed_plus_pilot_dot2.json
DECISION=07_BienBan_TraoDoi/QUYET_DINH_CHAY_R25_R26_2026-11-13.md
CACHE=03_DuLieu/model_cache/blip2_vitL
STAGE1_SHA=73d7bf2c8b00eab4d44022a87b1ecf8435b6658c3f355b4d33dea38e37cb37bc
ARGS=(--data "$DATA" --seed 42 --rank 8 --lr 0.0001 --epochs 20 --accumulation 8 --max-input 384
      --max-target 512 --generation-max-new-tokens 192 --eduvqa-selection type_aware
      --early-stop-patience 3 --checkpoint-rule score --keep-recovery 2 --save-every-steps 10
      --symbol-map t5-tags-v1 --protocol-amendment-date 2026-11-13 --protocol-amendment-ref "$DECISION")
case "$run" in
  r25) EXTRA=(); out=r2526_runs/r25_S3data_seed42 ;;
  r26) EXTRA=(--qformer-lora --qformer-rank 8 --qformer-text); out=r2526_runs/r26_Gdata_seed42 ;;
  all) [[ "$phase" == pack ]] || { echo 'all only with pack'; exit 2; } ;;
  *) echo 'Choose r25, r26 or all'; exit 2 ;;
esac
# Lấy trọng số dùng cho nhánh chữ của Q-Former và đối chiếu mã SHA-256 trước khi dùng.
stage1() {
  "$PY" -B -c "import sys; sys.path.insert(0,'04_MaNguon_Code/teacher_aligned'); from pathlib import Path; \
from backbone import download_weight, STAGE1_VITL; download_weight(Path('$CACHE'), STAGE1_VITL)"
  echo "$STAGE1_SHA  $CACHE/blip2_pretrained_vitL.pth" | sha256sum -c -
}
# Kiểm tra trường được chỉ định trong tệp JSON có đúng là giá trị logic true hay không.
is_true() { "$PY" -B -c "import json,sys; assert json.load(open(sys.argv[1]))[sys.argv[2]] is True, sys.argv" "$1" "$2"; }
case "$phase" in
  preflight)
    "$PY" 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    [[ "$run" == r26 ]] && stage1
    "$PY" -B $T "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --output "r2526_runs/_preflight_$run" --preflight-only
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv || true
    ;;
  smoke)
    "$PY" 04_MaNguon_Code/experiment_v4/vast/workflow.py parity
    [[ "$run" == r26 ]] && stage1
    rm -rf "r2526_runs/_smoke_$run"
    "$PY" -B $T "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --epochs 1 --max-steps 2 --generation-validation-limit 4 --output "r2526_runs/_smoke_$run"
    "$PY" -B -c "import json,sys,hashlib; r=json.load(open(sys.argv[1])); assert r['data_sha256']==hashlib.sha256(open(sys.argv[2],'rb').read()).hexdigest()" "r2526_runs/_smoke_$run/run.json" "$DATA"
    if [[ "$run" == r26 ]]; then
      cfg=$(find "r2526_runs/_smoke_$run" -name qformer_lora_config.json | head -1)
      test -n "$cfg" && is_true "$cfg" text_input
      "$PY" -B -c "import json,sys; m=json.load(open(sys.argv[1]))['weights_manifest']; \
assert m['qformer_text_input'] is True and m['stage1_text_path_file_sha256']=='$STAGE1_SHA', m" "r2526_runs/_smoke_$run/run.json"
    fi
    echo "smoke $run passed"
    ;;
  train)
    "$PY" 04_MaNguon_Code/experiment_v4/vast/workflow.py parity
    [[ "$run" == r26 ]] && stage1
    if [[ -f "$out/complete.json" ]]; then echo "skip (complete)"; exit 0; fi
    resume=(); [[ -f "$out/run.json" ]] && resume=(--resume)
    "$PY" -B $T "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --output "$out" "${resume[@]}"
    ;;
  select)
    test -f "$out/complete.json"
    "$PY" -B 04_MaNguon_Code/experiment_v4/vast/select_v3.py "$out" "$DATA"
    ;;
  blank)  # Giữ một checkpoint và kích thước ảnh để chỉ thay đổi nội dung thị giác.
    test -f "$out/complete.json" && test -f "$out/best_v3/adapter_model.safetensors"
    [[ "$run" == r26 ]] && is_true "$out/best_v3/qformer_lora_config.json" text_input
    mkdir -p r2526_runs/blank
    for cond in original blank; do
      o="r2526_runs/blank/${run}_seed42_${cond}.json"
      if [[ -f "$o" ]]; then echo "skip $cond (done)"; continue; fi
      for f in "${o%.json}.run.json" "${o%.json}.phases.jsonl"; do [[ -e "$f" ]] && mv "$f" "$f.aborted-$(date +%s)"; done
      "$PY" 04_MaNguon_Code/teacher_aligned/predict.py --data "$DATA" --split validation --max-input 384 \
        --max-new-tokens 192 --warmup 0 --adapter "$out/best_v3" --symbol-map t5-tags-v1 \
        --image-condition "$cond" --output "$o"
    done
    ;;
  pack)
    [[ -f r2526_manifest.sha256 ]] || sha256sum gpu_smoke_manifest.json chain_*.sh 04_MaNguon_Code/experiment_v4/vast/*.sh 04_MaNguon_Code/teacher_aligned/*.py "$DATA" > r2526_manifest.sha256
    tar -czf r2526_results.tar.gz --exclude='*/recovery' --exclude='r2526_runs/_preflight_*' r2526_runs smoke_runs environment_reports r2526_manifest.sha256 gpu_smoke_manifest.json
    sha256sum r2526_results.tar.gz | tee r2526_results.tar.gz.sha256
    ;;
  *) echo 'Choose preflight, smoke, train, select, blank or pack'; exit 2 ;;
esac
