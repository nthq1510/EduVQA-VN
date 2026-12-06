#!/usr/bin/env bash
# Dùng chung bước chuẩn bị và đối chiếu trên RTX 4090 để chạy hai nhánh dùng dữ liệu bổ sung.
# Thu checkpoint và dự đoán ảnh trắng vào gói kết quả.
set -uo pipefail
cd "$(dirname "$0")"
V=04_MaNguon_Code/experiment_v4/vast
R=$V/run_r25r26.sh
# Ghi tên bước và thời điểm UTC ra màn hình lẫn tệp trạng thái.
step() { echo "##### $1 $(date -u +%FT%TZ)" | tee -a chain.status; }
# Chạy lệnh của bước, đóng gói kết quả hiện có và dừng chuỗi nếu lệnh lỗi.
run() { step "$1"; shift; "$@" || { step "FAILED"; bash $R all pack; exit 1; }; }
run setup-gpu      bash $V/setup_remote.sh gpu
run setup-lavis    bash $V/setup_remote.sh lavis
run reference      bash $V/run_diag.sh reference
run parity         bash $V/run_diag.sh parity
run preflight-r25  bash $R r25 preflight
run preflight-r26  bash $R r26 preflight
run smoke-r25      bash $R r25 smoke
run smoke-r26      bash $R r26 smoke
step train-both
bash $R r25 train > train_r25.log 2>&1 & p25=$!
bash $R r26 train > train_r26.log 2>&1 & p26=$!
wait $p25; s25=$?; wait $p26; s26=$?
step "train-r25 exit=$s25 train-r26 exit=$s26"
for r in r25 r26; do
  s=$([[ $r == r25 ]] && echo $s25 || echo $s26)
  [[ $s -eq 0 ]] || continue
  step select-$r; bash $R $r select > select_$r.log 2>&1 || { step "select-$r FAILED"; continue; }
  step blank-$r; bash $R $r blank > blank_$r.log 2>&1 || step "blank-$r FAILED"
done
step pack; bash $R all pack
step finished
