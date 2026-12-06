#!/usr/bin/env bash
# Điều phối các pha kiểm tra và học trên RTX 4090 từ gói dữ kiện thị giác. Thu lại kết quả kể cả khi một pha lỗi.
set -uo pipefail
cd "$(dirname "$0")"
V=04_MaNguon_Code/experiment_v4/vast
# Ghi tên bước và thời điểm UTC ra màn hình lẫn tệp trạng thái.
step() { echo "##### $1 $(date -u +%FT%TZ)" | tee -a chain.status; }
# Chạy lệnh của bước, đóng gói kết quả hiện có và dừng chuỗi nếu lệnh lỗi.
run() { step "$1"; shift; "$@" || { step "FAILED"; bash $V/run_r22.sh pack; exit 1; }; }
run setup-gpu   bash $V/setup_remote.sh gpu
run setup-lavis bash $V/setup_remote.sh lavis
run reference   bash $V/run_diag.sh reference
run parity      bash $V/run_diag.sh parity
run preflight   bash $V/run_r22.sh preflight
run smoke       bash $V/run_r22.sh smoke
run train       bash $V/run_r22.sh train
run pack        bash $V/run_r22.sh pack
step finished
