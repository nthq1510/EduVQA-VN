#!/usr/bin/env bash
# Chạy pha kiểm tra đã chọn trên máy GPU từ dữ liệu mẫu và ghi kết quả kiểm tra cấu hình hoặc học thử.
set -euo pipefail
cd "$(dirname "$0")/../../.."
phase="${1:?Usage: run_remote.sh preflight-or-reference-or-parity-or-smoke}"
mkdir -p smoke_runs
exec > >(tee -a "smoke_runs/$phase.log") 2>&1
case "$phase" in
  preflight)
    .venv-gpu/bin/python 04_MaNguon_Code/teacher_aligned/preflight.py
    .venv-gpu/bin/python 04_MaNguon_Code/experiment_v4/gpu_smoke.py --data smoke_data/scienceqa.json --output smoke_runs/preflight-scienceqa --max-input 768 --max-target 768 --preflight-only
    .venv-gpu/bin/python 04_MaNguon_Code/experiment_v4/gpu_smoke.py --data smoke_data/eduvqa.json --output smoke_runs/preflight-eduvqa --preflight-only
    ;;
  reference)
    .venv-lavis/bin/python 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
    .venv-lavis/bin/python 04_MaNguon_Code/teacher_aligned/validate_backbone.py export-lavis --image "$(cat smoke_data/parity_image.txt)" --prompt-file smoke_data/parity_prompt.txt --reference smoke_runs/lavis_reference.pt
    ;;
  parity)
    .venv-gpu/bin/python 04_MaNguon_Code/teacher_aligned/validate_backbone.py check --image "$(cat smoke_data/parity_image.txt)" --prompt-file smoke_data/parity_prompt.txt --reference smoke_runs/lavis_reference.pt --report smoke_runs/parity.json
    ;;
  smoke)
    .venv-gpu/bin/python 04_MaNguon_Code/experiment_v4/vast/workflow.py parity
    .venv-gpu/bin/python 04_MaNguon_Code/experiment_v4/gpu_smoke.py --data smoke_data/scienceqa.json --output smoke_runs/scienceqa --max-input 768 --max-target 768
    .venv-gpu/bin/python 04_MaNguon_Code/experiment_v4/gpu_smoke.py --data smoke_data/eduvqa.json --output smoke_runs/eduvqa --adapter-init smoke_runs/scienceqa/adapter
    ;;
  *) printf '%s\n' 'Choose preflight, reference, parity, or smoke'; exit 2 ;;
esac
