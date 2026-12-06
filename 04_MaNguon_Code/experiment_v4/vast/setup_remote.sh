#!/usr/bin/env bash
# Đọc cấu hình đã khóa để cài môi trường GPU hoặc LAVIS và ghi phiên bản thư viện sau khi kiểm tra.
set -euo pipefail
cd "$(dirname "$0")/../../.."
profile="${1:?Usage: bash 04_MaNguon_Code/experiment_v4/vast/setup_remote.sh gpu-or-lavis}"
case "$profile" in
  gpu) python_command=python3.10 ; environment=.venv-gpu ;;
  lavis) python_command=python3.10 ; environment=.venv-lavis ;;
  *) printf '%s\n' 'Choose gpu or lavis'; exit 2 ;;
esac
mkdir -p environment_reports
exec > >(tee -a "environment_reports/setup-$profile.log") 2>&1
# Kiểm bằng chứng CPU trước để tránh tải thư viện CUDA nếu thiếu điều kiện đối chiếu.
"$python_command" 04_MaNguon_Code/experiment_v4/vast/workflow.py cpu
"$python_command" --version
nvidia-smi
if [[ ! -x "$environment/bin/python" ]]; then
  "$python_command" -m venv "$environment"
fi
python_bin="$PWD/$environment/bin/python"
"$python_bin" -m pip install --upgrade 'pip==24.3.1' 'setuptools==75.6.0' 'wheel==0.45.1'
"$python_bin" -m pip install 'torch==2.5.1' 'torchvision==0.20.1' --index-url https://download.pytorch.org/whl/cu124
"$python_bin" -m pip install -r "04_MaNguon_Code/experiment_v4/vast/lock-$profile.txt"
"$python_bin" -m pip check
mkdir -p environment_reports
"$python_bin" -m pip freeze > "environment_reports/pip-freeze-$profile.txt"
"$python_bin" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; assert torch.cuda.is_bf16_supported(), "BF16 profile unsupported"; print(torch.cuda.get_device_name(0))'
