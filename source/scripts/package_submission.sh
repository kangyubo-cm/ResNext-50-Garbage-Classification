#!/usr/bin/env bash
# 生成作业 2 的源代码提交包：dist/源代码+组号04.zip
#
# 包内只包含：源代码、README、requirements、运行说明（docs/昇腾运行说明.md）。
# 不包含：数据集大文件、checkpoint、__pycache__、runs/ 训练输出、报告的中间表格/图片。
#
# Usage:
#     bash scripts/package_submission.sh
#     bash scripts/package_submission.sh 04      # 可选，组号固定为 04
set -euo pipefail

# 本组为第 4 组，提交文件名中的组号一律用 04。
GROUP="04"
if [[ $# -ge 1 && "$1" != "04" && "$1" != "组号04" ]]; then
  echo "warning: 本组组号固定为 04，忽略传入的 '$1'" >&2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/dist"
NAME="源代码+组号${GROUP}.zip"

cd "$ROOT"
mkdir -p "$OUT"
rm -f "$OUT/$NAME"

# 删除占位文件名（如 源代码+组号XX.zip），避免误提交。
find "$OUT" -maxdepth 1 -type f -name '源代码+组号*.zip' ! -name "$NAME" -print -delete

# 临时排除本地缓存；打包清单显式列出，不递归整个目录。
find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true

zip -r "$OUT/$NAME" \
  README.md \
  requirements.txt requirements-cpu.txt \
  train.py evaluate.py smoke_test.py export_arch.py \
  src/data.py src/engine.py src/model.py src/utils.py src/visualize.py \
  src/__init__.py \
  scripts/check_requirements.py scripts/draw_report_figures.py \
  scripts/package_submission.sh \
  docs/昇腾运行说明.md \
  -x "*/__pycache__/*" "*.pyc" >/dev/null

echo "created: $OUT/$NAME"
unzip -l "$OUT/$NAME" | tail -5
