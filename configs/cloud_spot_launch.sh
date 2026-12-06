#!/usr/bin/env bash
set -euo pipefail

# Cloud GPU Spot Instance Provisioning Script (RunPod / Lambda / Vast.ai / AWS Spot)
# Budget target: 1-2x H100 80GB or 4x A100 80GB (~$400-$1,200 full sprint)

echo "=== [1/4] Verifying GPU & CUDA environment ==="
nvidia-smi

echo "=== [2/4] Downloading pinned HuggingFace teacher/backbone checkpoints ==="
python3 - <<'EOF'
from vesuvius_flywheel.io.hf_hub import download_pinned_weight
for repo, fname in [
    ("scrollprize/dinovol_v2_ps8_with_paris4_352500", "dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt"),
    ("scrollprize/stos", "stos-25.57m-linear-fs4.pt"),
    ("scrollprize/ink_9um", "hybrid_3d2d-seed42/step-075000.pth"),
    ("scrollprize/ink_9um", "hybrid_3d2d-seed43/step-075000.pth"),
    ("scrollprize/hecate", "hecate_9.6um.pth"),
]:
    p = download_pinned_weight(repo, fname, cache_dir="./checkpoints")
    print("Verified:", repo, fname, "->", p)
EOF

echo "=== [3/4] Running Compliance Firewall & Benchmark Verification ==="
vesuvius-flywheel verify-compliance --out ./runs/compliance_provenance.json
vesuvius-flywheel bench-progress --out ./runs/progress_benchmarks.json

echo "=== [4/4] Running First Letters & Grand Prize Quantitative Triage ==="
vesuvius-flywheel triage-first-letters --out ./runs/first_letters_triage.json
vesuvius-flywheel select-grand-prize --out ./runs/grand_prize_targets.json
vesuvius-flywheel plan-paris4-title --out ./runs/paris4_title_plan.json
