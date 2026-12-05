# --- BTP Major Project (Resampling-XAI Audit) ---
# Add this single line to your ~/.zshrc:
#   source "/Users/anaghbajpai/projects/btech-major-project/btp_commands.zsh"

export BTP_DIR="/Users/anaghbajpai/projects/btech-major-project"

# Run any experiment:
#   run-btp <dev|one_hour|final> <apachejit|jira|mlcq> <xgboost|lightgbm|ft_transformer> [extra args, e.g. --fresh]
run-btp() {
    local cfg="${1:-dev}"
    local ds="${2:-apachejit}"
    local mdl="${3:-xgboost}"
    shift 3 2>/dev/null || true
    (cd "$BTP_DIR" && OMP_NUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -u run_experiment.py --config "configs/${cfg}.yaml" --dataset "$ds" --model "$mdl" "$@")
}

# Run all 3 datasets sequentially for one model:
#   run-btp-all <dev|one_hour|final> <xgboost|lightgbm|ft_transformer> [extra args]
run-btp-all() {
    local cfg="${1:-dev}"
    local mdl="${2:-xgboost}"
    shift 2 2>/dev/null || true
    for ds in apachejit jira mlcq; do
        echo ">>> Running $cfg | $ds | $mdl"
        run-btp "$cfg" "$ds" "$mdl" "$@"
    done
}

# Run all 3 datasets IN PARALLEL for one model (great for FT-Transformer on M-series Mac; logs to results/<cfg>/logs/):
#   run-btp-parallel <dev|one_hour|final> <xgboost|lightgbm|ft_transformer> [extra args]
run-btp-parallel() {
    local cfg="${1:-final}"
    local mdl="${2:-ft_transformer}"
    shift 2 2>/dev/null || true
    local log_dir="$BTP_DIR/results/${cfg}/logs"
    mkdir -p "$log_dir"
    local pids=()
    for ds in apachejit jira mlcq; do
        local log_file="$log_dir/${ds}_${mdl}.log"
        echo ">>> Launching in background: $cfg | $ds | $mdl  (log: $log_file)"
        run-btp "$cfg" "$ds" "$mdl" "$@" > "$log_file" 2>&1 &
        pids+=($!)
    done
    echo ">>> Waiting for ${#pids[@]} jobs (tail -f $log_dir/*.log to watch)..."
    local failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if [[ $failed -eq 0 ]]; then
        echo ">>> All parallel jobs finished cleanly for $cfg | $mdl."
    else
        echo ">>> One or more parallel jobs failed — inspect $log_dir/*.log."
        return 1
    fi
}

# Run ALL 3 models x ALL 3 datasets:
#   run-btp-full <dev|one_hour|final> [extra args, e.g. --fresh]
run-btp-full() {
    local cfg="${1:-one_hour}"
    shift 1 2>/dev/null || true
    for mdl in xgboost lightgbm ft_transformer; do
        run-btp-all "$cfg" "$mdl" "$@"
    done
}

# Stats & plots (defaults to BOTH norm_gap_empirical and norm_gap_mean side by side):
#   btp-stats <dev|one_hour|final> [optional single metric]
btp-stats() {
    local folder="${1:-final}"
    local metric="${2:-}"
    if [[ -n "$metric" ]]; then
        (cd "$BTP_DIR" && OMP_NUM_THREADS=1 .venv/bin/python run_stats.py --results-dir "results/${folder}" --metric "$metric")
    else
        (cd "$BTP_DIR" && OMP_NUM_THREADS=1 .venv/bin/python run_stats.py --results-dir "results/${folder}")
    fi
}

alias btp-cd='cd "$BTP_DIR"'
alias btp-test='(cd "$BTP_DIR" && OMP_NUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m pytest -v tests/test_pipeline.py)'
alias btp-pilot='(cd "$BTP_DIR" && OMP_NUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -u run_pilot.py --config configs/dev.yaml)'
alias btp-dash='(cd "$BTP_DIR" && .venv/bin/streamlit run app/dashboard.py)'
alias btp-smoke='(cd "$BTP_DIR" && OMP_NUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python run_experiment.py --config configs/dev.yaml --smoke-test)'
