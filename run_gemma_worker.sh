#!/bin/bash
#SBATCH --job-name=gemma_worker
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --partition=h100-prod
#SBATCH --reservation=inference_only
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/home/bsong/data/kimi2.6/logs/gemma_worker_%A_%a.out
#SBATCH --error=/mnt/home/bsong/data/kimi2.6/logs/gemma_worker_%A_%a.err

# Per-node Gemma worker: start vLLM, wait for ready, run inference on shard, shut down.
#
# Expected env vars (set via --export in submit_gemma_multinode.sh):
#   SHARD_DIR    — directory containing shard files
#   OUTPUT_DIR   — directory where result JSONLs are written
#   INPUT_MODE   — "s3_list" (shard is a list of S3 paths) or "local_jsonl"
#   SHARD_SUFFIX — ".txt" for s3_list, ".jsonl" for local_jsonl
#   WORKERS      — concurrent threads per node (default: 32)
#   SCALE        — ffmpeg rescale: 480p or 720p (default: 480p)
#   FPS          — frames per second to extract (default: 1.0)
#   MAX_FRAMES   — max frames per video (default: 8)
#   MAX_TOKENS   — max output tokens (default: 256)
#   VLLM_MODEL   — model name (default: google/gemma-4-31b-it)
#   TP_SIZE      — tensor parallel size (default: 8)
#   EMBED_PORT   — port for vLLM embed server in phase 2 (default: 8001)

set -euo pipefail

WORKERS="${WORKERS:-32}"
SCALE="${SCALE:-480p}"
FPS="${FPS:-2.0}"
MAX_FRAMES="${MAX_FRAMES:-8}"
MAX_TOKENS="${MAX_TOKENS:-256}"
VLLM_MODEL="${VLLM_MODEL:-google/gemma-4-31b-it}"
TP_SIZE="${TP_SIZE:-8}"
PORT="${PORT:-8000}"
INPUT_MODE="${INPUT_MODE:-local_jsonl}"
SHARD_SUFFIX="${SHARD_SUFFIX:-.jsonl}"
MODE="${MODE:-both}"  # caption | embed | both

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
SHARD_FILE="${SHARD_DIR}/$(printf 'shard_%04d%s' "${TASK_ID}" "${SHARD_SUFFIX}")"
OUTPUT_FILE="${OUTPUT_DIR}/$(printf 'result_%04d.jsonl' "${TASK_ID}")"

# Temp files cleaned up on exit
MERGED_JSONL=""
EMBED_INPUT=""
cleanup() {
    [ -n "${MERGED_JSONL}" ] && rm -f "${MERGED_JSONL}"
    [ -n "${EMBED_INPUT}"  ] && rm -f "${EMBED_INPUT}"
    kill "${VLLM_PID:-}" 2>/dev/null || true
    wait "${VLLM_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

mkdir -p "${OUTPUT_DIR}"
mkdir -p /mnt/home/bsong/data/kimi2.6/logs

echo "============================================================"
echo "  Gemma worker node"
echo "  Job:        ${SLURM_JOB_ID}, array task: ${TASK_ID}"
echo "  Host:       $(hostname)"
echo "  Shard:      ${SHARD_FILE}"
echo "  Input mode: ${INPUT_MODE}"
echo "  Output:     ${OUTPUT_FILE}"
echo "  Model:      ${VLLM_MODEL}"
echo "  TP size:    ${TP_SIZE}"
echo "  Workers:    ${WORKERS}"
echo "  Mode:       ${MODE}"
echo "============================================================"

# ---------------------------------------------------------------------------
# Redirect Triton/inductor caches to local disk to avoid NFS stale file handle errors.
# Delete any leftover dirs from a previous run with the same job/task IDs.
# ---------------------------------------------------------------------------
TRITON_CACHE_DIR="/tmp/triton_cache_${SLURM_JOB_ID}_${TASK_ID}"
TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cache_${SLURM_JOB_ID}_${TASK_ID}"
FLASHINFER_CACHE_DIR="/tmp/flashinfer_cache_${SLURM_JOB_ID}_${TASK_ID}"
rm -rf "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${FLASHINFER_CACHE_DIR}"
export TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR FLASHINFER_CACHE_DIR

# Force transformers to use only the local HF cache; prevents confusion when
# an NFS hiccup makes a blob temporarily unreadable.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Give vLLM enough time for a cold-start compilation (no cached kernels).
export VLLM_ENGINE_READY_TIMEOUT_S=1800

# ---------------------------------------------------------------------------
# Helper: wait for vLLM /health to respond, checking VLLM_PID for liveness
# ---------------------------------------------------------------------------
wait_for_vllm() {
    local label="${1}" timeout="${VLLM_ENGINE_READY_TIMEOUT_S}"
    local iters=$(( timeout / 10 ))
    echo "[${label}] Waiting for server to be ready (up to ${timeout}s) ..."
    for i in $(seq 1 "${iters}"); do
        if curl -sf "http://localhost:${PORT}/health" > /dev/null 2>&1; then
            echo "[${label}] Server ready after $((i * 10))s"
            return 0
        fi
        if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            echo "[ERROR] vLLM process died during ${label} startup" >&2
            return 1
        fi
        sleep 10
    done
    echo "[ERROR] vLLM did not become healthy within ${timeout}s (${label})" >&2
    return 1
}

# ---------------------------------------------------------------------------
# Phase 1: Captioning (caption | both)
# ---------------------------------------------------------------------------
if [[ "${MODE}" == "caption" || "${MODE}" == "both" ]]; then

if [ ! -f "${SHARD_FILE}" ]; then
    echo "[ERROR] Shard file not found: ${SHARD_FILE}" >&2
    exit 1
fi

# If INPUT_MODE=s3_list: download each S3 JSONL and merge into a local file
if [ "${INPUT_MODE}" = "s3_list" ]; then
    S3_COUNT=$(wc -l < "${SHARD_FILE}")
    echo "[s3] Downloading ${S3_COUNT} JSONL files from S3 ..."

    S3_DOWNLOAD_PARALLEL="${S3_DOWNLOAD_PARALLEL:-32}"
    DOWNLOAD_TMPDIR=$(mktemp -d /tmp/gemma_s3_XXXXXX)
    MERGED_JSONL=$(mktemp /tmp/gemma_merged_XXXXXX.jsonl)

    T_DOWNLOAD=$SECONDS
    # Download all files in parallel; each goes to a numbered temp file so
    # we can cat them in order and maintain a consistent merged JSONL.
    nl -ba -nrz -w6 "${SHARD_FILE}" \
        | xargs -P "${S3_DOWNLOAD_PARALLEL}" -I{} bash -c '
            line="{}"; idx="${line:0:6}"; s3_path="${line:7}"
            s3_path="$(echo "${s3_path}" | tr -d "\r")"
            [ -z "${s3_path}" ] && exit 0
            outfile="'"${DOWNLOAD_TMPDIR}"'/${idx}.jsonl"
            if aws s3 cp "${s3_path}" - 2>/dev/null | tr -d "\r" > "${outfile}"; then
                echo "${outfile}"
            else
                echo "[s3] WARN: failed to download ${s3_path}" >&2
                exit 1
            fi
        ' 2>/dev/null || true

    # Concatenate in order, appending a newline after each file
    DOWNLOADED=0; FAILED=0
    for f in $(ls "${DOWNLOAD_TMPDIR}"/*.jsonl 2>/dev/null | sort); do
        cat "${f}" >> "${MERGED_JSONL}"
        echo >> "${MERGED_JSONL}"
        DOWNLOADED=$(( DOWNLOADED + 1 ))
    done
    FAILED=$(( S3_COUNT - DOWNLOADED ))
    rm -rf "${DOWNLOAD_TMPDIR}"

    TOTAL_RECORDS=$(wc -l < "${MERGED_JSONL}")
    echo "[s3] Downloaded ${DOWNLOADED}/${S3_COUNT} files (${FAILED} failed), ${TOTAL_RECORDS} records total. ($(( SECONDS - T_DOWNLOAD ))s)"
    INPUT_JSONL="${MERGED_JSONL}"
else
    INPUT_JSONL="${SHARD_FILE}"
fi

# ---------------------------------------------------------------------------
# Stagger startup across array tasks to reduce simultaneous NFS load
# ---------------------------------------------------------------------------
STAGGER=$(( (TASK_ID % 8) * 10 ))
if [ "${STAGGER}" -gt 0 ]; then
    echo "[init] Staggering startup by ${STAGGER}s (task ${TASK_ID})"
    sleep "${STAGGER}"
fi

# ---------------------------------------------------------------------------
# Start vLLM in background
# ---------------------------------------------------------------------------

# Resolve chat template from HF cache (stored as chat_template.jinja for Gemma 4)
HF_CACHE="${HF_HOME:-${HOME}/.cache/huggingface}/hub"
MODEL_CACHE_DIR=$(echo "${VLLM_MODEL}" | sed 's|/|--|g')
SNAP=$(ls "${HF_CACHE}/models--${MODEL_CACHE_DIR}/snapshots/" 2>/dev/null | head -1)
CHAT_TEMPLATE="${HF_CACHE}/models--${MODEL_CACHE_DIR}/snapshots/${SNAP}/chat_template.jinja"
CHAT_TEMPLATE_ARG=""
if [ -f "${CHAT_TEMPLATE}" ]; then
    echo "[vllm] Using chat template: ${CHAT_TEMPLATE}"
    CHAT_TEMPLATE_ARG="--chat-template ${CHAT_TEMPLATE}"
fi

echo "[vllm] Starting ${VLLM_MODEL} on $(hostname):${PORT} ..."
vllm serve "${VLLM_MODEL}" \
    --tensor-parallel-size "${TP_SIZE}" \
    --dtype bfloat16 \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --max-num-seqs 64 \
    --compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}' \
    ${CHAT_TEMPLATE_ARG} \
    &
VLLM_PID=$!

wait_for_vllm "vllm"

# ---------------------------------------------------------------------------
# Run inference
# ---------------------------------------------------------------------------
RECORD_COUNT=$(wc -l < "${INPUT_JSONL}")
echo "[inference] Starting on shard ${TASK_ID} (${RECORD_COUNT} records) ..."

python /mnt/home/bsong/data/kimi2.6/call_gemma_batch.py \
    --input      "${INPUT_JSONL}" \
    --output     "${OUTPUT_FILE}" \
    --endpoint   "http://localhost:${PORT}/v1" \
    --workers    "${WORKERS}" \
    --scale      "${SCALE}" \
    --fps        "${FPS}" \
    --max-frames "${MAX_FRAMES}" \
    --max-tokens "${MAX_TOKENS}"

echo "[inference] Shard ${TASK_ID} complete -> ${OUTPUT_FILE}"

fi  # end Phase 1

# ---------------------------------------------------------------------------
# Phase 2: Gemma embeddings of generated captions (embed | both)
# ---------------------------------------------------------------------------
if [[ "${MODE}" == "embed" || "${MODE}" == "both" ]]; then

EMBEDDING_FILE="${OUTPUT_DIR}/$(printf 'embed_manifest_%04d.jsonl' "${TASK_ID}")"

if [[ "${MODE}" == "embed" ]]; then
    # Merge all result files assigned to this node into one temp input
    EMBED_SHARD_FILE="${SHARD_DIR}/$(printf 'embed_shard_%04d.txt' "${TASK_ID}")"
    if [ ! -f "${EMBED_SHARD_FILE}" ]; then
        echo "[ERROR] Embed shard file not found: ${EMBED_SHARD_FILE}" >&2
        exit 1
    fi
    EMBED_INPUT=$(mktemp /tmp/gemma_embed_input_XXXXXX.jsonl)
    FILE_COUNT=0
    while IFS= read -r result_file; do
        if [ -f "${result_file}" ]; then
            cat "${result_file}" >> "${EMBED_INPUT}"
            FILE_COUNT=$(( FILE_COUNT + 1 ))
        else
            echo "[WARN] result file not found, skipping: ${result_file}" >&2
        fi
    done < "${EMBED_SHARD_FILE}"
    echo "[embedding] Merged ${FILE_COUNT} result files ($(wc -l < "${EMBED_INPUT}") records)"
else
    # both mode: single result file from this node's caption phase
    if [ ! -f "${OUTPUT_FILE}" ]; then
        echo "[ERROR] Caption file not found for embedding: ${OUTPUT_FILE}" >&2
        exit 1
    fi
    EMBED_INPUT="${OUTPUT_FILE}"
fi

# Kill generation vLLM server if still running (both mode); no-op in embed mode
echo "[embedding] Stopping generation server ..."
kill "${VLLM_PID:-}" 2>/dev/null || true
wait "${VLLM_PID:-}" 2>/dev/null || true
VLLM_PID=""

PYTHON_EMBED="/mnt/home/bsong/miniconda3/envs/itp_multiview/bin/python"
echo "[embedding] Running transformers-based embedding (batch_size=${EMBED_BATCH_SIZE:-16}) ..."
"${PYTHON_EMBED}" /mnt/home/bsong/data/kimi2.6/embed_gemma_output.py \
    --input       "${EMBED_INPUT}" \
    --output      "${EMBEDDING_FILE}" \
    --model       "${VLLM_MODEL}" \
    --batch-size     "${EMBED_BATCH_SIZE:-16}" \
    --upload-workers "${UPLOAD_WORKERS:-16}" \
    ${EMBED_FILE_SUFFIX:+--file-suffix "${EMBED_FILE_SUFFIX}"}

echo "[embedding] Shard ${TASK_ID} complete -> manifest: ${EMBEDDING_FILE}"
echo "[embedding] S3: s3://metadata/500k_splitting/gamma_embeddings/"

fi  # end Phase 2
