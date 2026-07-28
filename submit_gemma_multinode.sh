#!/bin/bash
# Launch distributed Gemma inference across multiple GPU nodes.
#
# Each node gets its own vLLM server (TP=8) and processes an equal shard of
# the input.  Results land in OUTPUT_DIR/result_NNNN.jsonl — one file per node.
# Runs are resumable: records already in a result file are skipped.
#
# INPUT can be either:
#   (a) A .txt file of S3 paths — one s3://... path per line, each pointing to
#       a video_analysis_final.jsonl.  Worker downloads and merges them on the node.
#       Generate with: bash list_s3_video_analysis.sh
#   (b) A local .jsonl file — each line is a video record with a video_path field.
#       Worker uses it directly.
#
# Usage:
#   bash submit_gemma_multinode.sh <input> <output_dir> [num_nodes] [workers_per_node] [mode]
#
#   mode: both (default) | caption | embed
#     both    — run captioning then embedding on each node
#     caption — run captioning only; produces result_NNNN.jsonl
#     embed   — run embedding only on existing result_NNNN.jsonl files in output_dir;
#               <input> is still required for shard counting but not re-read by workers
#
# Examples:
#   # Caption + embed across 8 nodes
#   bash submit_gemma_multinode.sh s3_paths.txt /mnt/data/bsong/gemma_out 8 32 both
#
#   # Caption only
#   bash submit_gemma_multinode.sh s3_paths.txt /mnt/data/bsong/gemma_out 8 32 caption
#
#   # Embed only (result_*.jsonl already exist in output_dir)
#   bash submit_gemma_multinode.sh /dev/null /mnt/data/bsong/gemma_out 1 32 embed
#
# Overridable env vars:
#   SCALE, FPS, MAX_FRAMES, MAX_TOKENS, VLLM_MODEL, TP_SIZE, RESERVATION, PARTITION, TIME_LIMIT, EMBED_BATCH_SIZE

set -euo pipefail

INPUT="${1:?Usage: $0 <input> <output_dir> [num_nodes] [workers_per_node] [mode]}"
OUTPUT_DIR="${2:?Usage: $0 <input> <output_dir> [num_nodes] [workers_per_node] [mode]}"
NUM_NODES="${3:-4}"
WORKERS="${4:-32}"
MODE="${5:-both}"  # caption | embed | both

if [[ "${MODE}" != "caption" && "${MODE}" != "embed" && "${MODE}" != "both" ]]; then
    echo "ERROR: mode must be 'caption', 'embed', or 'both' (got: '${MODE}')" >&2
    exit 1
fi

SCALE="${SCALE:-480p}"
FPS="${FPS:-2.0}"
MAX_FRAMES="${MAX_FRAMES:-16}"
MAX_TOKENS="${MAX_TOKENS:-512}"
VLLM_MODEL="${VLLM_MODEL:-google/gemma-4-31b-it}"
TP_SIZE="${TP_SIZE:-8}"
RESERVATION="${RESERVATION:-bowen_10k_test}"
PARTITION="${PARTITION:-h100-prod}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"

SHARD_DIR="${OUTPUT_DIR}/shards"
mkdir -p "${SHARD_DIR}" "${OUTPUT_DIR}"
mkdir -p /mnt/home/bsong/data/kimi2.6/logs

# ---------------------------------------------------------------------------
# Detect input mode: S3 path list vs local JSONL
# ---------------------------------------------------------------------------
if [[ "${MODE}" != "embed" ]]; then
    FIRST_LINE=$(head -n1 "${INPUT}")
    if [[ "${FIRST_LINE}" == s3://* ]]; then
        INPUT_MODE="s3_list"
        SHARD_SUFFIX=".txt"
        echo "Input mode:   S3 path list"
    else
        INPUT_MODE="local_jsonl"
        SHARD_SUFFIX=".jsonl"
        echo "Input mode:   local JSONL"
    fi
else
    INPUT_MODE="local_jsonl"
    SHARD_SUFFIX=".jsonl"
fi

# ---------------------------------------------------------------------------
# Split input into shards (caption/both), or shard result file list (embed)
# ---------------------------------------------------------------------------
if [[ "${MODE}" == "embed" ]]; then
    mapfile -t RESULT_FILES < <(ls "${OUTPUT_DIR}"/result_*.jsonl 2>/dev/null | sort)
    TOTAL_FILES=${#RESULT_FILES[@]}
    if [ "${TOTAL_FILES}" -eq 0 ]; then
        echo "ERROR: no result_*.jsonl files found in ${OUTPUT_DIR}" >&2
        exit 1
    fi

    # Split the list of result file paths across NUM_NODES workers
    LINES_PER_SHARD=$(( (TOTAL_FILES + NUM_NODES - 1) / NUM_NODES ))
    rm -f "${SHARD_DIR}"/embed_shard_*
    printf '%s\n' "${RESULT_FILES[@]}" | split \
        --lines="${LINES_PER_SHARD}" \
        --numeric-suffixes=0 \
        --suffix-length=4 \
        --additional-suffix=".txt" \
        - "${SHARD_DIR}/embed_shard_"

    ACTUAL_SHARDS=$(ls "${SHARD_DIR}"/embed_shard_*.txt | wc -l)
    echo "Mode:         embed"
    echo "Output dir:   ${OUTPUT_DIR}"
    echo "Result files: ${TOTAL_FILES} across ${ACTUAL_SHARDS} nodes (~${LINES_PER_SHARD} files/node)"
    echo "Workers/node: ${WORKERS}"
else
    TOTAL=$(wc -l < "${INPUT}")
    LINES_PER_SHARD=$(( (TOTAL + NUM_NODES - 1) / NUM_NODES ))

    echo "Mode:         ${MODE}"
    echo "Input:        ${INPUT} (${TOTAL} lines)"
    echo "Output dir:   ${OUTPUT_DIR}"
    echo "Nodes:        ${NUM_NODES}"
    echo "Workers/node: ${WORKERS}"
    echo "Shard size:   ~${LINES_PER_SHARD} lines/node"
    echo "Splitting ..."

    rm -f "${SHARD_DIR}"/shard_*

    split \
        --lines="${LINES_PER_SHARD}" \
        --numeric-suffixes=0 \
        --suffix-length=4 \
        --additional-suffix="${SHARD_SUFFIX}" \
        "${INPUT}" \
        "${SHARD_DIR}/shard_"

    ACTUAL_SHARDS=$(ls "${SHARD_DIR}"/shard_* | wc -l)
    echo "Created ${ACTUAL_SHARDS} shards in ${SHARD_DIR}/"

    if [ "${ACTUAL_SHARDS}" -gt "${NUM_NODES}" ]; then
        echo "[WARN] More shards (${ACTUAL_SHARDS}) than nodes (${NUM_NODES}); extra shards won't run." >&2
    fi
fi

# ---------------------------------------------------------------------------
# Submit SLURM array job (one task per shard)
# ---------------------------------------------------------------------------
ARRAY_END=$(( ACTUAL_SHARDS - 1 ))

JOB_ID=$(sbatch \
    --array="0-${ARRAY_END}" \
    --partition="${PARTITION}" \
    --reservation="${RESERVATION}" \
    --time="${TIME_LIMIT}" \
    --export=ALL,\
SHARD_DIR="${SHARD_DIR}",\
OUTPUT_DIR="${OUTPUT_DIR}",\
INPUT_MODE="${INPUT_MODE}",\
SHARD_SUFFIX="${SHARD_SUFFIX}",\
WORKERS="${WORKERS}",\
SCALE="${SCALE}",\
FPS="${FPS}",\
MAX_FRAMES="${MAX_FRAMES}",\
MAX_TOKENS="${MAX_TOKENS}",\
VLLM_MODEL="${VLLM_MODEL}",\
TP_SIZE="${TP_SIZE}",\
MODE="${MODE}",\
EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-16}",\
EMBED_FILE_SUFFIX="${EMBED_FILE_SUFFIX:-}",\
UPLOAD_WORKERS="${UPLOAD_WORKERS:-16}" \
    /mnt/home/bsong/data/kimi2.6/run_gemma_worker.sh \
    | awk '{print $NF}')

echo ""
echo "Submitted job array ${JOB_ID} (tasks 0–${ARRAY_END})  [mode: ${MODE}]"
echo "Monitor:  squeue --me"
echo "Logs:     /mnt/home/bsong/data/kimi2.6/logs/gemma_worker_${JOB_ID}_*.out"
if [[ "${MODE}" == "caption" || "${MODE}" == "both" ]]; then
    echo "Captions:   ${OUTPUT_DIR}/result_*.jsonl"
    echo "  merge:    cat ${OUTPUT_DIR}/result_*.jsonl > ${OUTPUT_DIR}/merged.jsonl"
fi
if [[ "${MODE}" == "embed" || "${MODE}" == "both" ]]; then
    echo "Embeddings: s3://metadata/500k_splitting/gamma_embeddings/{title_id}/{video_name}.npy"
    echo "Manifest:   ${OUTPUT_DIR}/embed_manifest_*.jsonl  (video_path -> s3_embedding)"
    echo "  merge:    cat ${OUTPUT_DIR}/embed_manifest_*.jsonl > ${OUTPUT_DIR}/merged_embed_manifest.jsonl"
fi
