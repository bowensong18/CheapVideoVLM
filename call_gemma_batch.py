"""
Batch process videos from a JSONL file through Kimi K2.6.

Each JSONL record must have a `video_path` field (s3:// URI).
Supplementary metadata from the record is injected into the prompt template.
Results are appended to an output JSONL file so interrupted runs can resume.
"""

import argparse
import base64
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
# echo "http://$(hostname -I | awk '{print $1}'):8000/v1" > ~/data/kimi2.6/logs/gemma_current.endpoint
# vllm serve google/gemma-3-27b-it   --tensor-parallel-size 8   --dtype bfloat16
ENDPOINT_FILE = os.path.expanduser("~/data/kimi2.6/logs/gemma_current.endpoint")
PROMPT_TEMPLATE = os.path.expanduser("~/data/kimi2.6/gemma3/gemma_prompt_v2_medium.txt")
METADATA_PLACEHOLDER = "[INSERT METADATA HERE, e.g., Camera motion, Shot setting, Scene transition]"

SCALE_MAP = {
    "720p": "1280:720",
    "480p": "854:480",
    "360p": "640:360",
}

client: OpenAI | None = None  # initialised in main() after --endpoint is parsed


# ---------------------------------------------------------------------------
# Metadata formatting
# ---------------------------------------------------------------------------

def format_metadata(record: dict) -> str:
    parts = []

    cineclip = record.get("cineclip") or {}
    if cineclip:
        parts.append(f"Frame size: {cineclip.get('frame_size_label', 'N/A')}")
        parts.append(f"Shot type: {cineclip.get('shot_type_label', 'N/A')}")
        parts.append(f"Format: {cineclip.get('format_label', 'N/A')}")
        parts.append(f"Time of day: {cineclip.get('time_of_day_label', 'N/A')}")
        parts.append(f"Interior/Exterior: {cineclip.get('int_ext_label', 'N/A')}")
        parts.append(f"Location type: {cineclip.get('location_type_label', 'N/A')}")

    cam = record.get("camera_motion") or {}
    smoothed = (cam.get("classify_camera_motion") or {}).get("smoothed") or {}
    if smoothed:
        movements = smoothed.get("movement") or []
        if movements:
            parts.append(f"Camera motion: {', '.join(movements)}")
        if smoothed.get("scene_cut"):
            parts.append("Scene transition: true")
        if smoothed.get("jittering"):
            parts.append("Jittering: true")

    cotracker = record.get("cotracker") or {}
    motion_score = cotracker.get("motion_score")
    if motion_score is not None:
        parts.append(f"Motion score: {motion_score:.2f}")

    ocr = record.get("ocr") or {}
    if ocr.get("has_text"):
        texts = ocr.get("texts")
        if texts:
            parts.append(f"On-screen text detected: {texts}")

    return "\n".join(parts) if parts else "No supplementary metadata available."


def build_prompt(template: str, record: dict) -> str:
    metadata = format_metadata(record)
    return template.replace(METADATA_PLACEHOLDER, metadata)


# ---------------------------------------------------------------------------
# Video helpers
# ---------------------------------------------------------------------------

def download_s3(s3_path: str, local_path: str) -> None:
    subprocess.run(
        ["aws", "s3", "cp", s3_path, local_path],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def rescale_video(input_path: str, resolution: str) -> str:
    scale = SCALE_MAP[resolution]
    suffix = os.path.splitext(input_path)[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.close()
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", input_path,
            "-vf", f"scale={scale}:force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-an",
            tmp.name,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return tmp.name


def video_duration(video_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def extract_frames(video_path: str, fps: float, max_frames: int, tmpdir: str) -> list[str]:
    file_size = os.path.getsize(video_path) if os.path.exists(video_path) else 0
    if file_size == 0:
        raise RuntimeError(f"Downloaded video is empty (0 bytes): {video_path}")

    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vf", f"fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-q:v", "5",
            os.path.join(tmpdir, "frame_%06d.jpg"),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}) on {video_path} "
            f"(size={file_size}):\n{result.stderr.decode(errors='replace')[-1000:]}"
        )
    frames = sorted(glob.glob(os.path.join(tmpdir, "frame_*.jpg")))
    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(i * step)] for i in range(max_frames)]
    return frames


def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ---------------------------------------------------------------------------
# Kimi call
# ---------------------------------------------------------------------------

def call_kimi(video_path: str, prompt: str, fps: float, max_frames: int,
              scale: str | None, max_tokens: int) -> tuple[str, float]:
    """Returns (response_text, elapsed_seconds)."""
    tmpdir = tempfile.mkdtemp()
    tmp_scaled = None
    try:
        if scale:
            tmp_scaled = rescale_video(video_path, scale)
            video_path = tmp_scaled

        frames = extract_frames(video_path, fps, max_frames, tmpdir)
        if not frames:
            raise RuntimeError("No frames extracted from video")

        content = []
        for frame_path in frames:
            b64 = encode_image(frame_path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        content.append({"type": "text", "text": prompt})

        print(prompt[:100] + "..." if len(prompt) > 100 else prompt)

        messages = [{"role": "user", "content": content}]

        start = time.time()
        response = client.chat.completions.create(  # type: ignore[union-attr]
            model="google/gemma-4-31b-it",
            messages=messages,
            max_tokens=max_tokens,
        )
        elapsed = time.time() - start
        text = response.choices[0].message.content
        finish_reason = response.choices[0].finish_reason
        if text is None:
            raise RuntimeError(f"content=None from vllm (finish_reason={finish_reason!r}) — increase --max-tokens")
        print(f"  [{finish_reason}] {text[:120]}{'...' if len(text) > 120 else ''}")
        return text, elapsed

    finally:
        if tmp_scaled:
            os.unlink(tmp_scaled)
        for f in glob.glob(os.path.join(tmpdir, "frame_*.jpg")):
            os.unlink(f)
        os.rmdir(tmpdir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_done(output_path: str) -> set[str]:
    """Return set of video_path values already written to output."""
    done = set()
    if not os.path.exists(output_path):
        return done
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(rec.get("video_path", ""))
            except json.JSONDecodeError:
                pass
    return done


def process_one(record: dict, template: str, fps: float, max_frames: int,
                scale: str | None, max_tokens: int) -> dict:
    """Download, extract frames, call Gemma. Returns output record dict."""
    video_path = record["video_path"].strip()
    # Normalize malformed s3:/ paths — find the bucket name and prepend s3://
    idx = video_path.find("video-optimized-500k")
    if idx != -1:
        video_path = "s3://" + video_path[idx:]
    record = {**record, "video_path": video_path}  # propagate fix to output record
    video_name = record.get("video_name", os.path.basename(video_path))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        local_video = tmp.name
    try:
        download_s3(video_path, local_video)
        prompt = build_prompt(template, record)
        response_text, elapsed = call_kimi(
            local_video, prompt,
            fps=fps, max_frames=max_frames,
            scale=scale, max_tokens=max_tokens,
        )
        return {
            "video_path": video_path,
            "video_name": video_name,
            "gemma_response": response_text,
            "elapsed_s": round(elapsed, 2),
        }
    finally:
        if os.path.exists(local_video):
            os.unlink(local_video)


def main():
    global client
    parser = argparse.ArgumentParser(description="Batch call Gemma on videos from a JSONL file.")
    parser.add_argument("--input", required=True, help="Input JSONL file with video_path fields")
    parser.add_argument("--output", required=True, help="Output JSONL file (appended, supports resume)")
    parser.add_argument("--endpoint", default=None,
                        help="vLLM base URL (e.g. http://localhost:8000/v1). "
                             "Defaults to contents of ~/data/kimi2.6/logs/gemma_current.endpoint")
    parser.add_argument("--scale", choices=["720p", "480p", "360p"], default="480p")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="Max output tokens (default: 256 — enough for quality flag + category)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent requests to vLLM (default: 4)")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.endpoint:
        base_url = args.endpoint
    else:
        with open(ENDPOINT_FILE) as f:
            base_url = f.read().strip()
    client = OpenAI(api_key="EMPTY", base_url=base_url, timeout=3600)
    print(f"Endpoint: {base_url}", file=sys.stderr)

    with open(PROMPT_TEMPLATE) as f:
        template = f.read()

    done = load_done(args.output)
    print(f"Resuming: {len(done)} already processed.", file=sys.stderr)

    # Collect pending records
    pending = []
    with open(args.input) as fin:
        for i, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[line {i+1}] JSON parse error: {e}", file=sys.stderr)
                continue
            video_path = record.get("video_path", "")
            if not video_path or video_path in done:
                continue
            pending.append(record)
            if args.limit is not None and len(pending) >= args.limit:
                break

    print(f"{len(pending)} videos to process with {args.workers} workers.", file=sys.stderr)

    processed = 0
    errors = 0
    write_lock = threading.Lock()

    with open(args.output, "a") as fout, \
         ThreadPoolExecutor(max_workers=args.workers) as executor:

        futures = {
            executor.submit(
                process_one, record, template,
                args.fps, args.max_frames, args.scale, args.max_tokens
            ): record
            for record in pending
        }

        for future in as_completed(futures):
            record = futures[future]
            video_name = record.get("video_name", os.path.basename(record["video_path"]))
            try:
                out_record = future.result()
                with write_lock:
                    fout.write(json.dumps(out_record) + "\n")
                    fout.flush()
                processed += 1
                print(f"[{processed}/{len(pending)}] {video_name} done ({out_record['elapsed_s']:.1f}s)")
            except Exception as e:
                errors += 1
                print(f"ERROR {video_name}: {e}", file=sys.stderr)
                err_record = {"video_path": record["video_path"], "video_name": video_name, "error": str(e)}
                with write_lock:
                    fout.write(json.dumps(err_record) + "\n")
                    fout.flush()

    print(f"\nDone. Processed: {processed}, Errors: {errors}", file=sys.stderr)


if __name__ == "__main__":
    main()
