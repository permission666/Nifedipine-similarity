#!/usr/bin/env python3
"""
Formalized Dify chat automation script for batch multi-turn image conversations.

Dependency:
    pip install requests

Usage:
    1. Edit APP_CONFIG only.
    2. Run: python src/disgpt_batch_chatflow.py
    3. Optional: --dry-run / --only-folder NAME / --max-workers N
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import mimetypes
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
TRANSIENT_STATUS = {429, 500, 502, 503, 504}

BACKGROUND_PROMPT = (
    "We are analyzing time-lapse release images of two nifedipine "
    "controlled-release tablets. All images were captured under the same "
    "flow-through imaging conditions. The tablets were exposed to pH 1.0 "
    "medium for 2 h and then to pH 6.8 medium for the remaining observation "
    "period. The temperature was maintained at 37 ± 0.5 °C, and the "
    "total observation period was 36 h. Each message may contain multiple "
    "images representing a time window rather than a single exact time point. "
    "Please use this background consistently when describing the eight "
    "dimensions of release behavior."
)

MECHANISM_PROMPT = (
    "Provide a mechanistic interpretation of the observed release behavior. "
    "Extract key observable phenomena as evidence statements. Propose 2–3 "
    "mechanistic hypotheses and tie each to the evidence. State which formulation "
    "or condition factors could drive the differences, only if supported by the "
    "session data. List alternative explanations and a minimal set of follow-up "
    "tests. Use only information from this session."
)

COMPARE_PROMPT = (
    "Please compare Groups A and B based on their release characteristics across "
    "the eight dimensions. Decide whether the release behavior of Group B is "
    "visually similar to that of Group A, and explain the reasoning."
)


@dataclass
class AppConfig:
    base_url: str = "https://api.dify.ai/v1"
    api_key: str = ""
    api_key_file: str = ""
    response_mode: str = "streaming"
    timeout_seconds: int = 300
    http_max_retries: int = 5
    sse_retries: int = 3
    retry_backoff_base_seconds: float = 1.5

    group_a_folder: str = (
        r"E:\data 2\image\硝苯地平\side\01-硝苯地平控释片30mg-拜新同-BJ86516-Side-36h-750X-1"
    )
    group_b_root: str = (
        r"E:\data 2\image\硝苯地平\side"
    )
    result_dir: str = (
        r"E:\data 2\result\硝苯地平\side"
    )
    time_labels_file: str = "time_labels.json"

    repeats_per_b: int = 3
    rounds: int = 4
    images_per_round: int = 5
    preferred_images_to_send_per_round: int = 3
    max_workers: int = 4
    use_shared_user: bool = True
    user_prefix: str = "disintegration_batch"
    time_label_mode: str = "auto"
    time_unit_preference: str = "auto"

    background_prompt: str = BACKGROUND_PROMPT
    mechanism_prompt: str = MECHANISM_PROMPT
    compare_prompt: str = COMPARE_PROMPT

    log_dir: str = "logs"
    upload_cache_file: str = "cache/upload_cache.json"
    checkpoint_file: str = "cache/checkpoint.json"
    run_summary_jsonl: str = "logs/pair_runs.jsonl"


APP_CONFIG = AppConfig()


class DifyApiError(RuntimeError):
    def __init__(self, message: str, *, status_code: Optional[int] = None, error_code: str = "", response_text: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.response_text = response_text


class DifyProtocolError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch multi-turn Dify chat automation.")
    parser.add_argument("--dry-run", action="store_true", help="Validate local inputs without calling the API.")
    parser.add_argument("--only-folder", default="", help="Only process one Group B folder name.")
    parser.add_argument("--max-workers", type=int, default=None, help="Override APP_CONFIG.max_workers.")
    return parser.parse_args()


def setup_logging(log_dir: str) -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(Path(log_dir) / "run.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def mask_secret(secret: str) -> str:
    if not secret:
        return "<empty>"
    return secret[:4] + "..." + secret[-4:] if len(secret) > 8 else secret[:2] + "***"


def load_api_key(config: AppConfig) -> str:
    if config.api_key.strip():
        return config.api_key.strip()
    env_key = os.getenv("DIFY_API_KEY", "").strip()
    if env_key:
        return env_key
    key_path = Path(config.api_key_file)
    if key_path.exists():
        return key_path.read_text(encoding="utf-8").strip()
    raise RuntimeError("API key not found. Fill APP_CONFIG.api_key, DIFY_API_KEY, or APP_CONFIG.api_key_file.")


def validate_config(config: AppConfig) -> None:
    if config.response_mode not in {"streaming", "blocking"}:
        raise ValueError("response_mode must be 'streaming' or 'blocking'")
    if config.time_label_mode not in {"auto", "manual"}:
        raise ValueError("time_label_mode must be 'auto' or 'manual'")
    if config.time_unit_preference not in {"auto", "mins", "h"}:
        raise ValueError("time_unit_preference must be auto/mins/h")
    if config.rounds <= 0 or config.images_per_round <= 0 or config.preferred_images_to_send_per_round <= 0:
        raise ValueError("round and image counts must be > 0")
    if config.max_workers <= 0 or config.timeout_seconds <= 0:
        raise ValueError("max_workers and timeout_seconds must be > 0")
    if not Path(config.group_a_folder).exists():
        raise FileNotFoundError(f"Group A folder not found: {config.group_a_folder}")
    if not Path(config.group_b_root).exists():
        raise FileNotFoundError(f"Group B root not found: {config.group_b_root}")


def sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", name).strip()


def list_images(folder: str) -> List[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    items = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    items.sort(key=lambda p: p.name)
    return items


def chunk_list(items: List[Path], size: int) -> List[List[Path]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def pick_evenly(paths: List[Path], n: int) -> List[Path]:
    if n <= 1:
        return paths[:1]
    if n >= len(paths):
        return list(paths)
    idx = [round(i * (len(paths) - 1) / (n - 1)) for i in range(n)]
    seen, out = set(), []
    for i in idx:
        if i not in seen:
            seen.add(i)
            out.append(paths[i])
    return out


def file_fingerprint(path: Path) -> str:
    stat = path.stat()
    return hashlib.sha1(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime}".encode("utf-8", "ignore")).hexdigest()


def load_json_file(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_json_file(path: str, payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def parse_speed_x(text: str) -> int:
    match = re.search(r"(\d+)\s*X", text, flags=re.IGNORECASE)
    return int(match.group(1)) if match else 1


def parse_video_seconds_from_filename(path: Path) -> Optional[float]:
    if "_" not in path.stem:
        return None
    tail = path.stem.rsplit("_", 1)[-1]
    return float(tail) if re.fullmatch(r"\d+(?:\.\d+)?", tail) else None


def fmt_num(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".") or "0"


def compute_label_from_batch(batch: List[Path], speed_x: int, unit_pref: str) -> Optional[str]:
    if not batch:
        return None
    start_v = parse_video_seconds_from_filename(batch[0])
    end_v = parse_video_seconds_from_filename(batch[-1])
    if start_v is None or end_v is None:
        return None
    start_s, end_s = max(0.0, start_v * speed_x), max(0.0, end_v * speed_x)
    if end_s < start_s:
        start_s, end_s = end_s, start_s
    if unit_pref == "h":
        return f"{fmt_num(start_s / 3600)}-{fmt_num(end_s / 3600)}h"
    if unit_pref == "mins":
        return f"{fmt_num(start_s / 60)}-{fmt_num(end_s / 60)}mins"
    return (
        f"{fmt_num(start_s / 3600)}-{fmt_num(end_s / 3600)}h"
        if (end_s / 60.0) >= 60.0
        else f"{fmt_num(start_s / 60)}-{fmt_num(end_s / 60)}mins"
    )


def get_manual_labels(labels_map: Dict[str, Any], folder_name: str, rounds: int, labels_file: str) -> List[str]:
    labels = labels_map.get(folder_name) or labels_map.get("_default")
    if not isinstance(labels, list) or len(labels) < rounds:
        raise RuntimeError(
            f"Manual time labels are missing for '{folder_name}'. Update {labels_file} with at least {rounds} labels."
        )
    return [str(x).strip() for x in labels[:rounds]]


def make_round_prompt(group_name: str, label: str) -> str:
    return f"These are pictures in group {group_name} during {label}."


def iter_group_b_folders(group_b_root: str, group_a_folder: str) -> List[Path]:
    root = Path(group_b_root)
    a_path = Path(group_a_folder).resolve()
    folders = [p for p in root.iterdir() if p.is_dir() and p.resolve() != a_path]
    folders.sort(key=lambda p: p.name)
    return folders


class UploadCache:
    def __init__(self, path: str, flush_every: int = 20) -> None:
        self.path = path
        self.flush_every = flush_every
        self.data = load_json_file(path)
        self.lock = threading.Lock()
        self.dirty = 0

    @staticmethod
    def _key(user: str, path: Path) -> str:
        return f"{user}|{file_fingerprint(path)}"

    def get(self, user: str, path: Path) -> Optional[str]:
        with self.lock:
            return self.data.get(self._key(user, path))

    def set(self, user: str, path: Path, upload_id: str) -> None:
        with self.lock:
            self.data[self._key(user, path)] = upload_id
            self.dirty += 1
            if self.dirty % self.flush_every == 0:
                save_json_file(self.path, self.data)

    def flush(self) -> None:
        with self.lock:
            save_json_file(self.path, self.data)


class Checkpoint:
    def __init__(self, path: str) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data = load_json_file(path)
        self.done = set(self.data.get("done", []))

    def is_done(self, key: str) -> bool:
        with self.lock:
            return key in self.done

    def mark_done(self, key: str) -> None:
        with self.lock:
            self.done.add(key)
            self.data["done"] = sorted(self.done)
            save_json_file(self.path, self.data)


def backoff_sleep(base_seconds: float, attempt: int) -> None:
    time.sleep(base_seconds ** max(0, attempt - 1))


def request_with_retries(
    session: requests.Session,
    method: str,
    url: str,
    *,
    timeout_seconds: int,
    max_retries: int,
    backoff_base_seconds: float,
    **kwargs: Any,
) -> requests.Response:
    last_error: Optional[Exception] = None
    last_response: Optional[requests.Response] = None
    for attempt in range(1, max_retries + 1):
        try:
            last_response = session.request(method, url, timeout=timeout_seconds, **kwargs)
            if last_response.status_code in TRANSIENT_STATUS:
                raise requests.HTTPError(f"HTTP {last_response.status_code}: {last_response.text[:400]}", response=last_response)
            return last_response
        except (requests.RequestException, requests.Timeout) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            logging.warning("Request retry %s/%s failed: %s %s | %s", attempt, max_retries, method, url, exc)
            backoff_sleep(backoff_base_seconds, attempt)
    raise RuntimeError(
        f"Request failed after {max_retries} attempts: {method} {url}. "
        f"Last error: {last_error}. Last status: {getattr(last_response, 'status_code', 'n/a')}"
    )


@dataclass
class DifyClient:
    base_url: str
    api_key: str
    timeout_seconds: int
    http_max_retries: int
    sse_retries: int
    retry_backoff_base_seconds: float

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _headers(self, *, json_request: bool = False) -> Dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if json_request:
            headers["Content-Type"] = "application/json"
        return headers

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _raise_api_error(self, response: requests.Response) -> None:
        error_code = ""
        message = response.text[:800]
        try:
            payload = response.json()
        except Exception:
            payload = None
        if isinstance(payload, dict):
            error_code = str(payload.get("code") or payload.get("error_code") or "")
            message = str(payload.get("message") or payload.get("error") or message)
        raise DifyApiError(
            f"HTTP {response.status_code}: {message}",
            status_code=response.status_code,
            error_code=error_code,
            response_text=response.text[:1200],
        )

    def _request_json(self, method: str, path: str, *, headers: Optional[Dict[str, str]] = None, **kwargs: Any) -> Dict[str, Any]:
        response = request_with_retries(
            self.session,
            method,
            self._url(path),
            timeout_seconds=self.timeout_seconds,
            max_retries=self.http_max_retries,
            backoff_base_seconds=self.retry_backoff_base_seconds,
            headers=headers or self._headers(),
            **kwargs,
        )
        if response.status_code >= 400:
            self._raise_api_error(response)
        try:
            return response.json()
        except ValueError as exc:
            raise DifyProtocolError(f"Expected JSON response for {method} {path}, but parsing failed.") from exc

    def get_parameters(self) -> Dict[str, Any]:
        return self._request_json("GET", "/parameters")

    def upload_file(self, file_path: Path, user: str) -> str:
        mime_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        with file_path.open("rb") as handle:
            payload = self._request_json(
                "POST",
                "/files/upload",
                files={"file": (file_path.name, handle, mime_type)},
                data={"user": user},
                headers=self._headers(),
            )
        upload_id = payload.get("id")
        if not isinstance(upload_id, str) or not upload_id:
            raise DifyProtocolError(f"/files/upload response missing 'id': {payload}")
        return upload_id

    def get_messages(self, conversation_id: str, user: str, *, limit: int = 100) -> Dict[str, Any]:
        return self._request_json(
            "GET",
            "/messages",
            params={"conversation_id": conversation_id, "user": user, "limit": str(limit)},
        )

    def chat(
        self,
        *,
        query: str,
        user: str,
        response_mode: str,
        conversation_id: Optional[str] = None,
        files: Optional[List[Dict[str, Any]]] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "inputs": inputs or {},
            "query": query,
            "user": user,
            "response_mode": response_mode,
        }
        if conversation_id:
            payload["conversation_id"] = conversation_id
            if inputs:
                logging.warning(
                    "inputs were provided for an existing conversation_id. "
                    "The Dify API may ignore new inputs for an ongoing conversation, "
                    "but the payload will still include the inputs field."
                )
        if files:
            payload["files"] = files
        if response_mode == "blocking":
            return self._chat_blocking(payload)
        if response_mode == "streaming":
            return self._chat_streaming(payload, user=user, query=query)
        raise ValueError("response_mode must be 'streaming' or 'blocking'")

    def _chat_blocking(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = self._request_json("POST", "/chat-messages", headers=self._headers(json_request=True), json=payload)
        return {
            "conversation_id": body.get("conversation_id"),
            "message_id": body.get("message_id"),
            "answer": body.get("answer", ""),
            "assistant_files": body.get("message_files", []),
            "raw": body,
        }

    def _chat_streaming(self, payload: Dict[str, Any], *, user: str, query: str) -> Dict[str, Any]:
        last_error: Optional[Exception] = None
        url = self._url("/chat-messages")
        headers = self._headers(json_request=True)
        for attempt in range(1, self.sse_retries + 1):
            response: Optional[requests.Response] = None
            answer_chunks: List[str] = []
            assistant_files: List[Dict[str, Any]] = []
            conversation_id = payload.get("conversation_id")
            message_id = None
            started_at = int(time.time())
            saw_end = False
            try:
                response = self.session.post(url, headers=headers, json=payload, stream=True, timeout=self.timeout_seconds)
                if response.status_code in TRANSIENT_STATUS:
                    raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:400]}", response=response)
                if response.status_code >= 400:
                    self._raise_api_error(response)
                for line in response.iter_lines(decode_unicode=True):
                    if not line or line.startswith("event:") or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:"):].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        logging.warning("Ignored non-JSON SSE data: %s", data_str[:200])
                        continue
                    event_type = event.get("event")
                    if event_type in {"message", "agent_message"}:
                        answer_chunks.append(event.get("answer", ""))
                        conversation_id = event.get("conversation_id", conversation_id)
                        message_id = event.get("message_id", message_id)
                    elif event_type == "message_file":
                        if event.get("belongs_to") == "assistant":
                            assistant_files.append({"id": event.get("id"), "type": event.get("type"), "url": event.get("url")})
                        conversation_id = event.get("conversation_id", conversation_id)
                    elif event_type in {"message_end", "agent_message_end"}:
                        conversation_id = event.get("conversation_id", conversation_id)
                        message_id = event.get("message_id", message_id)
                        saw_end = True
                        break
                    elif event_type == "error":
                        raise DifyProtocolError(f"Streaming error event: {event}")
                if not saw_end:
                    if conversation_id:
                        recovered = self._recover_message_from_history(
                            conversation_id=conversation_id,
                            user=user,
                            query=query,
                            started_at=started_at,
                        )
                        if recovered:
                            return recovered
                    raise DifyProtocolError("Streaming ended before message_end and recovery did not find a message.")
                return {
                    "conversation_id": conversation_id,
                    "message_id": message_id,
                    "answer": "".join(answer_chunks),
                    "assistant_files": assistant_files,
                    "raw": None,
                }
            except (requests.RequestException, DifyApiError, DifyProtocolError) as exc:
                last_error = exc
                if isinstance(exc, DifyApiError) and exc.status_code is not None:
                    if 400 <= exc.status_code < 500 and exc.status_code != 429:
                        raise
                if attempt >= self.sse_retries:
                    break
                logging.warning("Streaming retry %s/%s failed for query '%s': %s", attempt, self.sse_retries, query[:80], exc)
                backoff_sleep(self.retry_backoff_base_seconds, attempt)
            finally:
                if response is not None:
                    try:
                        response.close()
                    except Exception:
                        pass
        raise RuntimeError(f"Streaming failed after retries. Last error: {last_error}")

    def _recover_message_from_history(
        self,
        *,
        conversation_id: str,
        user: str,
        query: str,
        started_at: int,
    ) -> Optional[Dict[str, Any]]:
        history = self.get_messages(conversation_id=conversation_id, user=user, limit=100)
        items = history.get("data") or []
        if not isinstance(items, list):
            return None
        matches = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if (item.get("query") or "") != query:
                continue
            created_at = int(item.get("created_at") or 0)
            if created_at >= (started_at - 10):
                matches.append(item)
        if not matches:
            return None
        matches.sort(key=lambda item: int(item.get("created_at") or 0), reverse=True)
        best = matches[0]
        assistant_files = []
        for mf in best.get("message_files") or []:
            if mf.get("belongs_to") == "assistant":
                assistant_files.append({"id": mf.get("id"), "type": mf.get("type"), "url": mf.get("url")})
        return {
            "conversation_id": best.get("conversation_id") or conversation_id,
            "message_id": best.get("id"),
            "answer": best.get("answer", ""),
            "assistant_files": assistant_files,
            "raw": best,
        }

    def download_from_url(self, url: str, output_path: Path) -> Tuple[str, str]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        last_error: Optional[Exception] = None
        for use_auth in (True, False):
            try:
                response = self.session.get(
                    url,
                    headers=self._headers() if use_auth else {},
                    stream=True,
                    timeout=self.timeout_seconds,
                )
                if response.status_code in {401, 403} and use_auth:
                    response.close()
                    continue
                if response.status_code >= 400:
                    self._raise_api_error(response)
                content_type = response.headers.get("Content-Type", "")
                disposition = response.headers.get("Content-Disposition", "")
                filename = ""
                match = re.search(r"filename\*\=UTF-8''([^;]+)", disposition)
                if match:
                    filename = match.group(1)
                else:
                    match = re.search(r'filename="([^"]+)"', disposition)
                    if match:
                        filename = match.group(1)
                with output_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                return content_type, filename
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"Failed to download assistant file. Last error: {last_error}")


def build_files_payload(upload_ids: Iterable[str]) -> List[Dict[str, Any]]:
    return [{"type": "image", "transfer_method": "local_file", "upload_file_id": uid} for uid in upload_ids]


def determine_send_count(config: AppConfig, parameters: Dict[str, Any]) -> int:
    preferred = min(config.preferred_images_to_send_per_round, config.images_per_round)
    image_info = ((parameters.get("file_upload") or {}).get("image") or {})
    number_limit = image_info.get("number_limits")
    transfer_methods = image_info.get("transfer_methods") or []
    if isinstance(number_limit, int) and number_limit > 0:
        preferred = min(preferred, number_limit)
    if transfer_methods and "local_file" not in transfer_methods:
        logging.warning("Dify /parameters does not report local_file support for image uploads: %s", transfer_methods)
    return max(1, preferred)


def upload_images_with_cache(*, client: DifyClient, cache: UploadCache, image_paths: List[Path], user: str) -> List[str]:
    upload_ids: List[str] = []
    for path in image_paths:
        cached = cache.get(user, path)
        if cached:
            upload_ids.append(cached)
            continue
        upload_id = client.upload_file(path, user=user)
        cache.set(user, path, upload_id)
        upload_ids.append(upload_id)
    return upload_ids


def find_assistant_file_candidates(compare_response: Dict[str, Any], message_history: Dict[str, Any], compare_message_id: Optional[str]) -> List[Dict[str, Any]]:
    candidates = [item for item in (compare_response.get("assistant_files") or []) if item.get("url")]
    if candidates:
        return candidates
    items = message_history.get("data") or []
    target = None
    if compare_message_id:
        for item in items:
            if isinstance(item, dict) and item.get("id") == compare_message_id:
                target = item
                break
    if target is None:
        for item in items:
            if not isinstance(item, dict):
                continue
            files = item.get("message_files") or []
            if any(f.get("belongs_to") == "assistant" for f in files):
                target = item
                break
    if target is None:
        return []
    return [
        item for item in (target.get("message_files") or [])
        if item.get("belongs_to") == "assistant" and item.get("url")
    ]


def choose_download_extension(content_type: str, filename: str) -> str:
    filename_lower = filename.lower()
    content_type_lower = content_type.lower()
    if filename_lower.endswith(".docx") or "wordprocessingml.document" in content_type_lower:
        return ".docx"
    if filename_lower.endswith(".doc") or "msword" in content_type_lower:
        return ".doc"
    if filename_lower.endswith(".pdf") or "pdf" in content_type_lower:
        return ".pdf"
    return ".bin"


def download_compare_artifact(
    *,
    client: DifyClient,
    conversation_id: str,
    user: str,
    compare_response: Dict[str, Any],
    compare_message_id: Optional[str],
    output_dir: Path,
    base_name: str,
) -> Optional[Path]:
    history = client.get_messages(conversation_id=conversation_id, user=user, limit=100)
    candidates = find_assistant_file_candidates(compare_response, history, compare_message_id)
    if not candidates:
        return None
    tmp = output_dir / f"__tmp__{base_name}"
    content_type, filename = client.download_from_url(candidates[0]["url"], tmp)
    final_path = output_dir / f"{base_name}{choose_download_extension(content_type, filename)}"
    if final_path.exists():
        final_path.unlink()
    tmp.replace(final_path)
    return final_path


def build_pair_output_dir(result_dir: Path, group_a_name: str, group_b_name: str, repeat_index: int) -> Path:
    pair_dir = result_dir / (
        f"{sanitize_filename(group_a_name)}__vs__{sanitize_filename(group_b_name)}__rep{repeat_index:02d}"
    )
    pair_dir.mkdir(parents=True, exist_ok=True)
    return pair_dir


def compute_time_labels(
    *,
    config: AppConfig,
    group_a_name: str,
    group_b_name: str,
    labels_map: Dict[str, Any],
    group_a_rounds: List[List[Path]],
    group_b_rounds: List[List[Path]],
) -> List[str]:
    if config.time_label_mode == "manual":
        return get_manual_labels(labels_map, group_b_name, config.rounds, config.time_labels_file)
    speed_a = parse_speed_x(group_a_name)
    speed_b = parse_speed_x(group_b_name)
    labels: List[str] = []
    for idx in range(config.rounds):
        label = compute_label_from_batch(group_a_rounds[idx], speed_a, config.time_unit_preference)
        if not label:
            label = compute_label_from_batch(group_b_rounds[idx], speed_b, config.time_unit_preference)
        if not label:
            raise RuntimeError(
                f"Failed to derive time label for round {idx + 1}. Switch to manual mode and fill {config.time_labels_file}."
            )
        labels.append(label)
    return labels


def save_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run_one_pair(
    *,
    client: DifyClient,
    config: AppConfig,
    cache: UploadCache,
    group_a_images: List[Path],
    group_b_images: List[Path],
    group_a_name: str,
    group_b_name: str,
    repeat_index: int,
    result_dir: Path,
    labels_map: Dict[str, Any],
    user: str,
    send_count_per_round: int,
) -> Path:
    need = config.rounds * config.images_per_round
    if len(group_a_images) < need or len(group_b_images) < need:
        raise RuntimeError(
            f"Not enough images. Group A has {len(group_a_images)}, Group B has {len(group_b_images)}, required={need}."
        )
    pair_dir = build_pair_output_dir(result_dir, group_a_name, group_b_name, repeat_index)
    transcript: Dict[str, Any] = {
        "started_at": iso_now(),
        "user": user,
        "group_a_folder_name": group_a_name,
        "group_b_folder_name": group_b_name,
        "repeat_index": repeat_index,
        "response_mode": config.response_mode,
        "turns": [],
        "conversation_id": None,
        "downloaded_report": None,
    }
    conversation_id: Optional[str] = None

    def send_turn(*, step: str, query: str, images: Optional[List[Path]] = None, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        nonlocal conversation_id
        upload_ids: List[str] = []
        files_payload = None
        image_names: List[str] = []
        if images:
            upload_ids = upload_images_with_cache(client=client, cache=cache, image_paths=images, user=user)
            files_payload = build_files_payload(upload_ids)
            image_names = [img.name for img in images]
        response = client.chat(
            query=query,
            user=user,
            conversation_id=conversation_id,
            files=files_payload,
            inputs=inputs,
            response_mode=config.response_mode,
        )
        conversation_id = response.get("conversation_id") or conversation_id
        transcript["conversation_id"] = conversation_id
        transcript["turns"].append(
            {
                "step": step,
                "query": query,
                "images": image_names,
                "upload_file_ids": upload_ids,
                "conversation_id": response.get("conversation_id"),
                "message_id": response.get("message_id"),
                "answer": response.get("answer", ""),
                "assistant_files": response.get("assistant_files", []),
            }
        )
        return response

    send_turn(step="background", query=config.background_prompt, inputs={})
    a_rounds = chunk_list(group_a_images[:need], config.images_per_round)
    b_rounds = chunk_list(group_b_images[:need], config.images_per_round)
    labels = compute_time_labels(
        config=config,
        group_a_name=group_a_name,
        group_b_name=group_b_name,
        labels_map=labels_map,
        group_a_rounds=a_rounds,
        group_b_rounds=b_rounds,
    )
    for idx in range(config.rounds):
        selected = pick_evenly(a_rounds[idx], send_count_per_round)
        send_turn(step=f"group_a_round_{idx + 1}", query=make_round_prompt("A", labels[idx]), images=selected)
        logging.info("[%s rep%s] Group A round %s/%s sent (%s images).", group_b_name, repeat_index, idx + 1, config.rounds, len(selected))
    for idx in range(config.rounds):
        selected = pick_evenly(b_rounds[idx], send_count_per_round)
        send_turn(step=f"group_b_round_{idx + 1}", query=make_round_prompt("B", labels[idx]), images=selected)
        logging.info("[%s rep%s] Group B round %s/%s sent (%s images).", group_b_name, repeat_index, idx + 1, config.rounds, len(selected))
    send_turn(step="mechanism", query=config.mechanism_prompt)
    compare_response = send_turn(step="compare", query=config.compare_prompt)
    save_text(pair_dir / "compare_answer.md", compare_response.get("answer", ""))
    report_path = None
    if conversation_id:
        report_path = download_compare_artifact(
            client=client,
            conversation_id=conversation_id,
            user=user,
            compare_response=compare_response,
            compare_message_id=compare_response.get("message_id"),
            output_dir=pair_dir,
            base_name="compare_report",
        )
    transcript["finished_at"] = iso_now()
    transcript["downloaded_report"] = str(report_path) if report_path else None
    (pair_dir / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
    if report_path:
        logging.info("[%s rep%s] Saved assistant artifact: %s", group_b_name, repeat_index, report_path)
    else:
        logging.warning("[%s rep%s] No downloadable assistant artifact was found. Saved compare_answer.md only.", group_b_name, repeat_index)
    return pair_dir


def process_one_b_folder(
    *,
    b_folder: Path,
    config: AppConfig,
    group_a_images: List[Path],
    group_a_name: str,
    labels_map: Dict[str, Any],
    api_key: str,
    cache: UploadCache,
    checkpoint: Checkpoint,
    result_dir: Path,
    shared_user: str,
    send_count_per_round: int,
) -> None:
    client = DifyClient(
        base_url=config.base_url,
        api_key=api_key,
        timeout_seconds=config.timeout_seconds,
        http_max_retries=config.http_max_retries,
        sse_retries=config.sse_retries,
        retry_backoff_base_seconds=config.retry_backoff_base_seconds,
    )
    group_b_name = b_folder.name
    group_b_images = list_images(str(b_folder))
    user = shared_user if config.use_shared_user else f"{shared_user}:{sanitize_filename(group_b_name)}"
    for repeat_index in range(1, config.repeats_per_b + 1):
        checkpoint_key = f"{group_b_name}|rep{repeat_index}"
        if checkpoint.is_done(checkpoint_key):
            logging.info("[SKIP] %s already completed.", checkpoint_key)
            continue
        append_jsonl(config.run_summary_jsonl, {"timestamp": iso_now(), "folder": group_b_name, "repeat_index": repeat_index, "user": user, "status": "started"})
        try:
            pair_dir = run_one_pair(
                client=client,
                config=config,
                cache=cache,
                group_a_images=group_a_images,
                group_b_images=group_b_images,
                group_a_name=group_a_name,
                group_b_name=group_b_name,
                repeat_index=repeat_index,
                result_dir=result_dir,
                labels_map=labels_map,
                user=user,
                send_count_per_round=send_count_per_round,
            )
            checkpoint.mark_done(checkpoint_key)
            append_jsonl(config.run_summary_jsonl, {"timestamp": iso_now(), "folder": group_b_name, "repeat_index": repeat_index, "user": user, "status": "success", "output_dir": str(pair_dir)})
            time.sleep(0.5)
        except Exception as exc:
            logging.exception("[FAIL] %s: %s", checkpoint_key, exc)
            append_jsonl(config.run_summary_jsonl, {"timestamp": iso_now(), "folder": group_b_name, "repeat_index": repeat_index, "user": user, "status": "failed", "error": str(exc)})


def summarize_local_plan(config: AppConfig, group_a_images: List[Path], b_folders: List[Path], send_count_per_round: int) -> None:
    need = config.rounds * config.images_per_round
    logging.info("Dry-run summary")
    logging.info("Group A folder: %s", config.group_a_folder)
    logging.info("Group A images: %s", len(group_a_images))
    logging.info("Group B folder count: %s", len(b_folders))
    logging.info("Rounds: %s | raw images/round: %s | API images/round: %s | required/folder: %s", config.rounds, config.images_per_round, send_count_per_round, need)
    for folder in b_folders:
        logging.info(" - %s | images=%s", folder.name, len(list_images(str(folder))))


def runtime_config_from_args(args: argparse.Namespace) -> AppConfig:
    config = APP_CONFIG
    if args.max_workers is not None:
        config = replace(config, max_workers=args.max_workers)
    return config


def main() -> None:
    args = parse_args()
    config = runtime_config_from_args(args)
    setup_logging(config.log_dir)
    validate_config(config)
    logging.info("Using Dify base_url=%s", config.base_url)
    logging.info("Mode=%s | max_workers=%s | use_shared_user=%s", config.response_mode, config.max_workers, config.use_shared_user)

    labels_map = load_json_file(config.time_labels_file)
    result_dir = Path(config.result_dir)
    group_a_images = list_images(config.group_a_folder)
    group_a_name = Path(config.group_a_folder).name
    b_folders = iter_group_b_folders(config.group_b_root, config.group_a_folder)
    if args.only_folder:
        b_folders = [folder for folder in b_folders if folder.name == args.only_folder]
        if not b_folders:
            raise RuntimeError(f"No Group B folder matched: {args.only_folder}")
    send_count_per_round = config.preferred_images_to_send_per_round

    if args.dry_run:
        summarize_local_plan(config, group_a_images, b_folders, send_count_per_round)
        return

    result_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key(config)
    logging.info("Using API key=%s", mask_secret(api_key))
    probe_client = DifyClient(
        base_url=config.base_url,
        api_key=api_key,
        timeout_seconds=config.timeout_seconds,
        http_max_retries=config.http_max_retries,
        sse_retries=config.sse_retries,
        retry_backoff_base_seconds=config.retry_backoff_base_seconds,
    )
    try:
        parameters = probe_client.get_parameters()
        send_count_per_round = determine_send_count(config, parameters)
        logging.info("Detected /parameters image limit. Will send %s image(s) per round.", send_count_per_round)
    except Exception as exc:
        logging.warning("GET /parameters failed, using configured send count: %s", exc)

    cache = UploadCache(config.upload_cache_file)
    checkpoint = Checkpoint(config.checkpoint_file)
    shared_user = f"{config.user_prefix}:{time.strftime('%Y%m%d_%H%M%S', time.localtime())}"
    logging.info("Group B folders=%s | repeats_per_b=%s | shared_user=%s", len(b_folders), config.repeats_per_b, shared_user)

    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = [
            executor.submit(
                process_one_b_folder,
                b_folder=folder,
                config=config,
                group_a_images=group_a_images,
                group_a_name=group_a_name,
                labels_map=labels_map,
                api_key=api_key,
                cache=cache,
                checkpoint=checkpoint,
                result_dir=result_dir,
                shared_user=shared_user,
                send_count_per_round=send_count_per_round,
            )
            for folder in b_folders
        ]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                logging.exception("[THREAD-FAIL] %s", exc)

    cache.flush()
    logging.info("All tasks completed.")


if __name__ == "__main__":
    main()
