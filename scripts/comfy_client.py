#!/usr/bin/env python3
"""Shared ComfyUI HTTP/WebSocket API helper for Humanity's Weakest Soldier.

Provides:
- Server health checks (/system_stats, /object_info)
- Prompt submission (POST /prompt) + WebSocket/polling tracking + /history retrieval
- Artifact retrieval (/view) and image upload (/upload/image)
- POST /free memory release helper
- OOM detection and twice-failing node error guard (stops on 2nd failure on same step)
- Peak RSS / memory tracking via psutil with /usr/bin/ps and resource fallback
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

try:
    import websocket  # type: ignore
except ImportError:  # pragma: no cover - optional fallback to HTTP polling
    websocket = None

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - fallback to /usr/bin/ps + resource
    psutil = None


DEFAULT_COMFY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")

OOM_PATTERNS = (
    "out of memory",
    "mps backend out of memory",
    "mps out of memory",
    "invalid buffer size",
    "cannot allocate memory",
    "failed to allocate",
    "not enough memory",
    "memoryerror",
    "cuda out of memory",
    "oom",
)


class ComfyClientError(RuntimeError):
    """Base exception for ComfyUI API errors."""


class ComfyConnectionError(ComfyClientError):
    """Raised when ComfyUI server is unreachable or unhealthy."""


class ComfyOOMError(ComfyClientError):
    """Raised when ComfyUI reports an out-of-memory error."""

    def __init__(
        self,
        message: str,
        *,
        node_id: str | None = None,
        node_type: str | None = None,
        step_key: str | None = None,
    ) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.node_type = node_type
        self.step_key = step_key


@dataclass
class NodeExecutionFailure:
    step_key: str
    node_id: str
    node_type: str
    exception_type: str
    exception_message: str
    traceback_text: str = ""
    is_oom: bool = False

    def format_details(self) -> str:
        lines = [
            f"step={self.step_key}",
            f"node_id={self.node_id}",
            f"node_type={self.node_type}",
            f"exception_type={self.exception_type}",
            f"message={self.exception_message}",
        ]
        if self.traceback_text:
            lines.append(f"traceback:\n{self.traceback_text.strip()}")
        return "\n".join(lines)


class ComfyNodeExecutionError(ComfyClientError):
    """Raised when a ComfyUI node fails during execution."""

    def __init__(self, failure: NodeExecutionFailure) -> None:
        super().__init__(failure.format_details())
        self.failure = failure


class ComfyNodeRepeatedFailureError(ComfyClientError):
    """Raised immediately when any ComfyUI node fails twice on the same step."""

    def __init__(self, failure: NodeExecutionFailure, count: int, proposed_fix: str) -> None:
        msg = (
            f"Node failed {count} times on step '{failure.step_key}' — stopping per policy.\n"
            f"{failure.format_details()}\n"
            f"Proposed fix: {proposed_fix}"
        )
        super().__init__(msg)
        self.failure = failure
        self.count = count
        self.proposed_fix = proposed_fix


def is_oom_error(text: str) -> bool:
    low = (text or "").lower()
    return any(pattern in low for pattern in OOM_PATTERNS)


def suggest_fix_for_failure(failure: NodeExecutionFailure) -> str:
    msg = (failure.exception_message or "").lower()
    if failure.is_oom or is_oom_error(msg):
        return (
            "Call POST /free, close other memory-heavy macOS apps, ensure ComfyUI runs with "
            "--lowvram, and if OOM persists drop video render resolution from 768x432 to 640x360."
        )
    if "not found" in msg or "does not exist" in msg or "no such file" in msg:
        return (
            f"Verify the input asset or model path referenced by {failure.node_type} "
            f"(node {failure.node_id}) exists inside ComfyUI/models or ComfyUI/input."
        )
    if "mps" in msg or "unsupported" in msg or "float64" in msg:
        return (
            f"Ensure PYTORCH_ENABLE_MPS_FALLBACK=1 is active in scripts/launch_comfyui.sh, "
            f"or verify tensor dtype/device compatibility for {failure.node_type}."
        )
    if "shape" in msg or "dimension" in msg or "size" in msg or "mismatch" in msg:
        return (
            f"Check tensor dimensions, batch frame counts, or latent/controlnet alignment feeding "
            f"{failure.node_type} (node {failure.node_id})."
        )
    return (
        f"Inspect inputs to {failure.node_type} (node {failure.node_id}) against "
        f"/object_info/{failure.node_type} and check ComfyUI server logs before retrying."
    )


def _find_comfy_pids_psutil() -> list[int]:
    if psutil is None:
        return []
    pids: list[int] = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = proc.info.get("cmdline") or []
            joined = " ".join(cmdline)
            if "ComfyUI/main.py" in joined or ("main.py" in joined and "--port 8188" in joined):
                pids.append(int(proc.info["pid"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return pids


def _rss_bytes_psutil(pids: list[int]) -> dict[str, int]:
    comfy_rss = 0
    if psutil is not None:
        seen: set[int] = set()
        for pid in pids:
            try:
                proc = psutil.Process(pid)
                for p in [proc, *proc.children(recursive=True)]:
                    if p.pid not in seen:
                        seen.add(p.pid)
                        comfy_rss += int(p.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self_rss = int(psutil.Process(os.getpid()).memory_info().rss)
        vm = psutil.virtual_memory()
        return {
            "comfy_rss_bytes": comfy_rss,
            "self_rss_bytes": self_rss,
            "system_available_bytes": int(vm.available),
            "system_total_bytes": int(vm.total),
        }
    return _rss_bytes_fallback()


def _rss_bytes_fallback() -> dict[str, int]:
    comfy_rss = 0
    try:
        out = subprocess.check_output(["/usr/bin/ps", "-ax", "-o", "pid=,rss=,command="], text=True)
        for line in out.splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) == 3:
                _, rss_kb, cmd = parts
                if "ComfyUI/main.py" in cmd or ("main.py" in cmd and "--port 8188" in cmd):
                    comfy_rss += int(rss_kb) * 1024
    except Exception:
        pass
    # macOS ru_maxrss is in bytes
    self_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "comfy_rss_bytes": comfy_rss,
        "self_rss_bytes": self_rss,
        "system_available_bytes": 0,
        "system_total_bytes": 0,
    }


def get_memory_snapshot(client: ComfyClient | None = None) -> dict[str, Any]:
    """Capture current ComfyUI process RSS, client RSS, and optional /system_stats."""
    if psutil is not None:
        pids = _find_comfy_pids_psutil()
        mem = _rss_bytes_psutil(pids)
    else:
        pids = []
        mem = _rss_bytes_fallback()

    snapshot: dict[str, Any] = {
        "timestamp": time.time(),
        "comfy_pids": pids,
        "comfy_rss_bytes": mem["comfy_rss_bytes"],
        "comfy_rss_mb": round(mem["comfy_rss_bytes"] / (1024 * 1024), 2),
        "self_rss_bytes": mem["self_rss_bytes"],
        "self_rss_mb": round(mem["self_rss_bytes"] / (1024 * 1024), 2),
        "system_available_bytes": mem["system_available_bytes"],
        "system_total_bytes": mem["system_total_bytes"],
    }
    if client is not None:
        try:
            stats = client.get_system_stats()
            sys_info = stats.get("system", {})
            devices = stats.get("devices", [])
            snapshot["comfy_ram_free_bytes"] = sys_info.get("ram_free")
            snapshot["comfy_ram_total_bytes"] = sys_info.get("ram_total")
            if devices:
                snapshot["device_name"] = devices[0].get("name")
                snapshot["device_vram_free_bytes"] = devices[0].get("vram_free")
                snapshot["device_vram_total_bytes"] = devices[0].get("vram_total")
        except Exception:
            pass
    return snapshot


class PeakMemoryTracker:
    """Background sampler tracking peak ComfyUI RSS and minimum free RAM."""

    def __init__(self, client: ComfyClient | None = None, interval_s: float = 0.5) -> None:
        self.client = client
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.peak_comfy_rss_bytes: int = 0
        self.peak_self_rss_bytes: int = 0
        self.min_ram_free_bytes: int | None = None
        self.samples: int = 0

    def sample(self) -> dict[str, Any]:
        snap = get_memory_snapshot(self.client)
        with self._lock:
            self.samples += 1
            self.peak_comfy_rss_bytes = max(self.peak_comfy_rss_bytes, int(snap["comfy_rss_bytes"]))
            self.peak_self_rss_bytes = max(self.peak_self_rss_bytes, int(snap["self_rss_bytes"]))
            ram_free = snap.get("comfy_ram_free_bytes")
            if isinstance(ram_free, int) and ram_free > 0:
                if self.min_ram_free_bytes is None:
                    self.min_ram_free_bytes = ram_free
                else:
                    self.min_ram_free_bytes = min(self.min_ram_free_bytes, ram_free)
        return snap

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.sample()
            except Exception:
                pass
            self._stop_event.wait(self.interval_s)

    def start(self) -> PeakMemoryTracker:
        self.sample()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.sample()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "samples": self.samples,
                "peak_comfy_rss_bytes": self.peak_comfy_rss_bytes,
                "peak_comfy_rss_mb": round(self.peak_comfy_rss_bytes / (1024 * 1024), 2),
                "peak_self_rss_bytes": self.peak_self_rss_bytes,
                "peak_self_rss_mb": round(self.peak_self_rss_bytes / (1024 * 1024), 2),
                "min_comfy_ram_free_bytes": self.min_ram_free_bytes,
                "min_comfy_ram_free_mb": (
                    round(self.min_ram_free_bytes / (1024 * 1024), 2)
                    if self.min_ram_free_bytes is not None
                    else None
                ),
            }

    def __enter__(self) -> PeakMemoryTracker:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


@dataclass
class ComfyClient:
    """HTTP + WebSocket client for local ComfyUI server."""

    base_url: str = DEFAULT_COMFY_URL
    request_timeout_s: float = 30.0
    _node_failure_counts: dict[tuple[str, str, str], int] = field(
        default_factory=lambda: defaultdict(int), init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.session = requests.Session()

    @property
    def ws_base_url(self) -> str:
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://") :]
        if self.base_url.startswith("http://"):
            return "ws://" + self.base_url[len("http://") :]
        return f"ws://{self.base_url}"

    def reset_step_failures(self, step_key: str | None = None) -> None:
        if step_key is None:
            self._node_failure_counts.clear()
        else:
            keys = [k for k in self._node_failure_counts if k[0] == step_key]
            for k in keys:
                del self._node_failure_counts[k]

    def _record_failure(self, failure: NodeExecutionFailure) -> None:
        key = (failure.step_key, failure.node_id, failure.node_type)
        self._node_failure_counts[key] += 1
        count = self._node_failure_counts[key]
        if count >= 2:
            raise ComfyNodeRepeatedFailureError(
                failure=failure,
                count=count,
                proposed_fix=suggest_fix_for_failure(failure),
            )

    def get_system_stats(self) -> dict[str, Any]:
        try:
            resp = self.session.get(f"{self.base_url}/system_stats", timeout=self.request_timeout_s)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            raise ComfyConnectionError(f"Failed to query /system_stats at {self.base_url}: {exc}") from exc

    def get_object_info(self, node_class: str | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/object_info"
        if node_class:
            url = f"{url}/{node_class}"
        try:
            resp = self.session.get(url, timeout=self.request_timeout_s)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            raise ComfyConnectionError(f"Failed to query {url}: {exc}") from exc

    def is_healthy(self) -> bool:
        try:
            stats = self.get_system_stats()
            return "system" in stats and "devices" in stats
        except ComfyClientError:
            return False

    def wait_for_ready(self, timeout_s: float = 60.0, poll_interval_s: float = 1.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                stats = self.get_system_stats()
                if "system" in stats:
                    return stats
            except Exception as exc:
                last_err = exc
            time.sleep(poll_interval_s)
        raise ComfyConnectionError(
            f"ComfyUI at {self.base_url} did not become ready within {timeout_s}s: {last_err}"
        )

    def free_memory(self, unload_models: bool = True, free_memory: bool = True) -> None:
        payload = {"unload_models": unload_models, "free_memory": free_memory}
        try:
            resp = self.session.post(
                f"{self.base_url}/free",
                json=payload,
                timeout=self.request_timeout_s,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ComfyClientError(f"POST /free failed: {exc}") from exc

    def queue_prompt(
        self,
        workflow: dict[str, Any],
        *,
        client_id: str | None = None,
        step_key: str = "default",
    ) -> dict[str, Any]:
        cid = client_id or str(uuid.uuid4())
        payload = {"prompt": workflow, "client_id": cid}
        try:
            resp = self.session.post(
                f"{self.base_url}/prompt",
                json=payload,
                timeout=self.request_timeout_s,
            )
        except requests.RequestException as exc:
            raise ComfyConnectionError(f"POST /prompt failed: {exc}") from exc

        try:
            data = resp.json()
        except ValueError:
            data = {"raw_text": resp.text}

        if resp.status_code != 200 or data.get("node_errors"):
            node_errors = data.get("node_errors") or {}
            if isinstance(node_errors, dict) and node_errors:
                first_nid = next(iter(node_errors.keys()))
                nerr = node_errors[first_nid]
                node_type = str(nerr.get("class_type") or workflow.get(first_nid, {}).get("class_type", "unknown"))
                err_msgs = "; ".join(
                    e.get("message", str(e)) for e in nerr.get("errors", [])
                ) or json.dumps(nerr)
                failure = NodeExecutionFailure(
                    step_key=step_key,
                    node_id=str(first_nid),
                    node_type=node_type,
                    exception_type="PromptValidationError",
                    exception_message=err_msgs,
                    is_oom=is_oom_error(err_msgs),
                )
                self._record_failure(failure)
                raise ComfyNodeExecutionError(failure)
            raise ComfyClientError(f"POST /prompt error HTTP {resp.status_code}: {data}")

        if "prompt_id" not in data:
            raise ComfyClientError(f"POST /prompt response missing prompt_id: {data}")
        data["client_id"] = cid
        return data

    def get_history(self, prompt_id: str) -> dict[str, Any] | None:
        try:
            resp = self.session.get(
                f"{self.base_url}/history/{prompt_id}",
                timeout=self.request_timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            if prompt_id in data:
                return data[prompt_id]
            return None
        except requests.RequestException as exc:
            raise ComfyConnectionError(f"GET /history/{prompt_id} failed: {exc}") from exc

    def _parse_history_error(
        self, history_entry: dict[str, Any], workflow: dict[str, Any], step_key: str
    ) -> NodeExecutionFailure | None:
        status = history_entry.get("status") or {}
        if status.get("status_str") != "error":
            return None
        for msg_entry in status.get("messages", []):
            if not isinstance(msg_entry, list) or len(msg_entry) < 2:
                continue
            event_type, details = msg_entry[0], msg_entry[1]
            if event_type == "execution_error" and isinstance(details, dict):
                node_id = str(details.get("node_id", "unknown"))
                node_type = str(
                    details.get("node_type")
                    or workflow.get(node_id, {}).get("class_type", "unknown")
                )
                exc_msg = str(details.get("exception_message", "Unknown execution error"))
                exc_type = str(details.get("exception_type", "ExecutionError"))
                tb = details.get("traceback") or []
                tb_text = "".join(tb) if isinstance(tb, list) else str(tb)
                return NodeExecutionFailure(
                    step_key=step_key,
                    node_id=node_id,
                    node_type=node_type,
                    exception_type=exc_type,
                    exception_message=exc_msg,
                    traceback_text=tb_text,
                    is_oom=is_oom_error(exc_msg) or is_oom_error(tb_text),
                )
        return NodeExecutionFailure(
            step_key=step_key,
            node_id="unknown",
            node_type="unknown",
            exception_type="ExecutionError",
            exception_message=json.dumps(status),
            is_oom=is_oom_error(json.dumps(status)),
        )

    def wait_for_prompt(
        self,
        prompt_id: str,
        *,
        client_id: str,
        workflow: dict[str, Any] | None = None,
        step_key: str = "default",
        timeout_s: float = 600.0,
        poll_interval_s: float = 0.5,
    ) -> dict[str, Any]:
        """Track prompt execution over WebSocket with /history polling cross-check."""
        wf = workflow or {}
        deadline = time.monotonic() + timeout_s
        ws = None
        if websocket is not None:
            try:
                ws = websocket.create_connection(
                    f"{self.ws_base_url}/ws?clientId={client_id}",
                    timeout=2.0,
                )
            except Exception:
                ws = None

        try:
            while time.monotonic() < deadline:
                if ws is not None:
                    try:
                        raw = ws.recv()
                        if isinstance(raw, str):
                            msg = json.loads(raw)
                            mtype = msg.get("type")
                            data = msg.get("data") or {}
                            if data.get("prompt_id") == prompt_id:
                                if mtype == "execution_error":
                                    node_id = str(data.get("node_id", "unknown"))
                                    node_type = str(
                                        data.get("node_type")
                                        or wf.get(node_id, {}).get("class_type", "unknown")
                                    )
                                    exc_msg = str(data.get("exception_message", "Execution error"))
                                    exc_type = str(data.get("exception_type", "ExecutionError"))
                                    tb = data.get("traceback") or []
                                    tb_text = "".join(tb) if isinstance(tb, list) else str(tb)
                                    failure = NodeExecutionFailure(
                                        step_key=step_key,
                                        node_id=node_id,
                                        node_type=node_type,
                                        exception_type=exc_type,
                                        exception_message=exc_msg,
                                        traceback_text=tb_text,
                                        is_oom=is_oom_error(exc_msg) or is_oom_error(tb_text),
                                    )
                                    self._record_failure(failure)
                                    if failure.is_oom:
                                        raise ComfyOOMError(
                                            failure.format_details(),
                                            node_id=node_id,
                                            node_type=node_type,
                                            step_key=step_key,
                                        )
                                    raise ComfyNodeExecutionError(failure)
                                if mtype == "execution_interrupted":
                                    raise ComfyClientError(
                                        f"Prompt {prompt_id} interrupted on step '{step_key}': {data}"
                                    )
                                if mtype == "executing" and data.get("node") is None:
                                    # Execution finished; fetch history entry
                                    hist = self.get_history(prompt_id)
                                    if hist is not None:
                                        err = self._parse_history_error(hist, wf, step_key)
                                        if err is not None:
                                            self._record_failure(err)
                                            if err.is_oom:
                                                raise ComfyOOMError(
                                                    err.format_details(),
                                                    node_id=err.node_id,
                                                    node_type=err.node_type,
                                                    step_key=step_key,
                                                )
                                            raise ComfyNodeExecutionError(err)
                                        return hist
                    except Exception as exc:
                        if isinstance(exc, ComfyClientError):
                            raise
                        # Socket timeout or transient WS error -> fall through to /history check
                else:
                    time.sleep(poll_interval_s)

                hist = self.get_history(prompt_id)
                if hist is not None:
                    status = hist.get("status") or {}
                    if status.get("completed") or status.get("status_str") in ("success", "error"):
                        err = self._parse_history_error(hist, wf, step_key)
                        if err is not None:
                            self._record_failure(err)
                            if err.is_oom:
                                raise ComfyOOMError(
                                    err.format_details(),
                                    node_id=err.node_id,
                                    node_type=err.node_type,
                                    step_key=step_key,
                                )
                            raise ComfyNodeExecutionError(err)
                        return hist
                if ws is not None:
                    # Slight sleep only if WS recv returned non-terminal binary preview or timed out
                    pass
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

        raise TimeoutError(f"Timed out waiting for prompt {prompt_id} on step '{step_key}' after {timeout_s}s")

    def run_workflow(
        self,
        workflow: dict[str, Any],
        *,
        step_key: str = "default",
        timeout_s: float = 600.0,
    ) -> tuple[str, dict[str, Any]]:
        """Submit a workflow and wait for completion, returning (prompt_id, history_entry)."""
        queued = self.queue_prompt(workflow, step_key=step_key)
        prompt_id = queued["prompt_id"]
        client_id = queued["client_id"]
        history = self.wait_for_prompt(
            prompt_id,
            client_id=client_id,
            workflow=workflow,
            step_key=step_key,
            timeout_s=timeout_s,
        )
        return prompt_id, history

    @staticmethod
    def extract_output_files(history_entry: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract all output artifact descriptors from a ComfyUI history entry."""
        results: list[dict[str, Any]] = []
        outputs = history_entry.get("outputs") or {}
        for node_id, node_out in outputs.items():
            if not isinstance(node_out, dict):
                continue
            for kind, items in node_out.items():
                if not isinstance(items, list):
                    continue
                for item in items:
                    if isinstance(item, dict) and "filename" in item:
                        results.append(
                            {
                                "node_id": str(node_id),
                                "kind": kind,
                                "filename": item["filename"],
                                "subfolder": item.get("subfolder", ""),
                                "type": item.get("type", "output"),
                                "fullpath": item.get("fullpath"),
                            }
                        )
        return results

    def fetch_output_bytes(
        self,
        filename: str,
        *,
        subfolder: str = "",
        folder_type: str = "output",
    ) -> bytes:
        params = urlencode(
            {"filename": filename, "subfolder": subfolder, "type": folder_type}
        )
        try:
            resp = self.session.get(
                f"{self.base_url}/view?{params}",
                timeout=self.request_timeout_s,
            )
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as exc:
            raise ComfyClientError(f"GET /view?{params} failed: {exc}") from exc

    def save_output_file(self, file_info: dict[str, Any], dest_path: str | Path) -> Path:
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = self.fetch_output_bytes(
            file_info["filename"],
            subfolder=file_info.get("subfolder", ""),
            folder_type=file_info.get("type", "output"),
        )
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(content)
        tmp.replace(dest)
        return dest

    def upload_image(
        self,
        image_path: str | Path,
        *,
        subfolder: str = "",
        overwrite: bool = True,
    ) -> dict[str, Any]:
        src = Path(image_path)
        if not src.exists():
            raise FileNotFoundError(f"Cannot upload missing image: {src}")
        with src.open("rb") as fh:
            files = {"image": (src.name, fh, "image/png")}
            data = {"overwrite": "true" if overwrite else "false"}
            if subfolder:
                data["subfolder"] = subfolder
            try:
                resp = self.session.post(
                    f"{self.base_url}/upload/image",
                    files=files,
                    data=data,
                    timeout=self.request_timeout_s,
                )
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as exc:
                raise ComfyClientError(f"POST /upload/image failed for {src}: {exc}") from exc


if __name__ == "__main__":
    client = ComfyClient()
    stats = client.wait_for_ready(timeout_s=10.0)
    snap = get_memory_snapshot(client)
    print(
        json.dumps(
            {
                "comfyui_version": stats.get("system", {}).get("comfyui_version"),
                "device": stats.get("devices", [{}])[0].get("name"),
                "memory_snapshot": snap,
            },
            indent=2,
        )
    )
