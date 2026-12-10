"""Standard MCP Apps (`text/html;profile=mcp-app`) server for OPL Photo Restore."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
from typing import Any

from .fleet_backend import FLEET_PROFILES, probe_fleet_backend
from .results import read_result, review_result


SERVER_NAME = "agent-old-photo"
WORKBENCH_URI = "ui://agent-old-photo/workbench.html"
MCP_APP_MIME = "text/html;profile=mcp-app"


def _package_version() -> str:
    pkg_path = Path(__file__).resolve().parents[1] / "opl-package.json"
    if pkg_path.is_file():
        try:
            return str(json.loads(pkg_path.read_text(encoding="utf-8"))["identity"]["version"])
        except Exception:
            pass
    return "0.3.0"


WORKBENCH_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>OPL Photo Restore Workbench</title>
  <style>
    :root { color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; padding: 16px; background: Canvas; color: CanvasText; }
    .card { border: 1px solid rgba(128,128,128,0.28); border-radius: 12px; padding: 14px 16px; margin-bottom: 12px; }
    .head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
    .pill { font-size: 12px; padding: 3px 10px; border-radius: 999px; border: 1px solid rgba(128,128,128,0.35); }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-top: 12px; }
    figure { margin: 0; border: 1px solid rgba(128,128,128,0.24); border-radius: 8px; padding: 8px; }
    figure img { width: 100%; height: 160px; object-fit: contain; border-radius: 6px; background: rgba(128,128,128,0.08); }
    figcaption { font-size: 12px; margin-top: 6px; opacity: 0.82; }
  </style>
</head>
<body data-opl-family="opl-apps">
  <div class="card">
    <div class="head">
      <strong>OPL Photo Restore · 阶段对比审阅台</strong>
      <span class="pill" id="backend-pill">Fleet 后端就绪检查</span>
    </div>
    <p id="summary" style="font-size:13px;opacity:0.8;margin:8px 0 0;">
      支持 Qwen-Image-Edit / FLUX.1-Kontext 身份保持修复（委托 OPL Image Lab 算力节点）及本地多阶段原图对照。
    </p>
    <div id="stages" class="grid"></div>
  </div>
</body>
</html>
"""


TOOLS: list[dict[str, Any]] = [
    {
        "name": "open_photo_restore_workbench",
        "title": "OPL Photo Restore · 老照片修复审阅台",
        "description": "Open the interactive OPL Photo Restore stage comparison MCP App and inspect Fleet ComfyUI / OPL Image Lab backend readiness.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "result_path": {"type": "string", "description": "Optional run directory or result.json to load immediately"},
                "comfy_url": {"type": "string", "description": "Optional OPL Image Lab / Fleet ComfyUI endpoint override"},
            },
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "_meta": {"ui": {"resourceUri": WORKBENCH_URI}},
    },
    {
        "name": "photo_restore_inspect_run",
        "title": "Inspect Old Photo Restoration Stage Artifacts",
        "description": "Read a completed or planned restoration result.json, verify SHA-256 stage freshness, and optionally include bounded base64 stage thumbnails.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "result_path": {"type": "string"},
                "include_thumbnails": {"type": "boolean", "default": False},
            },
            "required": ["result_path"],
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "_meta": {"ui": {"resourceUri": WORKBENCH_URI}},
    },
]


def _inspect_run_payload(result_path_raw: str, include_thumbnails: bool = False) -> dict[str, Any]:
    doc = read_result(Path(result_path_raw))
    reviewed = review_result(doc)
    if include_thumbnails:
        for item in reviewed.get("items", []):
            for art in item.get("artifacts", []):
                fp = Path(art["artifact_ref"])
                if fp.is_file() and fp.stat().st_size <= 1_500_000:
                    b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
                    art["preview_data_uri"] = f"data:{art['media_type']};base64,{b64}"
    return reviewed


def handle_rpc_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    if req_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": str(params.get("protocolVersion") or "2024-11-05"),
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": SERVER_NAME, "version": _package_version()},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "resources/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resources": [
                    {
                        "uri": WORKBENCH_URI,
                        "name": "photo-restore-workbench",
                        "title": "OPL Photo Restore Workbench",
                        "mimeType": MCP_APP_MIME,
                    }
                ]
            },
        }
    if method == "resources/read":
        uri = params.get("uri")
        if uri != WORKBENCH_URI:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"}}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "contents": [
                    {
                        "uri": WORKBENCH_URI,
                        "mimeType": MCP_APP_MIME,
                        "text": WORKBENCH_HTML,
                    }
                ]
            },
        }
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            if name == "open_photo_restore_workbench":
                backend = probe_fleet_backend(args.get("comfy_url"), timeout_sec=0.4)
                run_data = _inspect_run_payload(args["result_path"], include_thumbnails=True) if args.get("result_path") else None
                payload = {
                    "fleet_backend": backend,
                    "profiles": list(FLEET_PROFILES.keys()),
                    "run": run_data,
                }
            elif name == "photo_restore_inspect_run":
                payload = _inspect_run_payload(
                    str(args.get("result_path") or ""),
                    include_thumbnails=bool(args.get("include_thumbnails", False)),
                )
            else:
                raise ValueError(f"Unknown tool: {name}")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    "structuredContent": payload,
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "structuredContent": {"error": str(exc)},
                    "isError": True,
                },
            }

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def serve_stdio() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        first_line = stdin.readline()
        if not first_line:
            break
        stripped = first_line.strip()
        if not stripped:
            continue
        use_headers = False
        if stripped.lower().startswith(b"content-length:"):
            use_headers = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stdin.read(length)
        else:
            body = stripped
        try:
            msg = json.loads(body.decode("utf-8"))
        except Exception:
            continue
        resp = handle_rpc_request(msg)
        if resp is None:
            continue
        encoded = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        if use_headers:
            stdout.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
        else:
            stdout.write(encoded + b"\n")
        stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
