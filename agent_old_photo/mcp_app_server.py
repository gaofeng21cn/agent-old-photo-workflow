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
  <title>OPL / Photo Restore Workbench</title>
  <style>
    :root {
      color-scheme: light dark;
      --opl-bg-app: #fafafa; --opl-bg-surface: #ffffff; --opl-bg-subtle: #f5f5f7; --opl-bg-topbar: rgba(255,255,255,0.88);
      --opl-ink-primary: #171717; --opl-ink-secondary: #404040; --opl-ink-muted: #6b7280;
      --opl-border: #e5e5e5; --opl-border-strong: #d1d5db;
      --opl-accent: #0369a1; --opl-accent-soft: #f0f9ff; --opl-accent-border: #bae6fd;
      --opl-ok: #15803d; --opl-ok-soft: #f0fdf4;
      --opl-font-sans: -apple-system, BlinkMacSystemFont, "Inter", "PingFang SC", sans-serif;
    }
    html[data-theme="dark"] {
      color-scheme: dark;
      --opl-bg-app: #0c0d10; --opl-bg-surface: #161921; --opl-bg-subtle: #13151b; --opl-bg-topbar: rgba(12,13,16,0.86);
      --opl-ink-primary: #f3f4f6; --opl-ink-secondary: #b4bac8; --opl-ink-muted: #8b93a6;
      --opl-border: rgba(255,255,255,0.11); --opl-border-strong: rgba(255,255,255,0.18);
      --opl-accent: #38bdf8; --opl-accent-soft: rgba(56,189,248,0.14); --opl-accent-border: rgba(56,189,248,0.34);
      --opl-ok: #22c55e; --opl-ok-soft: rgba(34,197,94,0.14);
    }
    @media (prefers-color-scheme: dark) {
      :root:not([data-theme="light"]) {
        --opl-bg-app: #0c0d10; --opl-bg-surface: #161921; --opl-bg-subtle: #13151b; --opl-bg-topbar: rgba(12,13,16,0.86);
        --opl-ink-primary: #f3f4f6; --opl-ink-secondary: #b4bac8; --opl-ink-muted: #8b93a6;
        --opl-border: rgba(255,255,255,0.11); --opl-border-strong: rgba(255,255,255,0.18);
        --opl-accent: #38bdf8; --opl-accent-soft: rgba(56,189,248,0.14); --opl-accent-border: rgba(56,189,248,0.34);
        --opl-ok: #22c55e; --opl-ok-soft: rgba(34,197,94,0.14);
      }
    }
    * { box-sizing: border-box; }
    body { margin: 0; font: 13.5px/1.5 var(--opl-font-sans); background: var(--opl-bg-app); color: var(--opl-ink-primary); }
    .opl-wb-topbar { height: 48px; padding: 0 16px; display: flex; align-items: center; justify-content: space-between; gap: 10px; background: var(--opl-bg-topbar); backdrop-filter: blur(16px); border-bottom: 1px solid var(--opl-border); position: sticky; top: 0; z-index: 10; }
    .opl-wb-brand { display: inline-flex; align-items: center; gap: 8px; }
    .opl-wb-mark { width: 22px; height: 22px; }
    .opl-wb-parent { font-weight: 700; font-size: 13px; }
    .opl-wb-sep { color: var(--opl-ink-muted); }
    .opl-wb-product { font-weight: 580; font-size: 13px; color: var(--opl-ink-secondary); }
    .pill { font-size: 11.5px; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--opl-accent-border); background: var(--opl-accent-soft); color: var(--opl-accent); font-weight: 600; }
    .container { padding: 16px; display: grid; gap: 14px; max-width: 980px; margin: 0 auto; }
    .card { background: var(--opl-bg-surface); border: 1px solid var(--opl-border); border-radius: 12px; padding: 14px 16px; }
    .head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
    .toolbar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 10px; }
    input { flex: 1; min-width: 220px; height: 32px; border-radius: 8px; border: 1px solid var(--opl-border); background: var(--opl-bg-subtle); color: var(--opl-ink-primary); padding: 0 10px; font: 12.5px var(--opl-font-sans); }
    .btn { appearance: none; height: 32px; padding: 0 12px; border-radius: 8px; border: 1px solid var(--opl-border); background: var(--opl-bg-surface); color: var(--opl-ink-primary); font: 580 12px var(--opl-font-sans); cursor: pointer; }
    .btn:hover { background: var(--opl-bg-subtle); border-color: var(--opl-border-strong); }
    .btn-accent { background: var(--opl-accent); color: #fff; border-color: transparent; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-top: 12px; }
    figure { margin: 0; border: 1px solid var(--opl-border); border-radius: 10px; padding: 10px; background: #101216; color: #e5e7eb; }
    figure img { width: 100%; height: 170px; object-fit: contain; border-radius: 6px; background: #08090c; display: block; }
    figcaption { font-size: 12px; margin-top: 8px; display: flex; justify-content: space-between; gap: 6px; }
  </style>
</head>
<body data-opl-family="opl-apps">
  <header class="opl-wb-topbar">
    <div class="opl-wb-brand">
      <svg class="opl-wb-mark" viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="1" y="1" width="22" height="22" rx="6" fill="var(--opl-bg-surface,#ffffff)" stroke="var(--opl-border,#e5e5e5)"/><path d="M5.4 11.4A6.8 6.8 0 0 1 11.2 5.3" stroke="#3b5998" stroke-width="2.1" stroke-linecap="round"/><path d="M13.6 5.4A6.8 6.8 0 0 1 18.5 10.1" stroke="#10b981" stroke-width="2.1" stroke-linecap="round"/><path d="M18.3 14.3A6.8 6.8 0 0 1 5.7 14.2" stroke="var(--opl-accent,#0369a1)" stroke-width="2.1" stroke-linecap="round"/><circle cx="18.7" cy="12.1" r="1.7" fill="#f59e0b"/><rect x="8.3" y="7.8" width="7.4" height="8.6" rx="1.7" fill="var(--opl-bg-subtle,#f5f5f7)" stroke="var(--opl-border-strong,#d1d5db)" stroke-width="0.9"/><rect x="9.6" y="9.3" width="2.6" height="1.8" rx="0.5" fill="var(--opl-accent,#0369a1)"/><path d="M9.6 12.6h4.6M9.6 14.3h3.4" stroke="#10b981" stroke-width="1.1" stroke-linecap="round"/></svg>
      <span class="opl-wb-parent">OPL</span><span class="opl-wb-sep">/</span><span class="opl-wb-product">Photo Restore</span>
      <span class="pill" id="backend-pill">Fleet 后端就绪检查</span>
    </div>
    <div style="display:flex;gap:8px;align-items:center">
      <button type="button" class="btn" id="probe-btn">探测算力</button>
      <button type="button" class="btn" id="theme-btn">深浅色</button>
    </div>
  </header>
  <div class="container">
    <section class="card">
      <div class="head">
        <strong>老照片多阶段身份保持修复审阅台</strong>
        <span id="profiles-meta" style="font-size:12px;color:var(--opl-ink-muted)">Qwen-Image-Edit · FLUX.1-Kontext</span>
      </div>
      <p id="summary" style="font-size:13px;color:var(--opl-ink-secondary);margin:8px 0 0;">
        支持 Qwen-Image-Edit / FLUX.1-Kontext 身份保持修复（委托 OPL Image Lab 算力节点）及本地多阶段暗房级原图对照。
      </p>
      <div class="toolbar">
        <input id="result-path" type="text" placeholder="输入修复目录或 result.json 路径检视各阶段产物与 SHA-256 指纹…" />
        <button type="button" class="btn btn-accent" id="inspect-btn">加载阶段对照</button>
      </div>
      <div id="stages" class="grid"></div>
    </section>
  </div>
  <script>
    (function() {
      const $ = (id) => document.getElementById(id);
      const pending = new Map();
      let nextId = 1;
      function rpc(method, params) {
        return new Promise((resolve, reject) => {
          if (!window.parent || window.parent === window) return reject(new Error("独立预览模式"));
          const id = nextId++;
          const t = setTimeout(() => { pending.delete(id); reject(new Error("宿主响应超时")); }, 15000);
          pending.set(id, { resolve, reject, t });
          window.parent.postMessage({ jsonrpc: "2.0", id, method, params }, "*");
        });
      }
      function extract(res) {
        if (!res) return null;
        if (res.structuredContent) return res.structuredContent;
        const txt = res.content && res.content[0] && res.content[0].text;
        if (txt) { try { return JSON.parse(txt); } catch (_) {} }
        return res;
      }
      function renderRun(run) {
        if (!run || !Array.isArray(run.items)) return;
        const cards = [];
        for (const item of run.items) {
          for (const art of (item.artifacts || [])) {
            const fig = document.createElement("figure");
            const stageLabel = art.title || art.stage || item.title || "阶段产物";
            if (art.preview_data_uri) {
              const img = document.createElement("img");
              img.src = art.preview_data_uri;
              img.alt = stageLabel;
              fig.appendChild(img);
            }
            const cap = document.createElement("figcaption");
            const left = document.createElement("span");
            left.textContent = stageLabel;
            const right = document.createElement("small");
            right.textContent = art.freshness === "missing" ? "文件缺失" : (art.freshness && art.freshness !== "current") ? "指纹变更" : "已核验";
            cap.append(left, right);
            fig.appendChild(cap);
            cards.push(fig);
          }
        }
        $("stages").replaceChildren(...cards);
        $("summary").textContent = cards.length ? ("已加载 " + cards.length + " 项修复阶段产物（暗房中性底色对照）。") : "未发现可预览阶段图像。";
      }
      function renderPayload(data) {
        if (!data || typeof data !== "object") return;
        if (data.fleet_backend) {
          const b = data.fleet_backend;
          $("backend-pill").textContent = b.ready ? ("Fleet ComfyUI 就绪 · " + (b.endpoint || "online")) : ("本地待机 · " + (b.reason || "按需唤醒"));
        }
        if (Array.isArray(data.profiles) && data.profiles.length) {
          $("profiles-meta").textContent = "预设管线：" + data.profiles.join(" · ");
        }
        if (data.run) renderRun(data.run);
        else if (Array.isArray(data.items)) renderRun(data);
      }
      window.addEventListener("message", (ev) => {
        const msg = ev.data;
        if (!msg || msg.jsonrpc !== "2.0") return;
        if (msg.id !== undefined && pending.has(msg.id)) {
          const p = pending.get(msg.id); clearTimeout(p.t); pending.delete(msg.id);
          if (msg.error) p.reject(new Error(msg.error.message || "RPC Error"));
          else p.resolve(msg.result);
          return;
        }
        if (msg.method === "ui/notifications/host-context-changed" && msg.params && msg.params.theme) {
          document.documentElement.dataset.theme = msg.params.theme;
        } else if (msg.method === "ui/notifications/tool-result") {
          renderPayload(extract(msg.params));
        }
      });
      $("theme-btn").onclick = () => {
        document.documentElement.dataset.theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      };
      $("probe-btn").onclick = async () => {
        try {
          const res = await rpc("tools/call", { name: "open_photo_restore_workbench", arguments: {} });
          renderPayload(extract(res));
        } catch (e) { $("summary").textContent = e.message; }
      };
      $("inspect-btn").onclick = async () => {
        const p = $("result-path").value.trim();
        if (!p) return;
        try {
          const res = await rpc("tools/call", { name: "photo_restore_inspect_run", arguments: { result_path: p, include_thumbnails: true } });
          renderPayload(extract(res));
        } catch (e) { $("summary").textContent = "读取失败：" + e.message; }
      };
      if (window.parent && window.parent !== window) {
        rpc("ui/initialize", {
          protocolVersion: "2026-01-26",
          appInfo: { name: "agent-old-photo", version: "0.3.0" },
          appCapabilities: { availableDisplayModes: ["inline", "fullscreen"] },
        }).then((initRes) => {
          if (initRes && initRes.hostContext && initRes.hostContext.theme) {
            document.documentElement.dataset.theme = initRes.hostContext.theme;
          }
          window.parent.postMessage({ jsonrpc: "2.0", method: "ui/notifications/initialized", params: {} }, "*");
          return rpc("tools/call", { name: "open_photo_restore_workbench", arguments: {} });
        }).then((snap) => renderPayload(extract(snap))).catch(() => {});
      }
    })();
  </script>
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
    pipeline_root = Path(doc["pipeline_dir"]).resolve()
    reviewed = review_result(doc, workspace_root=pipeline_root)
    if include_thumbnails:
        for item in reviewed.get("items", []):
            for art in item.get("artifacts", []):
                if art.get("freshness") != "current":
                    continue
                fp = Path(art["artifact_ref"])
                if fp.is_symlink():
                    continue
                resolved_fp = fp.resolve()
                if not resolved_fp.is_relative_to(pipeline_root):
                    continue
                if resolved_fp.is_file() and resolved_fp.stat().st_size <= 1_500_000:
                    b64 = base64.b64encode(resolved_fp.read_bytes()).decode("ascii")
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
