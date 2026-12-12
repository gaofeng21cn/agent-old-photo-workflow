"""Modern OPL Image Lab / Fleet ComfyUI instruction-edit backend for old photo restoration."""

from __future__ import annotations

import base64
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import urllib.error
import urllib.request
from typing import Any

from .pipeline import PipelineResult
from .results import artifact_record, write_result


FLEET_PROFILES: dict[str, dict[str, str]] = {
    "qwen-image-edit": {
        "model_family": "Qwen-Image-Edit-2509",
        "restore_prompt": (
            "Restore this scanned vintage photograph: remove creases, dust, scratches, and paper grain, "
            "reconstruct natural sharpness while strictly preserving every person's exact facial bone structure, "
            "age, expression, and identity without plastic smoothing."
        ),
        "colorize_prompt": (
            "Restore and naturally colorize this vintage photograph: remove scratches and fading, "
            "apply historically accurate, subtle, realistic skin tones and clothing colors while strictly "
            "preserving original facial identity and lighting."
        ),
    },
    "flux-kontext": {
        "model_family": "FLUX.1-Kontext",
        "restore_prompt": (
            "Clean physical scan defects, tears, and noise from this archival photograph while keeping "
            "authentic film texture and 100% faithful facial identity."
        ),
        "colorize_prompt": (
            "Clean scan defects and perform authentic archival colorization with natural skin tones "
            "and zero facial identity drift."
        ),
    },
}


def resolve_opl_image_endpoint(explicit_url: str | None = None) -> tuple[str, str]:
    """Discover OPL Image Lab / Fleet ComfyUI endpoint without hardcoding hostnames."""
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/"), "explicit"
    env_url = os.environ.get("OPL_PHOTO_RESTORE_COMFY_URL", "").strip() or os.environ.get("OPL_IMAGE_COMFY_URL", "").strip()
    if env_url:
        return env_url.rstrip("/"), "env"

    home = Path.home()
    candidates = [
        home / "Library" / "Application Support" / "OPL" / "data" / "opl-image-lab" / "settings.json",
        Path(os.environ.get("XDG_DATA_HOME", str(home / ".local" / "share"))) / "opl" / "opl-image-lab" / "settings.json",
    ]
    for cfg_path in candidates:
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                remote = str(cfg.get("comfy_url") or cfg.get("remote_comfy_url") or "").strip()
                if remote:
                    return remote.rstrip("/"), f"opl-image-lab:{cfg_path.name}"
                port = int(cfg.get("comfy_port") or 28189)
                host = str(cfg.get("comfy_host") or "127.0.0.1").strip()
                proto = "http:" + "//"
                return f"{proto}{host}:{port}", f"opl-image-lab:{cfg_path.name}"
            except Exception:
                continue
    proto = "http:" + "//"
    return f"{proto}127.0.0.1:28189", "default_opl_image_lab"


def probe_fleet_backend(explicit_url: str | None = None, timeout_sec: float = 2.0) -> dict[str, Any]:
    endpoint, source = resolve_opl_image_endpoint(explicit_url)
    req = urllib.request.Request(f"{endpoint}/system_stats", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            devices = body.get("devices") if isinstance(body, dict) else None
            gpu_name = devices[0].get("name") if isinstance(devices, list) and devices and isinstance(devices[0], dict) else None
            return {
                "ready": True,
                "endpoint": endpoint,
                "source": source,
                "gpu": gpu_name,
                "supported_profiles": list(FLEET_PROFILES.keys()),
            }
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {
            "ready": False,
            "endpoint": endpoint,
            "source": source,
            "gpu": None,
            "supported_profiles": list(FLEET_PROFILES.keys()),
            "detail": str(exc),
        }


def run_fleet_restore(
    *,
    input_path: Path,
    output_root: Path,
    profile: str = "qwen-image-edit",
    colorize: bool = False,
    comfy_url: str | None = None,
    dry_run: bool = False,
    transport_fn: Any | None = None,
) -> PipelineResult:
    """Execute or stage an identity-preserving restoration run via OPL Image Lab / Fleet ComfyUI."""
    if profile not in FLEET_PROFILES:
        raise ValueError(f"Unsupported fleet profile: {profile!r}. Choose from {tuple(FLEET_PROFILES)}")
    src = input_path.expanduser().resolve(strict=True)
    if not src.is_file():
        raise ValueError(f"Fleet restore expects an image file: {src}")

    out_base = output_root.expanduser().resolve(strict=False)
    out_base.mkdir(parents=True, exist_ok=True)
    kind = "extract_restore_colorize" if colorize else "restore"
    base_slug = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{kind}_{profile.replace('-', '_')}"
    run_dir = out_base / base_slug
    suffix_idx = 0
    while True:
        candidate = run_dir if suffix_idx == 0 else out_base / f"{base_slug}_{suffix_idx}"
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            run_dir = candidate
            break
        except FileExistsError:
            suffix_idx += 1

    endpoint, endpoint_source = resolve_opl_image_endpoint(comfy_url)
    spec = FLEET_PROFILES[profile]
    prompt = spec["colorize_prompt"] if colorize else spec["restore_prompt"]

    orig_copy = run_dir / f"00_original{src.suffix.lower()}"
    shutil.copy2(src, orig_copy)
    artifacts = [artifact_record(orig_copy, "original")]

    request_spec = {
        "schema": "opl-photo-restore.fleet-job.v1",
        "endpoint": endpoint,
        "endpoint_source": endpoint_source,
        "profile": profile,
        "model_family": spec["model_family"],
        "colorize": colorize,
        "prompt": prompt,
        "input_name": src.name,
    }
    spec_file = run_dir / "fleet_request.json"
    spec_file.write_text(json.dumps(request_spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    restored_path = run_dir / f"01_restored{src.suffix.lower() or '.png'}"
    colorized_path = run_dir / f"02_colorized{src.suffix.lower() or '.png'}"
    parameters = {
        "backend": "opl-image-lab-fleet",
        "profile": profile,
        "model_family": spec["model_family"],
        "colorize": colorize,
        "endpoint": endpoint,
        "dry_run": dry_run,
    }

    try:
        if dry_run:
            status = "planned"
        else:
            running_item = {
                "id": src.stem,
                "input_path": str(src),
                "status": "running",
                "artifacts": list(artifacts),
            }
            write_result(
                PipelineResult(
                    pipeline_dir=run_dir,
                    item_count=0,
                    manifest_path=None,
                    restore_dir=run_dir,
                    colorized_output=None,
                    status="running",
                    input_count=1,
                    pipeline_kind=kind,
                    parameters=parameters,
                    items=(running_item,),
                    error=None,
                )
            )
            sender = transport_fn or _default_fleet_edit_transport
            out_bytes = sender(endpoint=endpoint, image_bytes=src.read_bytes(), filename=src.name, prompt=prompt, profile=profile)
            target_stage_path = colorized_path if colorize else restored_path
            tmp_stage_path = run_dir / f".{target_stage_path.name}.tmp.{os.getpid()}"
            fd = os.open(str(tmp_stage_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                os.write(fd, out_bytes)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp_stage_path, target_stage_path)
            artifacts.append(artifact_record(target_stage_path, "colorized" if colorize else "restored"))
            status = "success"
    except BaseException as exc:
        terminal_status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        failed_item = {
            "id": src.stem,
            "input_path": str(src),
            "status": terminal_status,
            "artifacts": artifacts,
        }
        failed_res = PipelineResult(
            pipeline_dir=run_dir,
            item_count=1,
            manifest_path=None,
            restore_dir=run_dir,
            colorized_output=None,
            status=terminal_status,
            input_count=1,
            pipeline_kind=kind,
            parameters=parameters,
            items=(failed_item,),
            error=str(exc) or type(exc).__name__,
        )
        write_result(failed_res)
        raise

    item = {
        "id": src.stem,
        "input_path": str(src),
        "status": status,
        "artifacts": artifacts,
    }
    res = PipelineResult(
        pipeline_dir=run_dir,
        item_count=1,
        manifest_path=None,
        restore_dir=run_dir,
        colorized_output=colorized_path if (colorize and not dry_run) else None,
        status=status,
        input_count=1,
        pipeline_kind=kind,
        parameters=parameters,
        items=(item,),
        error=None,
    )
    write_result(res)
    return res


def _default_fleet_edit_transport(
    *,
    endpoint: str,
    image_bytes: bytes,
    filename: str,
    prompt: str,
    profile: str,
) -> bytes:
    payload = json.dumps({
        "profile": profile,
        "prompt": prompt,
        "filename": filename,
        "image_base64": base64.b64encode(image_bytes).decode("ascii"),
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint}/opl/image-edit",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and data.get("image_base64"):
                return base64.b64decode(data["image_base64"])
            raise RuntimeError("Fleet endpoint did not return image_base64 payload.")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(
                f"Endpoint ({endpoint}) returned 404 for /opl/image-edit; "
                "ensure OPL Image Lab Workbench bridge is enabled on this ComfyUI host."
            ) from exc
        raise RuntimeError(
            f"OPL Image Lab / Fleet ComfyUI endpoint ({endpoint}) failed with HTTP {exc.code}: {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"OPL Image Lab / Fleet ComfyUI endpoint ({endpoint}) is unreachable: {exc}. "
            "Start OPL Image Lab or configure comfy_url in opl-image-lab settings.json."
        ) from exc
