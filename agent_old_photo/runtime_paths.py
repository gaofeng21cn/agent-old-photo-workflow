"""Shared runtime locations and model references without image-library imports."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCALIGNER_MODEL_NAME = "fastvit_sa24_h_e_bifpn_256_fp32.onnx"


@dataclass(frozen=True)
class RestorePaths:
    repo_root: Path
    base_dir: Path
    workspace_dir: Path
    repos_dir: Path
    models_dir: Path
    weights_dir: Path
    input_dir: Path
    output_dir: Path
    venv_dir: Path
    venv_python: Path
    extract_venv_dir: Path
    extract_venv_python: Path
    codeformer_dir: Path
    gfpgan_dir: Path
    realesrgan_dir: Path
    ddcolor_dir: Path
    docaligner_cache: Path


def default_workspace_dir(
    home: Path | None = None,
    env: dict[str, str] | None = None,
    platform: str | None = None,
) -> Path:
    slug = "opl-photo-restore"
    resolved_home = (home or Path.home()).expanduser()
    resolved_env = os.environ if env is None else env
    resolved_platform = sys.platform if platform is None else platform

    opl_data_home = resolved_env.get("OPL_DATA_HOME", "").strip()
    if opl_data_home:
        return Path(opl_data_home).expanduser() / slug
    opl_home = resolved_env.get("OPL_HOME", "").strip()
    if opl_home:
        return Path(opl_home).expanduser() / "data" / slug

    if resolved_platform == "darwin":
        return resolved_home / "Library" / "Application Support" / "OPL" / "data" / slug
    if resolved_platform.startswith("win"):
        appdata = resolved_env.get("APPDATA", "").strip()
        base = Path(appdata).expanduser() if appdata else (resolved_home / "AppData" / "Roaming")
        return base / "OPL" / "data" / slug
    xdg_data_home = resolved_env.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data_home).expanduser() if xdg_data_home else (resolved_home / ".local" / "share")
    return base / "opl" / slug


def legacy_workspace_dir(
    home: Path | None = None,
    env: dict[str, str] | None = None,
    platform: str | None = None,
) -> Path:
    legacy_name = "agent-old-photo-workflow"
    resolved_home = (home or Path.home()).expanduser()
    resolved_env = os.environ if env is None else env
    resolved_platform = sys.platform if platform is None else platform

    if resolved_platform == "darwin":
        return resolved_home / "Library" / "Application Support" / legacy_name
    if resolved_platform.startswith("win"):
        appdata = resolved_env.get("APPDATA", "").strip()
        base = Path(appdata).expanduser() if appdata else (resolved_home / "AppData" / "Roaming")
        return base / legacy_name
    xdg_data_home = resolved_env.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data_home).expanduser() if xdg_data_home else (resolved_home / ".local" / "share")
    return base / legacy_name


def _merge_legacy_tree(source: Path, destination: Path) -> None:
    import shutil

    destination.mkdir(parents=True, exist_ok=True)
    for child in list(source.iterdir()):
        target = destination / child.name
        if not target.exists() and not target.is_symlink():
            shutil.move(str(child), str(target))
        elif child.is_dir() and not child.is_symlink() and target.is_dir() and not target.is_symlink():
            _merge_legacy_tree(child, target)
            try:
                if not any(child.iterdir()):
                    child.rmdir()
            except OSError:
                pass


def adopt_legacy_workspace_dir(
    home: Path | None = None,
    env: dict[str, str] | None = None,
    platform: str | None = None,
) -> dict[str, object] | None:
    import datetime
    import json
    import shutil

    destination = default_workspace_dir(home=home, env=env, platform=platform)
    receipt_path = destination / "migration-receipt.json"
    if receipt_path.is_file():
        try:
            return json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass

    legacy = legacy_workspace_dir(home=home, env=env, platform=platform)
    if not legacy.exists() or legacy.is_symlink() or not legacy.is_dir():
        return None
    if legacy.resolve() == destination.resolve():
        return None

    migrated_entries = 0
    migrated_bytes = 0
    for item in legacy.rglob("*"):
        migrated_entries += 1
        if item.is_file() and not item.is_symlink():
            try:
                migrated_bytes += item.stat().st_size
            except OSError:
                pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.move(str(legacy), str(destination))
    else:
        _merge_legacy_tree(legacy, destination)
        try:
            if not any(legacy.iterdir()):
                legacy.rmdir()
        except OSError:
            pass

    receipt: dict[str, object] = {
        "schema_version": 1,
        "slug": "opl-photo-restore",
        "kind": "data",
        "source_paths": [str(legacy)],
        "destination_path": str(destination),
        "migrated_entries": migrated_entries,
        "migrated_bytes": migrated_bytes,
        "compatibility_symlink_created": False,
        "adopted_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    tmp_receipt = destination / f".migration-receipt.json.tmp.{os.getpid()}"
    tmp_receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_receipt.replace(receipt_path)
    return receipt


def resolve_workspace_dir(repo_root: Path = REPO_ROOT, workspace_root: Path | None = None) -> Path:
    if workspace_root is not None:
        candidate = Path(workspace_root).expanduser()
    else:
        configured_env = os.environ.get("OPL_PHOTO_RESTORE_HOME") or os.environ.get("OLD_PHOTO_HOME")
        if configured_env:
            candidate = Path(configured_env).expanduser()
        else:
            adopt_legacy_workspace_dir()
            candidate = default_workspace_dir()

    if not candidate.is_absolute():
        candidate = Path(repo_root) / candidate
    return candidate.resolve()


def build_paths(repo_root: Path = REPO_ROOT, workspace_root: Path | None = None) -> RestorePaths:
    repo_root = Path(repo_root).resolve()
    workspace_dir = resolve_workspace_dir(repo_root, workspace_root)
    repos_dir = workspace_dir / "repos"
    models_dir = workspace_dir / "models"
    return RestorePaths(
        repo_root=repo_root,
        base_dir=repo_root,
        workspace_dir=workspace_dir,
        repos_dir=repos_dir,
        models_dir=models_dir,
        weights_dir=workspace_dir / "weights",
        input_dir=workspace_dir / "input",
        output_dir=workspace_dir / "output",
        venv_dir=repo_root / ".venv",
        venv_python=repo_root / ".venv" / "bin" / "python",
        extract_venv_dir=repo_root / ".venv-extract",
        extract_venv_python=repo_root / ".venv-extract" / "bin" / "python",
        codeformer_dir=repos_dir / "CodeFormer",
        gfpgan_dir=repos_dir / "GFPGAN",
        realesrgan_dir=repos_dir / "Real-ESRGAN",
        ddcolor_dir=repos_dir / "DDColor",
        docaligner_cache=models_dir / "docaligner" / DOCALIGNER_MODEL_NAME,
    )



def build_weight_downloads(paths: RestorePaths) -> list[tuple[str, Path]]:
    return [
        (
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
            paths.codeformer_dir / "weights" / "CodeFormer" / "codeformer.pth",
        ),
        (
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/detection_Resnet50_Final.pth",
            paths.codeformer_dir / "weights" / "facelib" / "detection_Resnet50_Final.pth",
        ),
        (
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth",
            paths.codeformer_dir / "weights" / "facelib" / "parsing_parsenet.pth",
        ),
    ]


def canonical_ddcolor_repo_id(model_name: str) -> str:
    return model_name if "/" in model_name else f"piddnad/{model_name}"


def build_ddcolor_model_dir(repo_root: Path, model_name: str) -> Path:
    return repo_root / "models" / "ddcolor" / canonical_ddcolor_repo_id(model_name).split("/")[-1]
