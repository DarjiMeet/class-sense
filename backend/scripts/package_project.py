"""Build the portable source + active models ZIP, excluding local private data."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED = {"__pycache__", ".pytest_cache", ".ruff_cache", "node_modules", "dist"}


def main():
    paths = {
        Path(name)
        for name in [
            "README.md",
            "PROJECT_HANDOFF.md",
            "Makefile",
            ".env.example",
            ".gitignore",
            "backend/pyproject.toml",
            "backend/requirements-tested-cpu.txt",
            "backend/alembic.ini",
            "frontend/package.json",
            "frontend/package-lock.json",
            "frontend/tsconfig.json",
            "frontend/vite.config.ts",
            "frontend/playwright.config.ts",
            "frontend/index.html",
            "models/yolo11n-pose.pt",
            "backend/models/face_detection_yunet_2023mar.onnx",
            "backend/models/glintr100.onnx",
            "backend/models/README.md",
            "backend/.env.example",
        ]
    }
    for directory in [
        "backend/app",
        "backend/scripts",
        "backend/tests",
        "backend/alembic",
        "backend/config",
        "backend/models/licenses",
        "frontend/src",
        "frontend/tests",
        "frontend/e2e",
        "docs",
    ]:
        paths.update(
            p.relative_to(ROOT)
            for p in (ROOT / directory).rglob("*")
            if p.is_file()
            and not any(part in EXCLUDED for part in p.relative_to(ROOT).parts)
            and p.suffix
            in {
                ".py",
                ".md",
                ".json",
                ".toml",
                ".ini",
                ".yaml",
                ".txt",
                ".ts",
                ".tsx",
                ".css",
                ".svg",
            }
        )
    for relative in paths:
        path = ROOT / relative
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Missing file or unsupported symbolic link: {relative}")
    archive = ROOT / "activity-monitor-portable.zip"
    temporary = archive.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for relative in sorted(paths):
            bundle.write(ROOT / relative, Path("activity-monitor") / relative)
    with ZipFile(temporary) as bundle:
        if bundle.testzip():
            raise RuntimeError("Archive integrity check failed")
    temporary.replace(archive)
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    archive.with_suffix(".zip.sha256").write_text(f"{digest.hexdigest()}  {archive.name}\n")
    print(
        f"Created and verified {archive.name}: {len(paths)} files, {archive.stat().st_size / 1024**2:.1f} MiB"
    )


if __name__ == "__main__":
    main()
