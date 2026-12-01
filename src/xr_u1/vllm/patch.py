"""Apply / check / revert the U1 patches for vLLM 0.11.0.

The patches (``patches/*.patch``, one per vLLM file) add classifier-free guidance as paired
cond / uncond requests scheduled together, forced image-format tokens and separate text / visual
sampling settings. They are derived from the Emu3.5 vLLM integration (BAAI, Apache-2.0). The model
itself is vLLM's stock Qwen3 implementation.

    xr-u1-vllm-patch            # apply (backs up the original files first)
    xr-u1-vllm-patch --check    # report whether the installed vLLM is patched
    xr-u1-vllm-patch --revert   # restore the backup
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REQUIRED_VLLM = "0.11.0"
PATCH_DIR = Path(__file__).resolve().parent / "patches"
BACKUP_NAME = ".xr_u1_patch_backup"
STAMP_NAME = ".xr_u1_patch.json"


def vllm_root() -> Path:
    try:
        import importlib.metadata as md

        version = md.version("vllm")
    except Exception:
        sys.exit("vllm is not installed: pip install vllm==0.11.0")
    if version != REQUIRED_VLLM:
        sys.exit(f"vLLM {REQUIRED_VLLM} is required, found {version}")
    import importlib.util

    spec = importlib.util.find_spec("vllm")
    return Path(spec.origin).parent


def patches() -> list[tuple[Path, str]]:
    """(patch file, target path relative to the vllm package)."""
    out = []
    for p in sorted(PATCH_DIR.glob("*.patch")):
        header = next(line for line in p.read_text().splitlines() if line.startswith("+++ b/vllm/"))
        out.append((p, header.split()[1][len("b/vllm/"):]))
    return out


def _digest() -> str:
    h = hashlib.sha256()
    for p, _ in patches():
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def status(root: Path) -> str:
    stamp = root / STAMP_NAME
    if stamp.exists():
        info = json.loads(stamp.read_text())
        return "patched" if info.get("digest") == _digest() else "patched-outdated"
    if (root / "v1/core/sched/batch_scheduler.py").exists():
        return "foreign"  # another (e.g. U0 / Emu3.5) patch set is installed
    return "clean"


def _patch(patch_file: Path, cwd: Path, *extra: str) -> subprocess.CompletedProcess:
    with open(patch_file) as f:
        return subprocess.run(["patch", "-p1", "--forward", "--no-backup-if-mismatch", *extra], cwd=cwd, stdin=f,
                              capture_output=True, text=True)


def apply(root: Path) -> None:
    st = status(root)
    if st == "patched":
        print(f"[xr_u1] vLLM at {root} is already patched")
        return
    if st == "patched-outdated":  # an older xr_u1 patch set: restore the originals, then apply this one
        print("[xr_u1] replacing an older xr_u1 patch set")
        revert(root)
        st = status(root)
    if st != "clean":
        sys.exit(f"[xr_u1] vLLM at {root} is in state {st!r}; run --revert or reinstall vllm=={REQUIRED_VLLM} first")
    site = root.parent
    for p, _ in patches():  # dry run everything before touching files
        r = _patch(p, site, "--dry-run")
        if r.returncode != 0:
            sys.exit(f"[xr_u1] {p.name} does not apply cleanly:\n{r.stdout}{r.stderr}")
    backup = root / BACKUP_NAME
    backup.mkdir(exist_ok=True)
    created = []
    for _, rel in patches():
        src = root / rel
        if src.exists():
            dst = backup / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        else:
            created.append(rel)
    for p, _ in patches():
        r = _patch(p, site)
        if r.returncode != 0:
            sys.exit(f"[xr_u1] failed on {p.name}:\n{r.stdout}{r.stderr}\nrun --revert")
    (root / STAMP_NAME).write_text(json.dumps({"digest": _digest(), "created": created}))
    print(f"[xr_u1] patched {len(patches())} files in {root}")


def revert(root: Path) -> None:
    stamp, backup = root / STAMP_NAME, root / BACKUP_NAME
    if not stamp.exists():
        sys.exit("[xr_u1] no xr_u1 patch record found")
    for rel in json.loads(stamp.read_text()).get("created", []):
        (root / rel).unlink(missing_ok=True)
    for f in backup.rglob("*"):
        if f.is_file():
            shutil.copy2(f, root / f.relative_to(backup))
    shutil.rmtree(backup)
    stamp.unlink()
    print(f"[xr_u1] restored original vLLM files in {root}")


def ensure_patched() -> None:
    """Raise with a helpful message unless the installed vLLM carries this patch set."""
    root = vllm_root()
    st = status(root)
    if st != "patched":
        raise RuntimeError(f"vLLM at {root} is {st!r}; run `xr-u1-vllm-patch` to apply the U1 patches")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--revert", action="store_true")
    a = ap.parse_args(argv)
    root = vllm_root()
    if a.check:
        print(f"{root}: {status(root)}")
    elif a.revert:
        revert(root)
    else:
        apply(root)


if __name__ == "__main__":
    main()
