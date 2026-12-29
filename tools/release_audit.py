"""Check the Git index before publishing. No network or third-party packages.

Stage the intended snapshot, then run python tools/release_audit.py [--dev].
This checks indexed blobs, including unchanged files. It does not inspect
history, unstaged changes, or establish redistribution rights.
"""

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys


BLOCKED = set("""
.sources .tools .venv .mapenv .ssh .aws .git __pycache__ .pytest_cache
data logs runs outputs patches ue_private private secrets credentials
unrealengine ue4-carla-physics node_modules vendor binaries intermediate
""".split())
PUBLIC_ONLY_BLOCKED = {"internal", "dev", "experiments", "scratch", "drafts"}
RESTRICTED = set("""
.uasset .umap .pak .ucas .utoc .ubulk .uexp .uproject .uplugin .xodr .fbx
.obj .ply .pcd .stl .glb .gltf .onnx .pt .pth .ckpt .safetensors .pkl
.pickle .npy .npz .dll .lib .exe .pyd .so .a .o .bin .dat .dylib .pdb
.zip .tar .gz .xz .7z .rar .whl .pyc .patch .diff .pem .key .pfx .p12
""".split())
NOTICES = {"third_party/carla.txt", "third_party/physx-3.4.txt",
           "third_party/readme.md"}
TOKEN = re.compile(
    rb"(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    rb"|(?:AKIA|ASIA)[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{24,}"
    rb"|xox[baprs]-[A-Za-z0-9-]{12,}|glpat-[A-Za-z0-9_-]{16,}"
    rb"|-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
    rb"|(?i:https?://[^\s/@]+:[^\s/@]+@|bearer\s+[\w.~+/-]{16,})"
    rb"|(?i:\b(?:password|passwd|api[_-]?key|access[_-]?token|token|"
    rb"client[_-]?secret|secret[_-]?key|github_token|gh_token)"
    rb"""['"]?\s*[:=](?!=)\s*['"]?(?!\+\+)[\w./+=~-]{12,}(?![\w./+=~(-])))"""
)
HOME = re.compile(rb"(?i)(?:[a-z]:[/\\]+users[/\\]+|/(?:home|users)/)[\w.-]+")
COPYRIGHT = re.compile(rb"(?i)copyright[^\r\n]{0,70}epic\s+games|nvidia\s+confidential")


def label(path):
    """Hide unsafe names too, using a stable ID to locate them locally."""
    if (not re.fullmatch(rb"[a-zA-Z0-9_./+-]{1,180}", path)
            or TOKEN.search(path) or HOME.search(path)
            or re.search(rb"(?i)secret|password|credential|token|[0-9]{9,}", path)):
        return "path-sha256-" + hashlib.sha256(path).hexdigest()[:12]
    return path.decode("ascii")


def path_checks(path, dev):
    name = path.decode("utf-8", "replace").replace("\\", "/").lower()
    parts = name.split("/")
    leaf = parts[-1]
    if any(p in BLOCKED or p.startswith(("build-", ".presentation-"))
           or p == "build" for p in parts[:-1]):
        yield "internal directory"
    if not dev and (PUBLIC_ONLY_BLOCKED.intersection(parts[:-1])
                    or leaf == "progress.md"):
        yield "development material"
    if ("third_party" in parts and name not in NOTICES
            or Path(leaf).suffix in RESTRICTED
            or leaf.startswith(("calibrated-mkz", ".env", "id_rsa", "id_ed25519"))
            or leaf in {".netrc", ".npmrc", ".gitmodules", "credentials.json"}):
        yield "restricted file"
    if TOKEN.search(path) or HOME.search(path):
        yield "sensitive path"


def content_checks(data):
    if b"\0" in data:
        yield "binary"
        return
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        yield "non-UTF-8 or binary"
        return
    if data.startswith(b"version https://git-lfs.github.com/spec/"):
        yield "uninspected LFS object"
    for rule, reason in ((TOKEN, "possible credential"), (HOME, "user home"),
                         (COPYRIGHT, "review upstream source")):
        match = rule.search(data)
        if match:
            yield "{} at line {}".format(reason, 1 + data.count(b"\n", 0, match.start()))


def audit(root, dev, limit):
    os.environ["GIT_NO_LAZY_FETCH"] = "1"
    git = ["git", "--no-replace-objects", "-C", str(root)]
    listing = subprocess.check_output(
        git + ["ls-files", "-z", "--stage", "--full-name"], stderr=subprocess.DEVNULL)
    if not listing:
        print("Empty index. Stage the intended release first.", file=sys.stderr)
        return 2
    count = failures = 0
    with subprocess.Popen(git + ["cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            for record in listing.rstrip(b"\0").split(b"\0"):
                meta, path = record.split(b"\t", 1)
                mode, oid, stage = meta.split()
                count += 1
                issues = list(path_checks(path, dev))
                if stage != b"0" or mode not in (b"100644", b"100755"):
                    issues.append("unmerged entry, symlink or submodule")
                else:
                    proc.stdin.write(oid + b"\n")
                    proc.stdin.flush()
                    header = proc.stdout.readline().split()
                    if len(header) != 3 or header[:2] != [oid, b"blob"]:
                        raise ValueError("unavailable blob")
                    size = int(header[2])
                    if size > limit:
                        issues.append("oversize")
                        while size:
                            chunk = proc.stdout.read(min(size, 65536))
                            if not chunk:
                                raise EOFError
                            size -= len(chunk)
                    else:
                        issues.extend(content_checks(proc.stdout.read(size)))
                    if proc.stdout.read(1) != b"\n":
                        raise EOFError
                if issues:
                    failures += 1
                    print("{}  {}".format(label(path), ", ".join(issues)))
        finally:
            proc.stdin.close()
            proc.stdout.close()
    if proc.returncode:
        raise ValueError("git failed")
    print("{} index entries checked, {} flagged".format(count, failures))
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Git working tree")
    parser.add_argument("--dev", action="store_true",
                        help="allow development notes and experimental directories")
    parser.add_argument("--max-bytes", type=int, default=2 * 1024 * 1024)
    args = parser.parse_args()
    if args.max_bytes < 1:
        parser.error("--max-bytes must be positive")
    try:
        return audit(args.root, args.dev, args.max_bytes)
    except (OSError, EOFError, ValueError, subprocess.SubprocessError):
        print("Could not verify the entire Git index. Check Git and local objects.",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
