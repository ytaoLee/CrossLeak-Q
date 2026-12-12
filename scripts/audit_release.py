"""Check the complete release tree and Git index for excluded or sensitive content."""

from pathlib import Path
import ast
import hashlib
import json
import re
import subprocess


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    excluded_names = {
        "baselines",
        "old",
        "tmp",
        "backup",
        "drafts",
        "data",
        "datasets",
        "cache",
        ".cache",
    }
    binary_suffixes = {
        ".zip",
        ".7z",
        ".pdf",
        ".docx",
        ".pptx",
        ".npy",
        ".npz",
        ".pkl",
        ".pickle",
        ".fvecs",
        ".ivecs",
        ".pt",
        ".pth",
        ".jsonl",
        ".pyc",
    }
    # Assemble patterns so the audit does not match its own source literals.
    forbidden = [
        re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:" + r"[\\/]"),
        re.compile(r"/" + r"(?:Users|home)/[^\s]+"),
        re.compile(r"\bv" + r"[1-4](?:\.\d+|_\d+)?\b", re.I),
        re.compile(r"Plan" + r"\s+C\b", re.I),
        re.compile(r"(?:from|import)\s+" + r"baselines\b"),
        re.compile(r"def\s+(?:run_sleak|run_mirage|run_alert|run_remin)"),
        re.compile(r"gh" + r"[pousr]_[A-Za-z0-9]{30,}"),
        re.compile(r"github" + r"_pat_[A-Za-z0-9_]{30,}"),
        re.compile(r"BEGIN\s+(?:RSA\s+|OPENSSH\s+)?" + r"PRIVATE KEY"),
        re.compile(r"AKIA" + r"[A-Z0-9]{16}"),
    ]
    terms = ["v" + str(number) for number in range(1, 5)] + [
        "formal" + r"\s*v", "rou" + "nd2", "rou" + "nd-2",
        "re" + "run", "re" + "-run", "re" + "pair",
        "re" + "view_changes", "887" + "7d91", "995" + "96ea",
        "cab" + "a48f6", "private" + "_backup", "tdsc" + "_1",
    ]
    release_terms = re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.I)
    readme_terms = re.compile(
        r"rou" + r"nd-?2|revi" + r"sion|ad" + r"ded|fi" + r"xed", re.I
    )
    excluded_imports = {
        "baselines", "passive_" + "adaptations", "benchmark_" + "revision",
        "rou" + "nd2_revision", "run_main_" + "benchmark",
    }
    forbidden.extend([
        re.compile(r"def\s+(?:predict_sleak|predict_mirage|predict_remin|alert_features|alert_probabilities)"),
    ])
    failures = []
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ".git" in relative.parts:
            continue
        if path.is_symlink():
            failures.append(f"symbolic link: {relative}")
            continue
        if not path.is_file():
            continue
        files.append(path)
        if any(
            part.lower() in excluded_names
            for part in relative.parts
        ):
            failures.append(f"excluded path: {relative}")
        if path.suffix.lower() in binary_suffixes or path.stat().st_size > 1_000_000:
            failures.append(f"excluded type or large file: {relative}")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeError:
            failures.append(f"non-UTF-8 content: {relative}")
            continue
        if release_terms.search(text):
            failures.append(f"release vocabulary in {relative}")
        if relative.as_posix() == "README.md" and readme_terms.search(text):
            failures.append("README vocabulary")
        for pattern in forbidden:
            if pattern.search(text):
                failures.append(f"disallowed content in {relative}: {pattern.pattern}")
        if path.suffix == ".py":
            tree = ast.parse(text, relative.as_posix())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    imports = [node.module or ""]
                elif isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                else:
                    continue
                if any(module.split(".")[0] in excluded_imports for module in imports):
                    failures.append(f"excluded import in {relative}")
            compile(tree, relative.as_posix(), "exec")
    tracked = []
    if (root / ".git").exists():
        tracked = (
            subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
            .decode()
            .split("\0")
        )
        tracked = [name for name in tracked if name]
        for name in tracked:
            if not (root / name).is_file():
                failures.append(f"missing tracked file: {name}")
                continue
            staged = subprocess.check_output(["git", "show", f":{name}"], cwd=root)
            working = (root / name).read_bytes()
            if staged.replace(b"\r\n", b"\n") != working.replace(b"\r\n", b"\n"):
                failures.append(
                    f"staged content differs from audited working file: {name}"
                )
        if not tracked:
            failures.append("Git index is empty")
    provenance = json.loads((root / "SOURCE_PROVENANCE.json").read_text(encoding="utf-8"))
    expected = set(tracked or [path.relative_to(root).as_posix() for path in files])
    expected.discard("SOURCE_PROVENANCE.json")
    byte_hashes = provenance["release_files_sha256"]
    normalized_hashes = provenance["git_blob_content_sha256"]
    if set(byte_hashes) != expected or set(normalized_hashes) != expected:
        failures.append("provenance file coverage differs from release tree")
    for name in expected:
        path = root / name
        if not path.is_file():
            continue
        raw = path.read_bytes()
        normalized = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        if normalized != normalized_hashes.get(name):
            failures.append(f"normalized content hash differs: {name}")
        if hashlib.sha256(raw).hexdigest() != byte_hashes.get(name) and normalized != normalized_hashes.get(name):
            failures.append(f"file content differs: {name}")
    if failures:
        print("FAIL release audit:\n" + "\n".join(failures))
        return 1
    print(
        f"PASS release audit | files={len(files)} | tracked={len(tracked)} | "
        f"source_bytes={sum(path.stat().st_size for path in files)} | no excluded content"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
