"""Download and verify the BONES-SEED G1 source archive."""
import hashlib
import json
from pathlib import Path

from huggingface_hub import get_token, snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "training" / "data_sources.json").read_text(encoding="utf-8"))["bones_seed"]
    token = get_token()
    if not token:
        raise SystemExit("Sign in to Hugging Face with an account approved for BONES-SEED.")
    staging = ROOT / "data" / "raw" / "bones-seed"
    snapshot_download(
        manifest["repo"], revision=manifest["revision"], repo_type="dataset", token=token,
        allow_patterns=manifest["files"], local_dir=staging, max_workers=4,
    )
    archive = staging / "g1.tar.gz"
    if archive.stat().st_size != manifest["bytes"]:
        raise ValueError("BONES-SEED G1 archive size differs from the original.")
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != manifest["sha256"]:
        raise ValueError("BONES-SEED G1 SHA-256 differs from the original.")
    receipt = ROOT / "data" / "bones_download.json"
    temporary = receipt.with_suffix(".tmp")
    manifest["archive"] = str(archive)
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(receipt)
    print("BONES_G1_ARCHIVE_VERIFIED", manifest["revision"], archive.stat().st_size, actual)


if __name__ == "__main__":
    main()
