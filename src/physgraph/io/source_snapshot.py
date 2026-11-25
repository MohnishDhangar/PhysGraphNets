"""Small, checksummed source snapshots for experiments with uncommitted code."""
import hashlib
from pathlib import Path
import zipfile

from physgraph.io.manifest import environment_manifest


def snapshot_source(destination):
    root = Path(__file__).resolve().parents[3]
    environment = environment_manifest()
    path = Path(destination)
    with zipfile.ZipFile(path, mode='x', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in environment['source_hash_files']:
            archive.write(root/relative, arcname=relative)
    return {'source_archive': path.name, 'source_archive_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'launch_source_sha256': environment['source_sha256'], 'launch_revision': environment['code_revision']}
