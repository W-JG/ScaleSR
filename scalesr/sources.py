from pathlib import Path

from huggingface_hub import snapshot_download


DEFAULT_MODEL = "wangjg333/ScaleSR/ScaleSR-Full"
REVISIONS = {
    "wangjg333/ScaleSR": "main",
    "sensenova/SenseNova-U1.5-8B-MoT": "a2462cc1b549bace2c0896143bbbcbb3fa217c76",
}


def resolve_source(source):
    path = Path(source).expanduser()
    if path.exists():
        return path
    owner, _, rest = str(source).partition("/")
    name, _, folder = rest.partition("/")
    repository = f"{owner}/{name}"
    revision = REVISIONS.get(repository)
    if revision is None:
        raise ValueError(f"{source} is neither a local path nor a Hub repository of this release")
    patterns = f"{folder}/*" if folder else None
    return Path(snapshot_download(repository, revision=revision, allow_patterns=patterns)) / folder
