"""Get the competition files and put them in data/."""
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

from .paths import DATA, NEEDED, ROOT


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def check_files():
    known = json.loads((ROOT / "files.json").read_text())
    bad = []
    for path in NEEDED:
        name = path.relative_to(DATA).as_posix()
        if not path.exists():
            bad.append(f"missing: {name}")
        elif sha256(path) != known[name]:
            bad.append(f"different from the file we used: {name}")
        else:
            print("ok", name)
    if bad:
        raise SystemExit("\n".join(bad))


def copy_needed(folder):
    # the zip can have one more folder on top, so just search by name
    for path in NEEDED:
        found = [f for f in Path(folder).rglob(path.name) if f.parent.name == path.parent.name]
        if found and found[0].resolve() != path.resolve():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(found[0], path)


def download(source):
    """source = link from the organizers, or a zip / folder you already have"""
    DATA.mkdir(exist_ok=True)
    tmp = DATA / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    if source.startswith("http"):
        if "drive.google.com" in source:
            import gdown

            if "/folders/" in source:
                gdown.download_folder(source, output=str(tmp / "drive"))
            else:
                gdown.download(source, str(tmp / "data.zip"), fuzzy=True)
        else:
            urllib.request.urlretrieve(source, tmp / "data.zip")
        folder = tmp
    else:
        folder = Path(source)
        if not folder.exists():
            raise SystemExit(f"can't find {source}")

    zips = [folder] if folder.is_file() else list(folder.rglob("*.zip"))
    for k, z in enumerate(zips):
        with zipfile.ZipFile(z) as f:
            f.extractall(tmp / f"unzip{k}")
    if folder.is_dir():
        copy_needed(folder)
    if zips:
        copy_needed(tmp)
    shutil.rmtree(tmp)
    check_files()
