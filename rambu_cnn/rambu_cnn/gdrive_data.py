"""Unduh dataset (zip) dari link Google Drive publik, lalu ekstrak ke folder data.

Butuh: pip install gdown
Link Drive harus berbagi "Siapa saja yang memiliki link" (Anyone with the link).
"""
import tempfile
import zipfile
from pathlib import Path

MARKER = ".gdrive_ok"


def _safe_extract(zf: zipfile.ZipFile, dest: Path):
    """Ekstrak dengan pengecekan path (cegah zip-slip)."""
    dest = dest.resolve()
    for m in zf.infolist():
        target = (dest / m.filename).resolve()
        if dest not in target.parents and target != dest:
            raise ValueError(f"Entri zip tidak aman: {m.filename}")
    zf.extractall(dest)


def ensure_dataset(url_or_id: str, dest_dir, force: bool = False) -> Path:
    """Pastikan dataset ada di dest_dir. Unduh + ekstrak jika belum ada.

    url_or_id: link share Drive (…/file/d/<ID>/view, …?id=<ID>) atau ID file saja.
    """
    import gdown

    dest = Path(dest_dir)
    marker = dest / MARKER
    if marker.exists() and not force:
        return dest

    url_or_id = url_or_id.strip()
    if not url_or_id:
        raise ValueError("Link Google Drive kosong.")
    url = url_or_id if url_or_id.startswith("http") else f"https://drive.google.com/uc?id={url_or_id}"

    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "dataset.zip"
        out = gdown.download(url=url, output=str(zip_path), quiet=True, fuzzy=True)
        if out is None or not zip_path.exists():
            raise RuntimeError("Unduhan gagal. Pastikan link dibagikan ke 'Siapa saja yang memiliki link'.")
        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError("File yang terunduh bukan zip valid (mungkin halaman izin/kuota Drive).")
        with zipfile.ZipFile(zip_path) as zf:
            _safe_extract(zf, dest)

    marker.write_text("ok")
    return dest
