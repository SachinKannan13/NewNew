from pathlib import Path


def load_documents(root: str | Path) -> list[dict]:
    base = Path(root)
    if not base.exists() or not base.is_dir():
        return []

    docs = []
    for path in base.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".txt", ".md", ".rst"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            continue
        if not text:
            continue
        docs.append({"id": str(path), "text": text, "source": str(path)})
    return docs
