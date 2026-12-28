"""Download (once) and load the NLTK movie_reviews corpus: 1000 positive, 1000 negative."""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/"
       "packages/corpora/movie_reviews.zip")


def load_reviews(data_dir: Path = Path("data")):
    """Return (texts, labels), where label 1 means positive."""
    root = data_dir / "movie_reviews"
    if not root.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(data_dir)
    texts, labels = [], []
    for label, folder in enumerate(("neg", "pos")):
        for path in sorted((root / folder).glob("*.txt")):
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
            labels.append(label)
    return texts, labels
