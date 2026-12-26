"""Build the public explorer from reviewed fixtures, without accessing a network."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prefillscope.explorer import render


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for page, names, other, label in [
        ("index.html", ("ollama", "llamacpp"), "cpu.html", "Compare NumPy decode modes"),
        ("cpu.html", ("numpy-full", "numpy-kv"), "index.html", "Compare local inference servers"),
    ]:
        runs = [json.loads((ROOT / "benchmarks" / (name + ".json")).read_text()) for name in names]
        links = (f'<p><a href="{other}">{label} →</a> · '
                 '<a href="https://github.com/TaimoorKhan10/prefillscope/blob/main/BENCHMARKS.md" '
                 'rel="noreferrer">Method and raw data</a></p>')
        html = render(runs).replace("<noscript>", links + "<noscript>", 1)
        (directory / page).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
