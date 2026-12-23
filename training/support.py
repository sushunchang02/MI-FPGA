import csv, json, hashlib, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get('MI_CACHE', ROOT/'work/cache'))
OUT = Path(os.environ.get('MI_OUT', ROOT/'work'))

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def file(path, text):
    if path.exists() and path.read_text(encoding='utf8') != text:
        raise RuntimeError(f'Configuration differs in {path}. Use a fresh MI_OUT.')
    path.write_text(text, encoding='utf8')

def put(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf8')
    tmp.replace(path)

def table(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
