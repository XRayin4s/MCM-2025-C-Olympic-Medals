"""Download the five original COMAP tables without overwriting different data."""
from pathlib import Path
import hashlib
import io
import json
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://www.contest.comap.com/undergraduate/contests/mcm/contests/2025/problems/2025_Problem_C_Data.zip'
TABLES = {'data_dictionary.csv', 'summerOly_athletes.csv', 'summerOly_hosts.csv',
          'summerOly_medal_counts.csv', 'summerOly_programs.csv'}


def extract(payload):
    destination = ROOT / 'data/official'
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        tables = {Path(n).name: archive.read(n) for n in archive.namelist()
                  if Path(n).name in TABLES}
    if set(tables) != TABLES:
        raise ValueError('Official archive does not contain all five expected tables')
    for name, content in tables.items():
        target = destination / name
        if target.exists() and target.read_bytes() != content:
            raise FileExistsError(f'Refusing to overwrite different data: {target}')
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        (destination / name).write_bytes(content)
    manifest = {'source_url': URL, 'archive_sha256': hashlib.sha256(payload).hexdigest(),
                'files': {n: {'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()}
                          for n, v in sorted(tables.items())}}
    (destination / 'source.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    with urllib.request.urlopen(URL, timeout=120) as response:
        print(json.dumps(extract(response.read()), indent=2))
