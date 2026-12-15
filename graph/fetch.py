"""Explicitly fetch the pinned lexical inputs; never replace existing data."""
import json
from pathlib import Path
from urllib.request import urlopen

from build import ROOT, checksum


def main():
    manifest = json.loads((Path(__file__).parent / 'sources.json').read_text())
    for entry in manifest['files']:
        path = (ROOT / entry['path']).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError('Source paths must remain in the repository')
        if path.exists():
            if checksum(path) != entry['sha256']:
                raise ValueError(f'Existing source checksum differs: {path}')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(path.suffix + '.part')
            with urlopen(entry['url'], timeout=120) as response, partial.open('xb') as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if checksum(partial) != entry['sha256']:
                raise ValueError(f'Download checksum mismatch; retained for inspection: {partial}')
            partial.rename(path)
        print(f'Verified {entry["path"]}', flush=True)


if __name__ == '__main__':
    main()
