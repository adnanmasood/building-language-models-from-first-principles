"""Freeze the four aligned original FLORES-200 dev files; no training use."""
import hashlib
import json
from pathlib import Path
import tarfile
ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ['eng_Latn', 'arb_Arab', 'urd_Arab', 'zho_Hans']


def main():
    archive = ROOT / 'data/cache/flores200_dataset.tar.gz'
    destination = ROOT / 'data/part07-language-audit'
    destination.mkdir(parents=True, exist_ok=True)
    records = {}
    with tarfile.open(archive) as tar:
        for language in LANGUAGES:
            matches = [m for m in tar.getmembers() if m.name.endswith('/dev/' + language + '.dev')]
            if len(matches) != 1 or not matches[0].isfile() or matches[0].size > 2_000_000:
                raise ValueError('unexpected FLORES dev member')
            raw = tar.extractfile(matches[0]).read()
            lines = raw.decode('utf-8').splitlines()
            if len(lines) != 997 or any(not line for line in lines):
                raise ValueError('expected all 997 nonempty aligned dev sentences')
            path = destination / f'{language}.dev'
            if path.exists() and path.read_bytes() != raw:
                raise ValueError('refusing to replace frozen FLORES input')
            path.write_bytes(raw)
            records[language] = {'sentences': len(lines), 'file_sha256': hashlib.sha256(raw).hexdigest(),
                'source_bytes_excluding_line_separators': sum(len(line.encode()) for line in lines),
                'unicode_codepoints_excluding_line_separators': sum(map(len, lines))}
    manifest = {'dataset': 'FLORES-200 original release', 'split': 'dev', 'languages': records,
                'source_url': 'https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz',
                'documentation': 'https://github.com/facebookresearch/flores/tree/main/flores200',
                'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                'license': 'CC-BY-SA-4.0', 'selection': 'all 997 aligned dev sentences in original line order',
                'use': 'tokenizer compression audit only; never model or tokenizer training',
                'text_handling': 'no normalization; remove file line separators; preserve sentence contents'}
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
