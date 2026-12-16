"""Check the downloaded v11 package using SHA256SUMS; standard library only."""
import hashlib
from pathlib import Path

if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    count = 0
    for line in (root / 'SHA256SUMS.txt').read_text().splitlines():
        expected, name = line.split('  ', 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Package checksum mismatch: {name}')
        count += 1
    print(f'R27_V11_PACKAGE_OK {count} files')
