import os
import tempfile
from pathlib import Path

from config import HEX_CHARS


def atomic_write(filepath: str | Path, write_fn):
    """Garantiza la integridad del archivo escribiendo en un archivo temporal antes de reemplazarlo."""
    filepath = Path(filepath)
    dir_name = filepath.parent
    dir_name.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("wb", delete=False, dir=dir_name) as tf:
        temp_name = tf.name
        write_fn(tf)

    os.replace(temp_name, filepath)

    # def get_file_hash(image_path: str) -> str:
    """Obtiene el hash SHA256 del nombre de archivo si ya lo es, o lo calcula en disco."""


#    path = Path(image_path)
#   stem = path.stem
#  if len(stem) == 64 and all(c in "0123456789abcdefABCDEF" for c in stem):
#     return stem.lower()

# sha256 = hashlib.sha256()
# with open(path, "rb") as f:
#   for chunk in iter(lambda: f.read(4096), b""):
#      sha256.update(chunk)
# return sha256.hexdigest()


def is_valid_hex_hash(s: str) -> bool:
    """Verifica si la cadena es un hash hexadecimal válido para Hydrus."""
    return len(s) in (32, 64, 128) and set(s).issubset(HEX_CHARS)


def chunk_list(data: list, size: int):
    for i in range(0, len(data), size):
        yield data[i : i + size]
