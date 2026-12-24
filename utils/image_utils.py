import os

from PIL import Image, ImageOps

from config import IMAGE_SIZE


class ImageManager:
    def __init__(self, folder_path):
        self.folder = folder_path
        self.cache = {}
        self._metadata_cache = {}

    def load(self, name):
        if name not in self.cache:
            img = Image.open(self.folder / name).convert("RGB")
            self.cache[name] = ImageOps.contain(img, IMAGE_SIZE)
        return self.cache[name]

    def get_metadata_str(self, name: str) -> str:
        """Obtiene y formatea las dimensiones, ratio y peso del archivo."""
        # Si quisieras optimizar al máximo, podés guardar este string en un diccionario
        # caché la primera vez que se consulta, igual que hacés con las imágenes cargadas.
        filepath = self.folder / name

        # 1. Peso del archivo
        size_bytes = os.path.getsize(filepath)
        if size_bytes >= 1024 * 1024:
            size_str = f"{size_bytes / (1024 * 1024):.1f} MB"
        else:
            size_str = f"{size_bytes / 1024:.0f} KB"

        # 2. Dimensiones
        with Image.open(filepath) as img:
            w, h = img.size

        # 3. Aspect Ratio
        r = w / h
        if abs(r - 16 / 9) < 0.05:
            ar_str = "16:9"
        elif abs(r - 16 / 10) < 0.05:
            ar_str = "16:10"
        elif abs(r - 3 / 2) < 0.05:
            ar_str = "3:2"  # Horizontal fotográfico
        elif abs(r - 4 / 3) < 0.05:
            ar_str = "4:3"
        elif abs(r - 1.0) < 0.05:
            ar_str = "1:1"
        elif abs(r - 3 / 4) < 0.05:
            ar_str = "3:4"
        elif abs(r - 2 / 3) < 0.05:
            ar_str = "2:3"  # Vertical fotográfico
        elif abs(r - 9 / 16) < 0.05:
            ar_str = "9:16"
        else:
            ar_str = f"{r:.2f}:1"

        # 6. Guardado en caché y retorno
        result = f"{w}x{h} ({ar_str}) | {size_str}"
        self._metadata_cache[name] = result
        return result
