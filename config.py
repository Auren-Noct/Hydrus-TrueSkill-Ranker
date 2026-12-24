import re
import string
from pathlib import Path

# Constantes de archivos y rutas de persistencia:
# Ruta raíz del proyecto (un nivel arriba de config.py o la propia raíz)
BASE_DIR = Path(__file__).resolve().parent

# Directores de entrada/salida globales
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

# Asegurar que existan al iniciar
INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Archivos de datos
FILE_DUELS_HISTORY = BASE_DIR / "duels_history.json"
FILE_GLOBAL_TAGS = BASE_DIR / "global_tag_ratings.json"
FILE_GLOBAL_IMAGES = BASE_DIR / "global_image_ratings.json"

# Parámetros del motor TrueSkill y duelos
BASE_MU = 25.0  # Media inicial del entorno TrueSkill
BETA = 25.0 / 6.0
TAG_WEIGHT_FACTOR = 0.20  # Peso individual de cada etiqueta en el equipo TrueSkill
DRAW_PROBABILITY = 0.08
MAX_RECENT_MATCHES = 40
AUTO_SAVE_INTERVAL = 10

# Parámetros de UI y procesamiento
IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp", ".webp"]
IMAGE_SIZE = (1280, 960)
NAMESPACES_BASURA = ("page:", "title:", "meta:")
PATRON_POPULARIDAD = re.compile(
    r".*\d+(?:\+?\s*users|\+?\s*bookmarks|users入り)$", re.IGNORECASE
)
CHUNK_SIZE = 250  # Límite seguro por petición a la API
HEX_CHARS = set(string.hexdigits)
