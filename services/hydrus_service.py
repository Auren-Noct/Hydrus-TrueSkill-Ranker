from pathlib import Path

import hydrus_api  # type: ignore

from config import (
    NAMESPACES_BASURA,
    PATRON_POPULARIDAD,
)

# =========================================================
# LECTURA Y CONEXIÓN BATCH CON HYDRUS
# =========================================================
KEY_PATH = Path("./ACCESS_KEY")


def init_hydrus_client(key_path: Path = KEY_PATH) -> hydrus_api.Client | None:
    if not key_path.exists():
        print(f"⚠️ No se encontró el archivo {key_path}")
        return None

    try:
        api_key = key_path.read_text().strip()
        if not api_key:
            print(f"⚠️ El archivo {key_path} está vacío.")
            return None

        return hydrus_api.Client(api_key)

    except PermissionError:
        print(f"⚠️ Sin permisos para leer {key_path}.")
        return None
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ Error al conectar o instanciar el cliente de Hydrus: {e}")
        return None


def tags_from_file_meta(file_meta: dict) -> list[str]:
    tag_repos = file_meta.get("tags", {})
    tags = set()

    for repo in tag_repos.values():
        if repo.get("display_tags") is not None:
            for status in [
                str(hydrus_api.TagStatus.CURRENT.value),
                str(hydrus_api.TagStatus.PENDING.value),
            ]:
                if status in repo["display_tags"]:
                    for tag in repo["display_tags"][status]:
                        tag_lower = tag.lower()
                        if tag_lower.startswith(
                            NAMESPACES_BASURA
                        ) or PATRON_POPULARIDAD.match(tag_lower):
                            continue
                        tags.add(tag)

    return list(tags)


def fetch_hydrus_tags_for_images(image_names: list[str]) -> dict[str, list[str]]:
    key_path = Path("./ACCESS_KEY")
    if not key_path.exists():
        print("⚠️ No se encontró ACCESS_KEY. Operando sin tags.")
        return {img: [] for img in image_names}

    api_key = key_path.read_text().strip()
    client = hydrus_api.Client(api_key)
    image_tags = {img: [] for img in image_names}

    hashes = [Path(img).stem for img in image_names]

    try:
        meta_response = client.get_file_metadata(hashes=hashes)
        metadata_list = meta_response.get("metadata", [])

        meta_by_hash = {
            meta.get("hash"): meta for meta in metadata_list if "hash" in meta
        }

        for img_name in image_names:
            file_hash = Path(img_name).stem
            if file_hash in meta_by_hash:
                # Convertimos los espacios de Hydrus a guiones bajos para homogeneizar
                raw_tags = tags_from_file_meta(meta_by_hash[file_hash])
                image_tags[img_name] = [t.replace(" ", "_") for t in raw_tags]

    except Exception as e:  # noqa: BLE001
        print(f"❌ Error durante la consulta masiva en Hydrus: {e}")

    return image_tags
