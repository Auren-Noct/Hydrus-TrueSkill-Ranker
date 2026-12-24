import json
from pathlib import Path

from config import (
    CHUNK_SIZE,
    FILE_DUELS_HISTORY,
    FILE_GLOBAL_IMAGES,
    FILE_GLOBAL_TAGS,
)
from services.hydrus_service import init_hydrus_client, tags_from_file_meta
from utils.file_utils import atomic_write, chunk_list, is_valid_hex_hash


def purge_database() -> None:
    client = init_hydrus_client()
    if not client:
        print("❌ No se pudo inicializar el cliente de Hydrus. Abortando purga.")
        return

    valid_hashes: set[str] = set()
    active_tags_in_use: set[str] = set()
    hash_to_current_tags: dict[str, list[str]] = {}

    # ----------------------------------------------------
    # 1. PURGA DE IMÁGENES HUÉRFANAS Y RECOLECCIÓN DE TAGS
    # ----------------------------------------------------
    if Path(FILE_GLOBAL_IMAGES).exists():
        with open(FILE_GLOBAL_IMAGES, "r", encoding="utf-8") as f:
            imgs_data = json.load(f)

        raw_keys = [k for k in imgs_data if k != "_metadata"]
        hash_to_keys: dict[str, list[str]] = {}
        invalid_format_count = 0

        for k in raw_keys:
            stem_hash = Path(k).stem.lower()
            if is_valid_hex_hash(stem_hash):
                hash_to_keys.setdefault(stem_hash, []).append(k)
            else:
                invalid_format_count += 1

        all_hashes = list(hash_to_keys.keys())
        print(f"🔍 Verificando {len(all_hashes)} imágenes únicas en Hydrus...")
        if invalid_format_count > 0:
            print(
                f"⚠️ Se descartaron {invalid_format_count} entradas con nombres/hashes inválidos."
            )

        try:
            for chunk in chunk_list(all_hashes, CHUNK_SIZE):
                meta_res = client.get_file_metadata(hashes=chunk)
                metadata_list = meta_res.get("metadata", [])

                for item in metadata_list:
                    if not item.get("file_id"):
                        continue

                    h = item.get("hash", "").lower()
                    is_trashed = item.get("is_trashed", False)
                    is_deleted = item.get("is_deleted", False)

                    if h and not is_trashed and not is_deleted:
                        valid_hashes.add(h)

                        # Extraemos tags actuales (incluyendo resolución visual de Hydrus)
                        extracted_tags = tags_from_file_meta(item)

                        # Normalizamos espacios a guiones bajos para consistencia global
                        normalized_tags = [t.replace(" ", "_") for t in extracted_tags]
                        hash_to_current_tags[h] = normalized_tags

                        for tag in normalized_tags:
                            active_tags_in_use.add(tag.strip().lower())

        except Exception as e:  # noqa: BLE001
            print(f"❌ Error al consultar metadatos en Hydrus: {e}")
            return

        cleaned_imgs = {}
        if "_metadata" in imgs_data:
            cleaned_imgs["_metadata"] = imgs_data["_metadata"]

        for h in valid_hashes:
            if h in hash_to_keys:
                for original_key in hash_to_keys[h]:
                    cleaned_imgs[original_key] = imgs_data[original_key]

        purged_count = len(imgs_data) - len(cleaned_imgs)
        print(
            f"🧹 Imágenes purgadas: {purged_count} (Restantes: {len(cleaned_imgs) - (1 if '_metadata' in cleaned_imgs else 0)})"
        )

        atomic_write(
            FILE_GLOBAL_IMAGES,
            lambda f: f.write(
                json.dumps(cleaned_imgs, indent=2, ensure_ascii=False).encode("utf-8")
            ),
        )

    # ----------------------------------------------------
    # 2. PURGA DE TAGS OBSOLETOS (global_tag_ratings.json)
    # ----------------------------------------------------
    if Path(FILE_GLOBAL_TAGS).exists():
        with open(FILE_GLOBAL_TAGS, "r", encoding="utf-8") as f:
            tags_data = json.load(f)

        cleaned_tags = {
            tag: data
            for tag, data in tags_data.items()
            if tag.lower() in active_tags_in_use
        }
        purged_tags_count = len(tags_data) - len(cleaned_tags)

        print(f"🧹 Tags purgados: {purged_tags_count} (Restantes: {len(cleaned_tags)})")

        atomic_write(
            FILE_GLOBAL_TAGS,
            lambda f: f.write(
                json.dumps(cleaned_tags, indent=2, ensure_ascii=False).encode("utf-8")
            ),
        )

    # ----------------------------------------------------
    # 3. ACTUALIZACIÓN Y PURGA DE HISTORIAL DE DUELOS
    # ----------------------------------------------------
    duels_path = Path(FILE_DUELS_HISTORY)
    if duels_path.exists():
        with open(duels_path, "r", encoding="utf-8") as f:
            duels_data = json.load(f)

        cleaned_duels = []

        for duel in duels_data:
            w_hash = Path(duel.get("winner", "")).stem.lower()
            l_hash = Path(duel.get("loser", "")).stem.lower()

            # Descartar el duelo si alguna de las dos imágenes ya no existe en Hydrus
            if w_hash in valid_hashes and l_hash in valid_hashes:

                # REEMPLAZO TOTAL: El duelo absorbe el estado de tags actual de Hydrus
                duel["winner_tags"] = hash_to_current_tags.get(w_hash, [])
                duel["loser_tags"] = hash_to_current_tags.get(l_hash, [])

                cleaned_duels.append(duel)

        purged_duels_count = len(duels_data) - len(cleaned_duels)
        print(
            f"🧹 Duelos purgados: {purged_duels_count} (Restantes: {len(cleaned_duels)})"
        )

        atomic_write(
            duels_path,
            lambda f: f.write(
                json.dumps(cleaned_duels, indent=2, ensure_ascii=False).encode("utf-8")
            ),
        )
