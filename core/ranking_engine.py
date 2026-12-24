import copy
import json
import math
import os
import random
from datetime import UTC, datetime

import numpy as np
import trueskill

from config import (
    AUTO_SAVE_INTERVAL,
    BASE_MU,
    DRAW_PROBABILITY,
    FILE_DUELS_HISTORY,
    FILE_GLOBAL_IMAGES,
    FILE_GLOBAL_TAGS,
    MAX_RECENT_MATCHES,
    TAG_WEIGHT_FACTOR,
)
from utils.file_utils import atomic_write

env = trueskill.TrueSkill(draw_probability=DRAW_PROBABILITY)


# =========================================================
# MOTOR HÍBRIDO BAYESIANO (TEAM TRUESKILL)
# =========================================================


class RankingEngine:
    def __init__(self, image_names, image_tags):
        self.image_names = set(image_names)
        # Deduplicar etiquetas por imagen
        self.image_tags = {
            img: list(dict.fromkeys(tags)) for img, tags in image_tags.items()
        }

        self.active_images = set(image_names)
        self.retired_images = set()

        self.image_ratings = {}  # { img_hash: Rating }
        self.tag_ratings = {}  # { tag_name: Rating }

        self.match_counts = {}
        self.recent_matches = []
        self.history = []
        self.duels_done = 0  # Contador HISTÓRICO/GLOBAL
        self.session_duels = 0  # Contador de la sesión actual

        self.duels_history = []
        self.load_global_memories()

    # -----------------------------------------------------
    # PERSISTENCIA ATÓMICA Y MEMORIA DE TAGS
    # -----------------------------------------------------

    def load_global_memories(self):
        if os.path.exists(FILE_GLOBAL_TAGS):
            with open(FILE_GLOBAL_TAGS, "r", encoding="utf-8") as f:
                raw_tags = json.load(f)
                for t, data in raw_tags.items():
                    self.tag_ratings[t] = env.create_rating(
                        mu=data["mu"], sigma=data["sigma"]
                    )

        if os.path.exists(FILE_GLOBAL_IMAGES):
            with open(FILE_GLOBAL_IMAGES, "r", encoding="utf-8") as f:
                raw_imgs = json.load(f)

                # Recuperar metadato global de duelos totales
                if "_metadata" in raw_imgs:
                    self.duels_done = raw_imgs["_metadata"].get("total_duels", 0)

                for img, data in raw_imgs.items():
                    if img == "_metadata":
                        continue
                    self.image_ratings[img] = env.create_rating(
                        mu=data["mu"], sigma=data["sigma"]
                    )

        # Cargar historial de duelos crudos si existe
        if os.path.exists(FILE_DUELS_HISTORY):
            with open(FILE_DUELS_HISTORY, "r", encoding="utf-8") as f:
                self.duels_history = json.load(f)

        # Inicialización de imágenes nuevas mediante suma de desviaciones de tags respecto a BASE_MU (25.0)
        for img in self.image_names:
            if img not in self.image_ratings:
                tags = self.image_tags.get(img, [])
                known_tag_ratings = [
                    self.tag_ratings[t] for t in tags if t in self.tag_ratings
                ]

                if known_tag_ratings:
                    # Desviación neta de tags respecto al centro neutro (25.0)
                    # Evita dilución por tags descriptivos neutros (donde mu ~ 25.0 -> desviacion ~ 0.0)
                    tag_deviation = sum(
                        (r.mu - BASE_MU) for r in known_tag_ratings
                    ) / math.sqrt(len(known_tag_ratings))
                    initial_mu = float(
                        np.clip(
                            BASE_MU + (TAG_WEIGHT_FACTOR * tag_deviation), 10.0, 40.0
                        )
                    )
                else:
                    initial_mu = BASE_MU

                self.image_ratings[img] = env.create_rating(
                    mu=initial_mu, sigma=env.sigma
                )

    def save_to_file(self):
        tags_dict = {
            t: {"mu": r.mu, "sigma": r.sigma} for t, r in self.tag_ratings.items()
        }
        atomic_write(
            FILE_GLOBAL_TAGS,
            lambda f: f.write(
                json.dumps(tags_dict, indent=2, ensure_ascii=False).encode("utf-8")
            ),
        )

        imgs_dict = {
            img: {"mu": r.mu, "sigma": r.sigma} for img, r in self.image_ratings.items()
        }
        # Guardamos el total histórico sin romper la estructura de las imágenes
        imgs_dict["_metadata"] = {"total_duels": self.duels_done}

        atomic_write(
            FILE_GLOBAL_IMAGES,
            lambda f: f.write(
                json.dumps(imgs_dict, indent=2, ensure_ascii=False).encode("utf-8")
            ),
        )

        # Guardado atómico del historial de duelos
        atomic_write(
            FILE_DUELS_HISTORY,
            lambda f: f.write(
                json.dumps(self.duels_history, indent=2, ensure_ascii=False).encode(
                    "utf-8"
                )
            ),
        )

    # -----------------------------------------------------
    # RATINGS Y COMBINACIÓN POR DESVIACIÓN
    # -----------------------------------------------------

    def get_image_rating(self, img: str) -> trueskill.Rating:
        if img not in self.image_ratings:
            self.image_ratings[img] = env.create_rating()
        return self.image_ratings[img]

    def get_tag_rating(self, tag: str) -> trueskill.Rating:
        if tag not in self.tag_ratings:
            self.tag_ratings[tag] = env.create_rating()
        return self.tag_ratings[tag]

    def get_combined_rating(self, img: str) -> trueskill.Rating:
        # La imagen YA absorbió el conocimiento de sus tags en los duelos pasados.
        # No hay que combinar nada de forma aditiva ni bayesiana al leer.
        return self.get_image_rating(img)

    def get_score(self, img: str) -> float:
        r = self.get_combined_rating(img)
        c = float(np.interp(r.sigma, [3.0, 7.0], [3.0, 1.5]))
        return r.mu - (c * r.sigma)

    def get_sigma(self, img: str) -> float:
        return self.get_combined_rating(img).sigma

    # -----------------------------------------------------
    # SELECCIÓN Y DUELOS
    # -----------------------------------------------------

    def save_state(self):
        self.history.append(
            (
                copy.deepcopy(self.image_ratings),
                copy.deepcopy(self.tag_ratings),
                copy.deepcopy(self.match_counts),
                copy.deepcopy(self.recent_matches),
                copy.deepcopy(self.active_images),
                copy.deepcopy(self.retired_images),
                self.duels_done,
                self.session_duels,
                copy.deepcopy(self.duels_history),
            )
        )
        if len(self.history) > 200:
            self.history.pop(0)

    def undo(self):
        if not self.history:
            return False
        (
            self.image_ratings,
            self.tag_ratings,
            self.match_counts,
            self.recent_matches,
            self.active_images,
            self.retired_images,
            self.duels_done,
            self.session_duels,
            self.duels_history,
        ) = self.history.pop()
        return True

    def get_ranking(self):
        return sorted(self.active_images, key=self.get_score, reverse=True)

    def get_global_confidence(self):
        if not self.active_images:
            return 0.0
        sigmas = [self.get_sigma(img) for img in self.active_images]
        conf = 100 - (np.mean(sigmas) / env.sigma) * 100
        return float(np.clip(conf, 0, 100))

    def get_convergence_tier(self, conf):
        if conf < 40:
            return "Caótico", "#FF4444"
        elif conf < 65:
            return "Formándose", "#FF9933"
        elif conf < 80:
            return "Competitivo", "#FFDD33"
        elif conf < 92:
            return "Estable", "#66DD66"
        return "Consolidado", "#00CC88"

    def choose_pair(self, window_size: int = 15, random_exploration: int = 5):
        if len(self.active_images) < 2:
            return None, None

        ranking = self.get_ranking()
        n = len(ranking)
        candidates = []

        for i, a in enumerate(ranking):
            # 1. Comparación dentro de la ventana de vecindad local (Score cercano)
            max_idx = min(i + window_size, n)
            neighbors = set(range(i + 1, max_idx))

            # 2. Exploración global: pocas muestras aleatorias lejanas
            if max_idx < n:
                exploration_indices = set(
                    random.sample(
                        range(max_idx, n), min(random_exploration, n - max_idx)
                    )
                )
                neighbors.update(exploration_indices)

            for j in neighbors:
                b = ranking[j]
                pair = tuple(sorted((a, b)))
                match_count = self.match_counts.get(pair, 0)
                recent_penalty = 0.15 if pair in self.recent_matches else 1.0

                score_distance = abs(self.get_score(a) - self.get_score(b))
                closeness = 1.0 / (1.0 + score_distance)
                uncertainty = self.get_sigma(a) + self.get_sigma(b)
                repetition_penalty = 1.0 / (1.0 + match_count)

                low_rank_penalty = 1.0
                if self.get_score(a) < -15 and self.get_sigma(a) < 2.0:
                    low_rank_penalty *= 0.2
                if self.get_score(b) < -15 and self.get_sigma(b) < 2.0:
                    low_rank_penalty *= 0.2

                priority = (
                    (closeness**1.2)
                    * (uncertainty**1.5)
                    * repetition_penalty
                    * recent_penalty
                    * low_rank_penalty
                )
                candidates.append((priority, a, b))

        candidates.sort(reverse=True, key=lambda x: x[0])
        top = candidates[:25]
        weights = [max(x[0], 1e-6) for x in top]
        selected = random.choices(top, weights=weights, k=1)[0]

        a, b = selected[1], selected[2]
        if random.random() < 0.5:
            return a, b
        return b, a

    def register_match(self, a, b):
        pair = tuple(sorted((a, b)))
        self.match_counts[pair] = self.match_counts.get(pair, 0) + 1
        self.recent_matches.append(pair)
        if len(self.recent_matches) > MAX_RECENT_MATCHES:
            self.recent_matches.pop(0)

    def apply_result(self, winner, loser, draw=False, response_time=None):
        """Ajuste probabilístico de TrueSkill modelando cada decisión como un duelo entre dos equipos:
        [Imagen + Sus Etiquetas exclusivas] vs [Imagen + Sus Etiquetas exclusivas]."""
        self.save_state()

        # Cálculo del factor de ruido en la observación según el tiempo de respuesta
        if response_time is not None and response_time < 0.8:
            # Clicks ultra rápidos inflan la varianza del combate (ruido alto)
            noise_factor = 1.0 + (0.8 - response_time) * 2.5
        else:
            noise_factor = 1.0

        # Instanciación de un entorno TrueSkill temporal con beta ajustado
        duel_env = trueskill.TrueSkill(
            mu=env.mu,
            sigma=env.sigma,
            beta=env.beta * noise_factor,
            tau=env.tau,
            draw_probability=env.draw_probability,
        )

        # 1. Obtención de etiquetas crudas
        raw_tags_w = self.image_tags.get(winner, [])
        raw_tags_l = self.image_tags.get(loser, [])

        # 2. Filtrado inmutable de etiquetas compartidas (Intersección)
        shared_tags = set(raw_tags_w).intersection(set(raw_tags_l))
        exclusive_tags_w = [t for t in raw_tags_w if t not in shared_tags]
        exclusive_tags_l = [t for t in raw_tags_l if t not in shared_tags]

        # REGISTRO CRUDO DEL DUELO (Mantenemos raw_tags para no alterar la estadística histórica)
        self.duels_history.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "winner": winner,
                "loser": loser,
                "winner_tags": raw_tags_w,
                "loser_tags": raw_tags_l,
                "draw": draw,
                "response_time": response_time,
            }
        )

        # Construcción de los miembros del equipo SOLO con etiquetas exclusivas
        team_w_ratings = [self.get_image_rating(winner)] + [
            self.get_tag_rating(t) for t in exclusive_tags_w
        ]
        team_l_ratings = [self.get_image_rating(loser)] + [
            self.get_tag_rating(t) for t in exclusive_tags_l
        ]

        # Ponderación dinámica basada en la longitud de las listas exclusivas
        w_tag_w = TAG_WEIGHT_FACTOR / math.sqrt(max(1, len(exclusive_tags_w)))
        w_tag_l = TAG_WEIGHT_FACTOR / math.sqrt(max(1, len(exclusive_tags_l)))

        team_w_weights = [1.0] + [w_tag_w] * len(exclusive_tags_w)
        team_l_weights = [1.0] + [w_tag_l] * len(exclusive_tags_l)

        ranks = [0, 0] if draw else [0, 1]

        # Inferencia Bayesiana sin distorsión de variables duplicadas
        new_teams = duel_env.rate(
            [team_w_ratings, team_l_ratings],
            ranks=ranks,
            weights=[team_w_weights, team_l_weights],
        )

        # Actualización nativa de la imagen ganadora y sus tags exclusivos
        self.image_ratings[winner] = new_teams[0][0]
        for idx, t in enumerate(exclusive_tags_w):
            self.tag_ratings[t] = new_teams[0][1 + idx]

        # Actualización nativa de la imagen perdedora y sus tags exclusivos
        self.image_ratings[loser] = new_teams[1][0]
        for idx, t in enumerate(exclusive_tags_l):
            self.tag_ratings[t] = new_teams[1][1 + idx]

        self.register_match(winner, loser)
        self.duels_done += 1
        self.session_duels += 1

        if self.session_duels % AUTO_SAVE_INTERVAL == 0:
            self.save_to_file()

    def retire_image(self, img):
        if img in self.active_images:
            self.save_state()
            self.active_images.remove(img)
            self.retired_images.add(img)
