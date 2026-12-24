import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

from scipy import stats

from config import (
    BASE_MU,
    BETA,
    FILE_DUELS_HISTORY,
    FILE_GLOBAL_IMAGES,
    FILE_GLOBAL_TAGS,
)

DUELS_FILE = Path(FILE_DUELS_HISTORY)
TAGS_FILE = Path(FILE_GLOBAL_TAGS)
IMAGES_FILE = Path(FILE_GLOBAL_IMAGES)


class TagComboAnalyzer:
    def __init__(
        self,
        json_path: Path = DUELS_FILE,
        tags_path: Path = TAGS_FILE,
        images_path: Path = IMAGES_FILE,
        global_prior: float = 0.5,
        n: int = 2,
        verbose: bool = False,
    ):
        self.verbose = verbose
        self.json_path = json_path
        self.tags_path = tags_path
        self.images_path = images_path
        self.global_prior = global_prior
        self.n = n  # Permite auditar bigramas (n=2), trigramas (n=3) o cualquier N
        self.combos = {}
        self.unigrams = {}
        self.tag_ratings = {}
        self.image_ratings = {}
        self.combo_images = {}  # { combo: [img_names] }
        self.tag_to_combos = defaultdict(set)  # Índice invertido: tag -> set de combos
        self.total_duels = 0
        self.load_data()

    def _sanitize_tags(self, tags: list[str]) -> set[str]:
        return {t.strip().lower() for t in tags if t and t.strip()}

    def load_data(self) -> None:
        """Carga TrueSkill de tags e imágenes, y construye los n-gramas desde duelos."""
        # 1. Cargar TrueSkill de etiquetas
        if self.tags_path.exists():
            try:
                with open(self.tags_path, "r", encoding="utf-8") as f:
                    self.tag_ratings = json.load(f)
            except Exception as e:  # noqa: BLE001
                print(f"⚠️ Error al cargar {self.tags_path}: {e}")

        # 2. Cargar TrueSkill de imágenes
        if self.images_path.exists():
            try:
                with open(self.images_path, "r", encoding="utf-8") as f:
                    raw_imgs = json.load(f)
                    self.image_ratings = {
                        k: v for k, v in raw_imgs.items() if k != "_metadata"
                    }
            except Exception as e:  # noqa: BLE001
                print(f"⚠️ Error al cargar {self.images_path}: {e}")

        # 3. Procesar historial de duelos
        if not self.json_path.exists():
            print(f"⚠️ No se encontró el archivo de historial: {self.json_path}")
            return

        try:
            with open(self.json_path, "r", encoding="utf-8") as f:
                duels = json.load(f)

            self.total_duels = len(duels)

            for duel in duels:
                winner_img = duel.get("winner")
                loser_img = duel.get("loser")

                clean_w = self._sanitize_tags(duel.get("winner_tags", []))
                clean_l = self._sanitize_tags(duel.get("loser_tags", []))

                # Descartar etiquetas compartidas por ambas imágenes en el duelo
                unique_w = clean_w - clean_l
                unique_l = clean_l - clean_w

                is_draw = duel.get("draw", False)

                if is_draw:
                    self._process_side(unique_w, "draws", winner_img)
                    self._process_side(unique_l, "draws", loser_img)
                else:
                    self._process_side(unique_w, "wins", winner_img)
                    self._process_side(unique_l, "losses", loser_img)

            if self.verbose:
                print(
                    f"📊 Duelos: {self.total_duels} | "
                    f"Unigramas: {len(self.unigrams)} | "
                    f"Combinaciones ({self.n}-gramas): {len(self.combos)} | "
                    f"Tags TrueSkill: {len(self.tag_ratings)} | "
                    f"Imágenes TrueSkill: {len(self.image_ratings)}"
                )
        except Exception as e:  # noqa: BLE001
            print(f"❌ Error al procesar {self.json_path}: {e}")

    def _process_side(
        self, tags: set[str], outcome: str, img_id: str | None = None
    ) -> None:
        sorted_tags = sorted(tags)

        # 1. Unigramas
        for tag in sorted_tags:
            if tag not in self.unigrams:
                self.unigrams[tag] = {"wins": 0, "losses": 0, "draws": 0}
            self.unigrams[tag][outcome] += 1

        # 2. Generación dinámica de N-gramas + guardado de imágenes
        for combo in itertools.combinations(sorted_tags, self.n):
            if combo not in self.combos:
                self.combos[combo] = {"wins": 0, "losses": 0, "draws": 0}
                self.combo_images[combo] = []

            self.combos[combo][outcome] += 1
            if img_id:
                self.combo_images[combo].append(img_id)

            # Poblar el índice invertido
            for t in combo:
                self.tag_to_combos[t].add(combo)

    def _calc_winrate(self, stats_dict: dict) -> float:
        """Calcula el Win Rate bruto de un conjunto de estadísticas (wins, losses, draws)."""
        wins = stats_dict.get("wins", 0)
        losses = stats_dict.get("losses", 0)
        draws = stats_dict.get("draws", 0)
        total = wins + losses + draws
        if total == 0:
            return 0.0
        return (wins + 0.5 * draws) / total

    def _get_unigram_winrate(self, tag: str, prior_weight: float = 2.0) -> float:
        """Calcula el Win Rate base de un unigrama.

        Aplica suavizado Bayesiano (Laplace) para que tags con duelos o con muy
        pocas muestras tiendan de forma natural hacia la expectativa neutra.
        """
        stats_dict = self.unigrams.get(tag, {})
        wins = stats_dict.get("wins", 0)
        losses = stats_dict.get("losses", 0)
        draws = stats_dict.get("draws", 0)
        total = wins + losses + draws

        if total == 0:
            return self.global_prior

        return (wins + 0.5 * draws + 1.0) / (total + prior_weight)

    def _get_tag_expected_wr(self, tag: str) -> float:
        """Calcula el Win Rate esperado usando TrueSkill (mu y sigma)."""
        if tag in self.tag_ratings:
            mu = self.tag_ratings[tag]["mu"]
            sigma = self.tag_ratings[tag]["sigma"]
            denom = math.sqrt(2 * (BETA**2) + (sigma**2))
            return float(stats.norm.cdf((mu - BASE_MU) / denom))

        # Fallback a conteo directo si el tag no está en el JSON de TrueSkill
        return self._get_unigram_winrate(tag)

    def _calc_combo_img_bias(self, combo: tuple) -> float:
        """Calcula el mu promedio de las imágenes asociadas al combo."""
        imgs = self.combo_images.get(combo, [])
        if not imgs or not self.image_ratings:
            return BASE_MU

        mus = [
            self.image_ratings[img]["mu"] for img in imgs if img in self.image_ratings
        ]
        return float(sum(mus) / len(mus)) if mus else BASE_MU

    def _calc_expected_winrate_naive_bayes(
        self, tag_wrs: list[float], eps: float = 1e-4
    ) -> float:
        """Calcula la expectativa probabilística conjunta para N etiquetas."""
        prior = max(eps, min(1.0 - eps, self.global_prior))
        odds_prior = prior / (1.0 - prior)

        combined_odds = 1.0
        for wr in tag_wrs:
            p = max(eps, min(1.0 - eps, wr))
            combined_odds *= p / (1.0 - p)

        combined_odds /= odds_prior ** (len(tag_wrs) - 1)
        raw_wr = combined_odds / (1.0 + combined_odds)

        # Piso (1%) y techo (99%) para evitar expectativas de 0.0% que inflen el Delta al 100%
        return max(0.01, min(0.99, raw_wr))

    def _calc_chi2_pvalue(
        self, stats_dict: dict, expected_wr: float
    ) -> tuple[float, float]:
        """Realiza la prueba de prueba Chi-cuadrado (χ²) de bondad de ajuste.

        Evalúa si la frecuencia de victorias/derrotas observada en la combinación
        difiere significativamente de la expectativa teórica esperada.
        """
        wins = stats_dict.get("wins", 0)
        losses = stats_dict.get("losses", 0)
        draws = stats_dict.get("draws", 0)
        total = wins + losses + draws

        if total == 0:
            return 0.0, 1.0

        obs_w = wins + 0.5 * draws
        obs_l = total - obs_w

        exp_w = total * expected_wr
        exp_l = total * (1.0 - expected_wr)

        if exp_w <= 0 or exp_l <= 0:
            return 0.0, 1.0

        chi2_stat = ((obs_w - exp_w) ** 2 / exp_w) + ((obs_l - exp_l) ** 2 / exp_l)
        p_value = float(stats.chi2.sf(chi2_stat, df=1))
        return float(chi2_stat), p_value

    def _calc_synergy_ci(
        self, wr_combo: float, total: int, expected_wr: float, alpha: float = 0.05
    ) -> tuple[float, float]:
        """Calcula el intervalo de confianza (1 - alpha) del Delta de Sinergia."""
        if total <= 0:
            return 0.0, 0.0

        z = stats.norm.ppf(1.0 - alpha / 2.0)
        se = math.sqrt(max(0.0, (wr_combo * (1.0 - wr_combo)) / total))

        ci_lower_wr = max(0.0, wr_combo - z * se)
        ci_upper_wr = min(1.0, wr_combo + z * se)

        delta_lower = ci_lower_wr - expected_wr
        delta_upper = ci_upper_wr - expected_wr
        return float(delta_lower), float(delta_upper)

    def get_summary_table(
        self,
        min_duels: int = 10,
        top_n: int = 25,
        sort_by: str = "winrate",
        target_tag: str | None = None,
        alpha: float = 0.05,
        significant_only: bool = False,
    ) -> list[dict]:
        results = []
        target_tag = target_tag.strip().lower() if target_tag else None

        # Usar el índice invertido si hay target_tag para evitar recorrer todos los combos
        combos_to_check = (
            self.tag_to_combos.get(target_tag, set())
            if target_tag
            else self.combos.keys()
        )

        for combo in combos_to_check:
            stats_dict = self.combos[combo]
            wins = stats_dict.get("wins", 0)
            losses = stats_dict.get("losses", 0)
            draws = stats_dict.get("draws", 0)
            total = wins + losses + draws

            # Filtro inmediato por mínimo de duelos
            if total < min_duels:
                continue

            wr_combo = self._calc_winrate(stats_dict)

            # 1. Expectativa individual basada en TrueSkill (mu/sigma)
            unigram_expected_wrs = [self._get_tag_expected_wr(t) for t in combo]

            # 2. Expectativa conjunta Naive Bayes para N-gramas
            expected_wr = self._calc_expected_winrate_naive_bayes(unigram_expected_wrs)

            # 3. Prueba de significancia estadística
            chi2_stat, p_value = self._calc_chi2_pvalue(stats_dict, expected_wr)
            is_significant = p_value < alpha

            if significant_only and not is_significant:
                continue

            # 4. Métricas complementarias
            avg_img_mu = self._calc_combo_img_bias(combo)
            synergy_delta = wr_combo - expected_wr
            lift = wr_combo / expected_wr if expected_wr > 0 else 1.0
            ci_lower, ci_upper = self._calc_synergy_ci(
                wr_combo, total, expected_wr, alpha=alpha
            )

            results.append(
                {
                    "combo": combo,
                    "label": " + ".join(combo),
                    "wins": wins,
                    "losses": losses,
                    "draws": draws,
                    "total": total,
                    "winrate": wr_combo,
                    "synergy_delta": synergy_delta,
                    "lift": lift,
                    "unigram_expected_wrs": unigram_expected_wrs,
                    "avg_img_mu": avg_img_mu,
                    "expected_wr": expected_wr,
                    "chi2_stat": chi2_stat,
                    "p_value": p_value,
                    "is_significant": is_significant,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                }
            )

        # Criterios de ordenamiento
        if sort_by == "winrate":
            results.sort(key=lambda x: (x["winrate"], x["total"]), reverse=True)
        elif sort_by == "synergy":
            results.sort(key=lambda x: (x["synergy_delta"], x["total"]), reverse=True)
        elif sort_by == "p_value":
            results.sort(key=lambda x: (x["p_value"], -abs(x["synergy_delta"])))
        elif sort_by == "worst":
            results.sort(key=lambda x: (x["winrate"], -x["total"]))
        elif sort_by == "img_bias":
            results.sort(key=lambda x: x["avg_img_mu"], reverse=True)
        elif sort_by == "duels":
            results.sort(key=lambda x: x["total"], reverse=True)

        return results[:top_n]

    def get_synergy_suggestions(
        self,
        current_tags: set[str],
        min_duels: int = 10,
        min_synergy: float = 0.05,
        top_n: int = 5,
        alpha: float = 0.05,
    ) -> list[tuple[str, float]]:
        """Sugiere etiquetas complementarias analizando combinaciones relevantes en una sola pasada."""
        clean_inputs = {t.strip().lower() for t in current_tags if t and t.strip()}
        if not clean_inputs:
            return []

        # Recolectar únicamente combinaciones donde participe al menos una tag de entrada
        relevant_combos: set[tuple] = set()
        for tag in clean_inputs:
            relevant_combos.update(self.tag_to_combos.get(tag, set()))

        candidates: dict[str, float] = {}

        for combo in relevant_combos:
            stats_dict = self.combos[combo]
            total = (
                stats_dict.get("wins", 0)
                + stats_dict.get("losses", 0)
                + stats_dict.get("draws", 0)
            )

            # 1. Mínimo de duelos
            if total < min_duels:
                continue

            wr_combo = self._calc_winrate(stats_dict)
            unigram_expected_wrs = [self._get_tag_expected_wr(t) for t in combo]
            expected_wr = self._calc_expected_winrate_naive_bayes(unigram_expected_wrs)

            synergy_delta = wr_combo - expected_wr

            # 2. Umbral de sinergia
            if synergy_delta < min_synergy:
                continue

            # 3. Significancia estadística
            _, p_value = self._calc_chi2_pvalue(stats_dict, expected_wr)
            if p_value >= alpha:
                continue

            # Extraer las tags del combo que NO están en las entradas actuales
            for partner in combo:
                if partner not in clean_inputs:
                    candidates[partner] = max(
                        candidates.get(partner, 0.0), synergy_delta
                    )

        sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        return sorted_candidates[:top_n]
        # return [tag for tag, _ in sorted_candidates[:top_n]]


def display_report(items: list[dict]):
    if not items:
        print(
            "\n⚠️  No se encontraron combinaciones que cumplan con los filtros especificados."
        )
        return

    header = (
        f"{'Combinación de Etiquetas':<35} | {'Duelos':<6} | {'WR Obs':<7} | "
        f"{'WR Exp (TS)':<11} | {'Delta Sin.':<10} | {'IC 95% Delta':<18} | "
        f"{'µ Img Prom.':<11} | {'p-value':<8} | {'Sig.':<4}"
    )
    print(f"\n{header}")
    print("-" * 130)

    for row in items:
        sign = "+" if row["synergy_delta"] > 0 else ""
        delta_str = f"{sign}{row['synergy_delta']*100:.1f}%"
        ci_str = f"[{row['ci_lower']*100:+.1f}%, {row['ci_upper']*100:+.1f}%]"
        sig_mark = "✅" if row["is_significant"] else "❌"

        print(
            f"{row['label']:<35} | {row['total']:<6} | {row['winrate']*100:>6.1f}% | "
            f"{row['expected_wr']*100:>10.1f}% | {delta_str:>10} | {ci_str:<18} | "
            f"{row['avg_img_mu']:>11.2f} | {row['p_value']:>7.4f} | {sig_mark:^4}"
        )
