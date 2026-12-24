import contextlib
import math
import shutil
import time

import matplotlib.pyplot as plt
from matplotlib import patches

from config import (
    IMAGE_EXTENSIONS,
    INPUT_DIR,
    OUTPUT_DIR,
)
from core.ranking_engine import RankingEngine
from services.hydrus_service import fetch_hydrus_tags_for_images
from utils.image_utils import ImageManager


class RankerUI:
    def __init__(self, input_path=INPUT_DIR, output_path=OUTPUT_DIR):
        self.input_path = input_path
        self.output_path = output_path

        image_names = [
            f.name
            for f in self.input_path.iterdir()
            if f.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if len(image_names) < 3:
            raise ValueError("Se necesitan al menos 3 imágenes en la carpeta input.")

        self.initial_image_count = len(
            image_names
        )  # Guardamos el tamaño del universo inicial

        image_tags = fetch_hydrus_tags_for_images(image_names)

        self.engine = RankingEngine(image_names, image_tags)

        self.images = ImageManager(self.input_path)
        self.finished = False
        self.current_left = None
        self.current_right = None
        self.match_start_time = None
        self.show_metrics = False

        self.setup_ui()

    def setup_ui(self):
        plt.style.use("dark_background")
        plt.rcParams["toolbar"] = "None"
        self.fig = plt.figure(figsize=(16, 9))
        self.fig.patch.set_facecolor("#101010")

        mng = plt.get_current_fig_manager()
        if mng is not None:
            window = getattr(mng, "window", None)
            frame = getattr(mng, "frame", None)

            if window is not None and hasattr(window, "state"):
                with contextlib.suppress(Exception):
                    window.state("zoomed")
            elif frame is not None and hasattr(frame, "Maximize"):
                with contextlib.suppress(Exception):
                    frame.Maximize(True)

        # NUEVA DISTRIBUCIÓN: 2 filas (imágenes enormes, barra chica)
        gs = self.fig.add_gridspec(
            2,
            2,
            height_ratios=(24, 1.5),
            wspace=0.008,
            hspace=0.005,
        )
        self.ax_left = self.fig.add_subplot(gs[0, 0])
        self.ax_right = self.fig.add_subplot(gs[0, 1])
        self.ax_bottom = self.fig.add_subplot(gs[1, :])

        # Aprovechar mejor el espacio de la ventana exprimiendo los márgenes
        self.fig.subplots_adjust(
            left=0.008,
            right=0.992,
            top=0.975,
            bottom=0.025,
        )

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def style_image_axis(self, ax):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#181818")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#333333")
            spine.set_linewidth(1)

    def update_pair(self):
        self.current_left, self.current_right = self.engine.choose_pair()
        self.match_start_time = time.time()

    def redraw(self):
        if self.current_left is None or self.current_right is None:
            return

        for ax, name, label in [
            (self.ax_left, self.current_left, "A / ←"),
            (self.ax_right, self.current_right, "D / →"),
        ]:
            ax.clear()
            self.style_image_axis(ax)
            # NUEVO: Aplicar interpolación bicúbica a todas las imágenes
            ax.imshow(self.images.load(name))

            # Obtener string de metadatos (ej: "1920x1080 (16:9) | 2.4 MB")
            meta_str = self.images.get_metadata_str(name)
            title_text = f"{label}  |  {meta_str}"

            # Solo agregar el Score si el usuario presionó la tecla 'T'
            if self.show_metrics:
                score = self.engine.get_score(name)
                sigma = self.engine.get_sigma(name)
                title_text += f"  |  Score: {score:.2f} (σ {sigma:.2f})"

            ax.set_title(title_text, fontsize=11, pad=8)

        self.ax_bottom.clear()
        self.ax_bottom.set_facecolor("#111111")
        self.ax_bottom.set_xticks([])
        self.ax_bottom.set_yticks([])

        conf = self.engine.get_global_confidence()
        tier, color = self.engine.get_convergence_tier(conf)

        self.ax_bottom.add_patch(
            patches.Rectangle((0.01, 0.55), 0.20, 0.30, color="#222222")
        )
        self.ax_bottom.add_patch(
            patches.Rectangle((0.01, 0.55), 0.20 * (conf / 100), 0.30, color=color)
        )

        info_text = f"Convergencia: {conf:.1f}% ({tier})   |   Duelos sesión: {self.engine.session_duels} (Total: {self.engine.duels_done})   |   Activas: {len(self.engine.active_images)}"
        self.ax_bottom.text(
            0.01, 0.20, info_text, fontsize=9, color="#CCCCCC", va="center"
        )

        controls = (
            "[A/←] Izq   [S/↓] Empate   [D/→] Der   "
            "[X] Retirar izq.   [C] Retirar der.   "
            "[Z] Undo   [P] Guardar   [T] Métricas   [ESC] Salir"
        )
        self.ax_bottom.text(
            0.99, 0.50, controls, fontsize=9, color="#AAAAAA", ha="right", va="center"
        )

        self.fig.canvas.draw_idle()

    def export_results(self):
        if self.output_path.exists():
            shutil.rmtree(self.output_path)
        self.output_path.mkdir()

        ranking = self.engine.get_ranking()
        # Usamos el tamaño de la carpeta original, no los sobrevivientes
        input_count = self.initial_image_count

        # Parámetros configurables (podés moverlos a config.py luego)
        OUTPUT_FULL_THRESHOLD = 50
        OUTPUT_MAX = 100
        OUTPUT_REFERENCE_INPUT = 1000

        # Cálculo dinámico del exponente para no 'hardcodear' el 0.2314
        # Esto permite que si cambiás los límites arriba, la curva se auto-ajuste.
        k = math.log(OUTPUT_FULL_THRESHOLD / OUTPUT_MAX) / math.log(
            OUTPUT_FULL_THRESHOLD / OUTPUT_REFERENCE_INPUT
        )

        # Función de potencia sublineal
        output_count = min(
            input_count,
            OUTPUT_MAX,
            round(OUTPUT_MAX * (input_count / OUTPUT_REFERENCE_INPUT) ** k),
        )

        # Exportamos solo el subconjunto calculado
        for i, name in enumerate(ranking[:output_count]):
            score = self.engine.get_score(name)
            # Para obtener mu y sigma crudos, usamos el rating combinado
            rating = self.engine.get_combined_rating(name)
            mu = rating.mu
            sigma = rating.sigma

            # Nuevo esquema visual para el output
            new_filename = f"{i+1:03d}_SC{score:.2f}_MU{mu:.2f}_SIG{sigma:.2f}_{name}"

            shutil.copy2(self.input_path / name, self.output_path / new_filename)

    def finish(self):
        self.engine.save_to_file()
        self.export_results()
        self.fig.clf()
        ranking = self.engine.get_ranking()
        axes = self.fig.subplots(1, min(3, len(ranking)))
        if len(ranking) == 1:
            axes = [axes]
        for i, name in enumerate(ranking[:3]):
            axes[i].imshow(self.images.load(name))
            axes[i].axis("off")
            axes[i].set_title(f"#{i+1}\n{self.engine.get_score(name):.2f}", fontsize=16)
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        if (
            self.finished
            or event.key is None
            or self.current_left is None
            or self.current_right is None
        ):
            return

        elapsed = time.time() - self.match_start_time if self.match_start_time else None

        if event.key in ["a", "left"]:
            self.engine.apply_result(
                self.current_left, self.current_right, response_time=elapsed
            )
        elif event.key in ["d", "right"]:
            self.engine.apply_result(
                self.current_right, self.current_left, response_time=elapsed
            )
        elif event.key in ["s", "down"]:
            self.engine.apply_result(
                self.current_left, self.current_right, draw=True, response_time=elapsed
            )
        elif event.key == "x":
            self.engine.retire_image(self.current_left)
        elif event.key == "c":
            self.engine.retire_image(self.current_right)
        elif event.key == "z":
            self.engine.undo()
        elif event.key == "p":
            self.engine.save_to_file()
        elif event.key == "t":
            self.show_metrics = not self.show_metrics
            self.redraw()
            return  # Evitamos pedir un par nuevo
        elif event.key == "escape":
            self.finished = True
            self.finish()
            return
        else:
            return

        if len(self.engine.active_images) < 2:
            self.finished = True
            self.finish()
            return

        self.update_pair()
        self.redraw()

    def start(self):
        self.update_pair()
        self.redraw()
        plt.show()
