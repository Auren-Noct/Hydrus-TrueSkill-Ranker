import argparse

from core.combo_analyzer import TagComboAnalyzer, display_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analizador de combinaciones y sinergias estadísticas desde duelos crudos."
    )
    parser.add_argument(
        "--min-duels",
        type=int,
        default=10,
        help="Mínimo de duelos totales para incluir en el reporte",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=25,
        help="Cantidad de combinaciones a mostrar",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=2,
        help="Orden del n-grama (2=bigramas, 3=trigramas, etc.)",
    )
    parser.add_argument(
        "--sort",
        choices=["winrate", "synergy", "img_bias", "p_value", "worst", "duels"],
        default="winrate",
        help="Criterio de ordenamiento",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Filtrar por una etiqueta específica",
    )
    parser.add_argument(
        "--significant-only",
        action="store_true",
        help="Mostrar únicamente combinaciones con significancia estadística (p < 0.05)",
    )

    args = parser.parse_args()

    analyzer = TagComboAnalyzer(n=args.n, verbose=True)
    if analyzer.combos:
        report = analyzer.get_summary_table(
            min_duels=args.min_duels,
            top_n=args.top,
            sort_by=args.sort,
            target_tag=args.tag,
            significant_only=args.significant_only,
        )
        display_report(report)
