"""Ligne de commande du projet.

    uv run quantcrypto download     télécharge ce qui manque, puis reconstruit les tables
    uv run quantcrypto build        reconstruit les tables à partir des fichiers déjà téléchargés
    uv run quantcrypto qc           contrôle qualité des données et rapport
    uv run quantcrypto features     univers et features : rapport et contrôle anti look-ahead
    uv run quantcrypto backtest     moteur de backtest, IC des features et stratégies de référence
    uv run quantcrypto models       phase 4 : modèles en walk-forward et verdict
    uv run quantcrypto robustness   phase 5A : robustesse du funding
    uv run quantcrypto holdout      phase 5B : lecture unique du holdout
    uv run quantcrypto plan         inscrit au journal l'empreinte d'un plan d'expériences
    uv run quantcrypto compare      compare deux jeux de données (deux exchanges, par exemple)
    uv run quantcrypto reference    met à jour la liste officielle des contrats (à partir d'un fichier JSON)
    uv run quantcrypto trading-rules  met à jour le montant minimum et le pas de quantité de chaque contrat
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace

from quantcrypto.config import KNOWN_DATASETS, load_config


def _parse_shard(text: str) -> tuple[int, int]:
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError("format attendu : i/n, par exemple 0/4") from None
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("il faut 0 <= i < n")
    return index, count


def _log_errors(errors: list[str]) -> None:
    for error in errors[:20]:
        logging.error("  %s", error)
    if len(errors) > 20:
        logging.error("  ... et %d autre(s) erreur(s)", len(errors) - 20)


def _cmd_download(args: argparse.Namespace) -> int:
    from quantcrypto.data.sources import get_source

    cfg = load_config(args.config)
    if args.workers:
        cfg = replace(cfg, download=replace(cfg.download, max_workers=args.workers))
    source = get_source(cfg)
    failed = False
    for dataset in args.datasets or list(cfg.data.datasets):
        report = source.sync(dataset, shard=args.shard)
        _log_errors(report.errors)
        failed = failed or bool(report.errors)
    return 1 if failed else 0


def _cmd_build(args: argparse.Namespace) -> int:
    from quantcrypto.data.sources import get_source

    cfg = load_config(args.config)
    source = get_source(cfg)
    for dataset in args.datasets or list(cfg.data.datasets):
        source.build(dataset)
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    from quantcrypto.features.diagnostics import run_diagnostics
    from quantcrypto.reports.features_report import console_summary, write_report

    cfg = load_config(args.config)
    diagnostics = run_diagnostics(cfg, n_cutoffs=args.cutoffs)
    report_path = write_report(diagnostics)
    print(console_summary(diagnostics))
    print(f"\nRapport : {report_path}")
    return 0 if diagnostics.summary["lookahead_ok"] else 1


def _cmd_backtest(args: argparse.Namespace) -> int:
    from quantcrypto.backtest.study import run_study
    from quantcrypto.reports.backtest_report import console_summary, write_report

    cfg = load_config(args.config)
    study = run_study(cfg)
    report_path = write_report(study)
    print(console_summary(study))
    print(f"\nRapport : {report_path}")
    return 1 if study.suspicious() else 0


def _cmd_models(args: argparse.Namespace) -> int:
    from quantcrypto.models.study import run_phase4
    from quantcrypto.reports.phase4_report import console_summary, write_report

    cfg = load_config(args.config)
    study = run_phase4(cfg)
    report_path = write_report(study)
    print(console_summary(study))
    print(f"\nRapport : {report_path}")
    return 1 if study.suspicious() else 0


def _cmd_robustness(args: argparse.Namespace) -> int:
    from quantcrypto.models import robustness as rb
    from quantcrypto.reports.phase5_report import report_dir, write_report

    cfg = load_config(args.config)
    result = rb.run_robustness(cfg)
    rb.save_tables(result, report_dir(cfg))
    print(result.summary.round(3).to_string(index=False))
    from quantcrypto.models.holdout import load_saved

    print(f"\nRapport : {write_report(cfg, rb.load_tables(report_dir(cfg)), load_saved(report_dir(cfg)))}")
    return 0


def _cmd_holdout(args: argparse.Namespace) -> int:
    from quantcrypto.models import holdout as ho
    from quantcrypto.models.robustness import load_tables
    from quantcrypto.reports.phase5_report import report_dir, write_report

    cfg = load_config(args.config)
    tables = load_tables(report_dir(cfg))
    if tables is None:
        print("Lancer d'abord « quantcrypto robustness » : la règle du paper trading en a besoin.")
        return 1
    directory = report_dir(cfg)
    if args.report_only:  # régénère le rapport à partir des résultats enregistrés, sans relire le holdout
        saved = ho.load_saved(directory)
        if saved is None:
            print("Aucun résultat de lecture enregistré.")
            return 1
        print(f"Rapport : {write_report(cfg, tables, saved)}")
        return 0
    read = ho.run_holdout(cfg)  # refuse de tourner une seconde fois
    ho.save_tables(read, directory)
    print(read.results.round(3).to_string(index=False))
    print(f"\nVerdict : {read.verdict}")
    print(f"Rapport : {write_report(cfg, tables, ho.load_saved(directory))}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from quantcrypto.backtest import journal

    cfg = load_config(args.config)
    entry = journal.register_plan(cfg, args.path)
    print(f"Plan inscrit au journal : {entry['path']}\n  empreinte SHA-256 : {entry['sha256']}\n  date : {entry['time']}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from quantcrypto.data.compare import compare_configs, format_comparison

    cfg_a, cfg_b = load_config(args.config), load_config(args.other)
    table = compare_configs(cfg_a, cfg_b)
    print(format_comparison(table, cfg_a.data.exchange, cfg_b.data.exchange))
    return 1 if len(table) and table["suspect"].any() else 0


def _cmd_reference(args: argparse.Namespace) -> int:
    from quantcrypto.data.reference import write_reference

    cfg = load_config(args.config)
    target = cfg.root / "config" / "reference" / f"{cfg.data.exchange}_contracts.csv"
    frame = write_reference(args.from_json, target)
    print(f"{len(frame)} contrats écrits dans {target}")
    return 0


def _cmd_trading_rules(args: argparse.Namespace) -> int:
    import json

    from quantcrypto.data import trading_rules as tr
    from quantcrypto.data.schema import KLINES, KLINES_1H
    from quantcrypto.data.store import Store

    cfg = load_config(args.config)
    store = Store(cfg)
    with open(args.from_json, encoding="utf-8") as handle:
        official = tr.rules_from_exchange_info(json.load(handle), cfg.data.quote)
    # Les contrats vus pendant la recherche, plus tous ceux de l'instantané officiel (cotés plus tard, par
    # exemple pendant le holdout). Seuls les noms de l'instantané sont lus : aucune donnée du holdout.
    research = set(store.read(KLINES.name, columns=["symbol"])["symbol"].unique())
    symbols = sorted(research | set(official["symbol"]))
    inferred = tr.infer_steps(store.read(KLINES_1H.name, columns=["symbol", "volume"]))
    frame = tr.build_trading_rules(official, inferred, symbols, cfg.backtest.default_min_notional_usd, args.snapshot)
    tr.write_rules(frame, tr.rules_path(cfg))
    check = tr.agreement(official, inferred)
    counts = frame["source"].value_counts()
    print(f"{len(frame)} contrats écrits dans {tr.rules_path(cfg)}")
    for source, count in counts.items():
        print(f"  {source:20s} {count}")
    print(
        f"Contrôle du pas déduit des volumes, sur les {check['n']} contrats qui ont aussi un pas officiel : "
        f"identique {check['same']:.1%}, plus fin {check['finer']:.1%}, plus grossier {check['coarser']:.1%}"
    )
    return 0


def _cmd_qc(args: argparse.Namespace) -> int:
    from quantcrypto.data.quality import run_quality_control

    cfg = load_config(args.config)
    result = run_quality_control(cfg)
    print(result.console_summary())
    print(f"\nRapport : {result.report_path}")
    return 1 if result.n_errors else 0


def main(argv: list[str] | None = None) -> int:
    # La console Windows n'est pas toujours en UTF-8 : on force l'encodage pour les accents
    # et les symboles en caractères chinois que cote Binance.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="quantcrypto", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="fichier YAML (défaut : config/default.yaml)")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="télécharge ce qui manque, puis reconstruit les tables")
    download.add_argument("--datasets", nargs="+", choices=KNOWN_DATASETS, help="défaut : ceux de la config")
    download.add_argument(
        "--shard",
        type=_parse_shard,
        default=None,
        metavar="i/n",
        help="ne traiter que le lot i parmi n, sans reconstruire les tables (pour paralléliser la première charge)",
    )
    download.add_argument("--workers", type=int, default=None, help="remplace download.max_workers")
    download.set_defaults(func=_cmd_download)

    build = commands.add_parser("build", help="reconstruit les tables sans accès réseau")
    build.add_argument("--datasets", nargs="+", choices=KNOWN_DATASETS, help="défaut : ceux de la config")
    build.set_defaults(func=_cmd_build)

    qc = commands.add_parser("qc", help="contrôle qualité des données et rapport")
    qc.set_defaults(func=_cmd_qc)

    features = commands.add_parser("features", help="univers et features : rapport et contrôle anti look-ahead")
    features.add_argument("--cutoffs", type=int, default=6, help="nombre de dates de coupure du contrôle anti look-ahead")
    features.set_defaults(func=_cmd_features)

    backtest = commands.add_parser(
        "backtest", help="contrôles du moteur, IC des features et stratégies de référence (tout est journalisé)"
    )
    backtest.set_defaults(func=_cmd_backtest)

    models = commands.add_parser("models", help="phase 4 : modèles en walk-forward, références, Deflated Sharpe (tout est journalisé)")
    models.set_defaults(func=_cmd_models)

    robustness = commands.add_parser("robustness", help="phase 5A : robustesse de la stratégie funding (période de recherche)")
    robustness.set_defaults(func=_cmd_robustness)

    holdout = commands.add_parser("holdout", help="phase 5B : lecture UNIQUE du holdout (refuse de tourner deux fois)")
    holdout.add_argument("--report-only", action="store_true", help="refaire le rapport à partir des résultats déjà enregistrés")
    holdout.set_defaults(func=_cmd_holdout)

    plan = commands.add_parser("plan", help="inscrit au journal l'empreinte d'un plan d'expériences, avant de le lancer")
    plan.add_argument("path", help="fichier du plan, par exemple experiments/plan_phase4.md")
    plan.set_defaults(func=_cmd_plan)

    compare = commands.add_parser("compare", help="compare les bougies de cette config à celles d'une autre")
    compare.add_argument("other", help="fichier YAML de l'autre jeu de données (par exemple config/default.yaml)")
    compare.set_defaults(func=_cmd_compare)

    reference = commands.add_parser(
        "reference", help="convertit un instantané exchangeInfo de Binance en référentiel versionné"
    )
    reference.add_argument("--from-json", required=True, help="fichier JSON renvoyé par /fapi/v1/exchangeInfo")
    reference.set_defaults(func=_cmd_reference)

    rules = commands.add_parser(
        "trading-rules", help="tire d'un instantané exchangeInfo le montant minimum et le pas de quantité de chaque contrat"
    )
    rules.add_argument("--from-json", required=True, help="fichier JSON renvoyé par /fapi/v1/exchangeInfo")
    rules.add_argument("--snapshot", required=True, help="date de l'instantané, par exemple 2026-11-27")
    rules.set_defaults(func=_cmd_trading_rules)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
