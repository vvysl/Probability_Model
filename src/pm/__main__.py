"""CLI: python -m pm train|train-cascade|export-pine|export-alpha-bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pm")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser(
        "train", help="Train HGB probability models from config"
    )
    p_train.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config",
    )
    p_train.add_argument(
        "--artifacts",
        type=Path,
        default=None,
        help="Artifacts directory (default: config.artifacts_dir or artifacts/run)",
    )

    p_cascade = sub.add_parser(
        "train-cascade",
        help="Train cascade side/entry/position + isotonic + side_edge_q90",
    )
    p_cascade.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config",
    )
    p_cascade.add_argument(
        "--artifacts",
        type=Path,
        default=None,
        help="Artifacts directory (default: artifacts/cascade)",
    )

    p_pine = sub.add_parser(
        "export-pine",
        help="Fit logistic side twin and bake coeffs into Pine v6 indicator",
    )
    p_pine.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config (needs data_path for fitted coeffs)",
    )
    p_pine.add_argument(
        "--out",
        type=Path,
        default=Path("pine/side_probability.pine"),
        help="Output .pine path",
    )
    p_pine.add_argument(
        "--mode",
        choices=("distill", "direct"),
        default="distill",
        help="distill=HGB teacher labels; direct=true barrier-first labels",
    )
    p_pine.add_argument(
        "--placeholder",
        action="store_true",
        help="Write neutral-coeff Pine only (no data / no fit)",
    )

    p_bundle = sub.add_parser(
        "export-alpha-bundle",
        help="Write MlAlphaBundleV1 JSON for Quanqora artifact exchange",
    )
    p_bundle.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="YAML config (symbol, state_ids, n/τ baselines)",
    )
    p_bundle.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/ml_alpha_bundle_v1.json"),
        help="Output bundle JSON path",
    )
    p_bundle.add_argument(
        "--threshold-value",
        type=float,
        default=None,
        help="Frozen |p-0.5| q90 threshold (required unless --from-policy or --fixture)",
    )
    p_bundle.add_argument(
        "--from-policy",
        type=Path,
        default=None,
        help="policy_side_edge_q90.json from train-cascade artifacts",
    )
    p_bundle.add_argument(
        "--fixture",
        action="store_true",
        help="Write minimal sample bundle (no weights / no bars)",
    )
    p_bundle.add_argument(
        "--data-fingerprint",
        type=str,
        default=None,
        help="Optional bars/window fingerprint string",
    )

    args = parser.parse_args(argv)
    if args.cmd == "train":
        from pm.train import train_from_config

        result = train_from_config(args.config, artifacts_dir=args.artifacts)
        tid = result.get("target_id")
        if tid == "atr_barrier_first":
            m = result["head"]["metrics"]
            summary = {
                "backend": result["backend"],
                "target_id": tid,
                "horizon": result["horizon"],
                "barrier_tau": result["barrier_tau"],
                "purge": result["purge"],
                "n_train": result["head"]["n_train"],
                "n_holdout": result["head"]["n_holdout"],
                "log_loss": m["log_loss"],
                "brier_mean": m["brier_mean"],
                "accuracy": m["accuracy"],
                "class_frac_true": m["class_frac_true"],
                "first_side_hit_rate": m.get("first_side_hit_rate"),
            }
        elif tid == "atr_barrier_touch":
            summary = {
                "backend": result["backend"],
                "target_id": tid,
                "horizon": result["horizon"],
                "barrier_tau": result["barrier_tau"],
                "heads": {
                    name: {
                        "base_rate": v["metrics"]["base_rate"],
                        "log_loss": v["metrics"]["log_loss"],
                        "auc": v["metrics"]["auc"],
                    }
                    for name, v in result["heads"].items()
                },
            }
        else:
            summary = {
                "backend": result["backend"],
                "target_id": tid,
                "horizons": {
                    h: {
                        "log_loss": v["metrics"]["log_loss"],
                        "accuracy": v["metrics"]["accuracy"],
                    }
                    for h, v in result.get("horizons", {}).items()
                },
            }
        print(json.dumps(summary, indent=2))
        return

    if args.cmd == "train-cascade":
        from pm.train_cascade import train_cascade_from_config

        result = train_cascade_from_config(
            args.config, artifacts_dir=args.artifacts
        )
        # cascade object is not JSON-serializable
        summary = {
            "backend": result["backend"],
            "target_id": result["target_id"],
            "horizon": result["horizon"],
            "barrier_tau": result["barrier_tau"],
            "n_state": result["n_state"],
            "side": {
                "n_train": result["side"]["n_train"],
                "n_holdout": result["side"]["n_holdout"],
                "metrics_calibrated": result["side"]["metrics_calibrated"],
                "policy": result["side"]["policy"],
                "policy_holdout_n_fire": result["side"]["policy_holdout_n_fire"],
                "policy_holdout_hit_rate": result["side"]["policy_holdout_hit_rate"],
            },
            "entry_live_policy": False,
            "position_live_policy": False,
            "ml_alpha_bundle_path": result.get("ml_alpha_bundle_path"),
            "protocol_id": result.get("ml_alpha_bundle", {})
            .get("source", {})
            .get("protocol_id"),
        }
        print(json.dumps(summary, indent=2))
        return

    if args.cmd == "export-pine":
        from pm.export.pine_side import export_side_pine, write_placeholder_pine

        if args.placeholder:
            path = write_placeholder_pine(args.out)
            print(json.dumps({"out_path": str(path), "mode": "placeholder"}, indent=2))
            return
        result = export_side_pine(
            args.config, out_path=args.out, mode=args.mode
        )
        print(
            json.dumps(
                {
                    "out_path": result["out_path"],
                    "meta_path": result.get("meta_path"),
                    "mode": result["mode"],
                    "n_train": result["n_train"],
                    "n_holdout": result["n_holdout"],
                    "log_loss": result["metrics"]["log_loss"],
                    "first_side_hit_rate": result["metrics"].get(
                        "first_side_hit_rate"
                    ),
                },
                indent=2,
            )
        )
        return

    if args.cmd == "export-alpha-bundle":
        from pm.export.ml_alpha_bundle import (
            build_ml_alpha_bundle,
            build_bundle_from_policy,
            load_ml_alpha_bundle,
            minimal_fixture_bundle,
            write_ml_alpha_bundle,
        )
        from pm.pipeline import load_config
        from pm.policy.side_edge import SideEdgeQ90Policy

        if args.fixture:
            bundle = minimal_fixture_bundle()
            path = write_ml_alpha_bundle(args.out, bundle)
            print(
                json.dumps(
                    {
                        "out_path": str(path),
                        "mode": "fixture",
                        "bundle_version": bundle["bundle_version"],
                        "protocol_id": bundle["source"]["protocol_id"],
                    },
                    indent=2,
                )
            )
            return

        cfg = load_config(args.config)
        kwargs: dict = {}
        if args.data_fingerprint is not None:
            kwargs["data_fingerprint"] = args.data_fingerprint

        if args.from_policy is not None:
            raw = json.loads(Path(args.from_policy).read_text(encoding="utf-8"))
            policy = SideEdgeQ90Policy(
                threshold_value=float(raw["threshold_value"]),
                quantile=float(raw.get("quantile", 0.90)),
                policy_id=str(raw.get("policy_id", "side_edge_q90")),
            )
            bundle = build_bundle_from_policy(policy, cfg, **kwargs)
        elif args.threshold_value is not None:
            from pm.state.catalog import ALPHABET84_STATE_IDS

            feature_ids = list(cfg.get("state_ids") or ALPHABET84_STATE_IDS)
            bundle = build_ml_alpha_bundle(
                threshold_value=float(args.threshold_value),
                feature_ids=feature_ids,
                root=str(cfg.get("symbol") or "ES"),
                signal_tf=str(cfg.get("timeframe") or "1m"),
                n_bars=int(
                    (cfg.get("target") or {}).get("horizon")
                    or (cfg.get("horizons") or [90])[0]
                ),
                atr_period=int((cfg.get("target") or {}).get("atr_period", 14)),
                barrier_tau=float(
                    (cfg.get("target") or {}).get("barrier_tau", 4.5)
                ),
                policy_quantile=float(
                    (cfg.get("policy") or {}).get("quantile", 0.90)
                ),
                **kwargs,
            )
        else:
            raise SystemExit(
                "export-alpha-bundle requires --threshold-value, "
                "--from-policy, or --fixture"
            )

        path = write_ml_alpha_bundle(args.out, bundle)
        # round-trip check
        loaded = load_ml_alpha_bundle(path)
        print(
            json.dumps(
                {
                    "out_path": str(path),
                    "bundle_version": loaded["bundle_version"],
                    "protocol_id": loaded["source"]["protocol_id"],
                    "threshold_value": loaded["model"]["policy"]["threshold_value"],
                    "n_features": len(loaded["state"]["feature_ids"]),
                    "ml_baselines": loaded["ml_baselines"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
