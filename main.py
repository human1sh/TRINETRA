"""Unified CLI entrypoint for TRINETRA (Multi-Wavelength Sovereign ISRO EO + Space-to-Ground PINN)."""

from __future__ import annotations

import argparse
import runpy
import subprocess
import sys

from src.deploy.onnx_bench import export_and_benchmark_onnx
from src.eval.attribution import run_attribution_audit
from src.eval.benchmark import run_benchmark
from src.ground.cpcb_ingest import ingest_all_years
from src.satellite.isro_sovereign_ingest import (
    download_bhoonidhi_sovereign_catalog,
    download_mosdac_insat3dr_granules,
)
from src.satellite.real_ingest import ingest_real_era5_pblh, ingest_real_firms_fires
from src.trinetra_config import load_config
from src.viz.satellite_maps import generate_satellite_fire_maps
from src.viz.sovereign_gallery import generate_sovereign_gallery
from src.viz.trinetra_plots import generate_trinetra_figures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TRINETRA: Multi-Wavelength Sovereign ISRO EO + Space-to-Ground Air-Quality PINN"
    )
    parser.add_argument(
        "stage",
        nargs="?",
        default="trinetra",
        choices=[
            "trinetra",
            "sovereign",
            "ingest",
            "benchmark",
            "attribution",
            "export",
            "figures",
            "maps",
            "isro",
            "all",
            "app",
        ],
        help="Pipeline stage to execute (default: trinetra)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to YAML config (default: configs/trinetra.yaml)",
    )
    parser.add_argument(
        "--force-ingest",
        action="store_true",
        help="Re-download CPCB/satellite data even if cached locally",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.stage in ("isro", "all"):
        runpy.run_module("src.isro_pipeline", run_name="__main__")
    if args.stage in ("ingest", "trinetra", "all"):
        ingest_real_firms_fires(cfg, force=args.force_ingest)
        ingest_real_era5_pblh(cfg, force=args.force_ingest)
        ingest_all_years(cfg, force=args.force_ingest)
    if args.stage in ("benchmark", "trinetra", "all"):
        run_benchmark(cfg)
    if args.stage in ("attribution", "trinetra", "all"):
        run_attribution_audit(cfg)
    if args.stage in ("export", "trinetra", "all"):
        export_and_benchmark_onnx(cfg)
    if args.stage in ("figures", "trinetra", "all"):
        paths = generate_trinetra_figures(cfg)
        print(f"[figures] Generated {len(paths)} diagnostic figures: {paths}")
    if args.stage in ("maps", "trinetra", "all"):
        mpaths = generate_satellite_fire_maps(cfg)
        print(f"[maps] Generated {len(mpaths)} satellite fire maps: {mpaths}")
    if args.stage in ("sovereign", "all"):
        download_bhoonidhi_sovereign_catalog(cfg, force=args.force_ingest)
        download_mosdac_insat3dr_granules(cfg, force=args.force_ingest)
        gpaths = generate_sovereign_gallery(cfg)
        print(f"[sovereign] Generated {len(gpaths)} sovereign ISRO & multi-city figures")
    if args.stage == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", "src/app.py"], check=True)


if __name__ == "__main__":
    main()
