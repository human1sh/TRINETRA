"""Streamlit viewer for the Consolidated ISRO EO Pipeline (and legacy SpaceNet 9 results).

Run:
    streamlit run src/app.py
"""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

ISRO_RES = os.environ.get("ISRO_RESULTS", "outputs/isro")
TRINETRA_RES = os.environ.get("TRINETRA_RESULTS", "outputs/trinetra")

st.set_page_config(page_title="TRINETRA — Multi-Wavelength Space-to-Ground EO & PINN", layout="wide")
st.title("TRINETRA — Multi-Wavelength EO & Space-to-Ground Air-Quality Intelligence")
st.caption("4-wavelength satellite fire/plume intelligence + CPCB CAAQM Physics-Regularized PINN + ISRO co-registration & INT8 edge deployment.")

mode = st.sidebar.radio(
    "Workspace View",
    [
        "TRINETRA Space-to-Ground & Satellite Fire Maps",
        "ISRO Consolidated Pipeline (LISS-III / LISS-IV / AWiFS / EOS-04)",
    ],
)

if mode.startswith("TRINETRA"):
    figs_dir = os.path.join(TRINETRA_RES, "figures")
    rep_dir = os.path.join(TRINETRA_RES, "reports")
    tabs = st.tabs([
        "Sovereign ISRO Imagery",
        "Nagpur Executive Pitch",
        "All-Cities Satellite & Diagnostics",
        "Burning Attribution & Conformal UQ",
        "Physics vs. ML Benchmark",
        "ONNX INT8 Edge Deployment",
    ])
    with tabs[0]:
        st.subheader("100% Sovereign ISRO Data — MOSDAC INSAT-3DR + Bhoonidhi 5-Sensor Stacks + Real LISS-III")
        for fname, caption in [
            ("10_isro_insat3dr_india_multiwavelength.png", "Real MOSDAC INSAT-3DR Multi-Wavelength Granule (VIS, SWIR, MIR 3.9 µm, TIR1 10.8 µm)"),
            ("20_isro_insat3dr_nov_vs_apr_thermal.png", "Real MOSDAC INSAT-3DR Seasonal Comparison: Nov 2024 IGP Smog vs. Apr 2025 Central India/Nagpur Fires"),
            ("11_isro_bhoonidhi_nagpur_stack.png", "Real Bhoonidhi 5-Sensor Sovereign Stack — Nagpur (LISS-III, EOS-04 SAR, NISAR S-SAR, OCM-3 AOD, CartoDEM)"),
            ("12_isro_bhoonidhi_delhi_stack.png", "Real Bhoonidhi 5-Sensor Sovereign Stack — Delhi-NCR"),
            ("13_isro_real_liss3_topic15_mosaic.png", "Real ISRO Resourcesat-2 LISS-III Multi-Season Radiometric Normalization (topic15/)"),
        ]:
            fpath = os.path.join(figs_dir, fname)
            if os.path.exists(fpath):
                st.image(fpath, caption=caption, use_container_width=True)
    with tabs[1]:
        st.subheader("Nagpur Airshed Executive Pitch (NMC / MPCB / NEERI)")
        for fname, caption in [
            ("16_nagpur_executive_pitch.png", "Nagpur NCAP Gap, 12h MP->Nagpur Lag (r=0.38), Spring 2025 Conformal Forecast & Wind Rose"),
            ("05_satellite_mp_nagpur_fires.png", "Central India MP/Vidarbha -> Nagpur Peak Spring Fires (1,524 FIRMS detections)"),
            ("11_isro_bhoonidhi_nagpur_stack.png", "Sovereign ISRO Bhoonidhi 5-Sensor Stack over Nagpur"),
        ]:
            fpath = os.path.join(figs_dir, fname)
            if os.path.exists(fpath):
                st.image(fpath, caption=caption, use_container_width=True)
    with tabs[2]:
        st.subheader("Pan-India Network, 4-Wavelength Convergence & All-Cities Diagnostics")
        for fname, caption in [
            ("09_india_sensor_network_map.png", "Pan-India TRINETRA Network: 83 CPCB Stations (13 Cities) + Upwind Satellite Fetch Boxes"),
            ("07_four_wavelength_punjab_delhi.png", "4-Wavelength Convergence: Visible Optical | SWIR | Thermal IR + FIRMS | Aerosol Plume (2024-11-18)"),
            ("14_all_cities_wind_roses.png", "5-City Directional PM2.5 Pollution Wind Roses"),
            ("15_all_cities_seasonal_pblh.png", "5-City Monthly PM2.5 vs. Real ERA5 Boundary Layer Height"),
            ("17_delhi_conformal_episode.png", "2025 Delhi-NCR Oct-Nov Peak Parali Episode + 90% Split Conformal UQ"),
            ("04_satellite_parali_punjab_delhi.png", "Punjab Parali -> Delhi-NCR Corridor (Oct-Nov)"),
            ("18_punjab_source_satellite_map.png", "Punjab-Source Core Parali Belt (Amritsar, Ludhiana, Patiala)"),
            ("19_mp_source_satellite_map.png", "MP-Source Stubble & Forest-Fire Belt (Bhopal, Indore)"),
            ("06_satellite_chennai_control.png", "Chennai Coastal Negative Control"),
        ]:
            fpath = os.path.join(figs_dir, fname)
            if os.path.exists(fpath):
                st.image(fpath, caption=caption, use_container_width=True)
    with tabs[3]:
        attr_p = os.path.join(rep_dir, "attribution_summary.json")
        fig_p = os.path.join(figs_dir, "02_burning_attribution_by_city.png")
        if os.path.exists(fig_p):
            st.image(fig_p, use_container_width=True)
        if os.path.exists(attr_p):
            attr = json.load(open(attr_p))
            st.subheader("Source -> Receptor CPCB Transport Lag Validation")
            st.json(attr.get("source_receptor_lag_validation", {}))
            st.subheader("Per-Cluster 2025 Counterfactual Attribution & 90% Split Conformal Coverage")
            st.json(attr.get("clusters", {}))
    with tabs[4]:
        bench_p = os.path.join(rep_dir, "benchmark_summary.json")
        fig_p = os.path.join(figs_dir, "01_benchmark_accuracy_vs_physics.png")
        if os.path.exists(fig_p):
            st.image(fig_p, use_container_width=True)
        if os.path.exists(bench_p):
            st.json(json.load(open(bench_p)))
    with tabs[5]:
        onnx_p = os.path.join(rep_dir, "onnx_benchmark_summary.json")
        fig_p = os.path.join(figs_dir, "03_onnx_edge_deployment.png")
        if os.path.exists(fig_p):
            st.image(fig_p, use_container_width=True)
        if os.path.exists(onnx_p):
            st.json(json.load(open(onnx_p)))

elif mode.startswith("ISRO"):
    sum_path = os.path.join(ISRO_RES, "radiometric_summary.csv")
    if not os.path.exists(sum_path):
        st.error(f"No ISRO results in `{ISRO_RES}`. Run `python -m src.isro_pipeline` first.")
        st.stop()

    summary = pd.read_csv(sum_path)
    per_scene = pd.read_csv(os.path.join(ISRO_RES, "radiometric_per_scene.csv"))
    shifts = pd.read_csv(os.path.join(ISRO_RES, "registration_shifts.csv"))
    tabs = st.tabs(["Radiometric Metrics", "Seamless Mosaics", "Geometric Co-Registration", "INT8 Edge Benchmark", "GIS Layer"])

    with tabs[0]:
        st.subheader("Held-Out Test Radiometric Normalization Metrics")
        st.caption("Evaluated strictly on unseen region/season overlaps (lower RMSE, MAE, SAM, EMD, Seam-Jump; higher PSNR, SSIM).")
        st.dataframe(summary, width="stretch")
        st.subheader("Per-Scene Breakdown")
        st.dataframe(per_scene, width="stretch")
        hist_path = os.path.join(ISRO_RES, "training_history.csv")
        if os.path.exists(hist_path):
            st.subheader("RadNormUNet Training & Validation Loss")
            h_df = pd.read_csv(hist_path).set_index("epoch")
            st.line_chart(h_df)

    with tabs[1]:
        npz_path = os.path.join(ISRO_RES, "mosaic_examples.npz")
        if os.path.exists(npz_path):
            z = np.load(npz_path)
            keys = sorted({k.rsplit("__", 1)[0] for k in z.files})
            for k in keys:
                st.markdown(f"#### {k}")
                c = st.columns(3)
                c[0].image(np.transpose(z[f"{k}__raw"], (1, 2, 0)), caption="Raw Unnormalized (Hard Seam)", width="stretch")
                c[1].image(np.transpose(z[f"{k}__pif"], (1, 2, 0)), caption="PIF Linear Baseline (Feathered)", width="stretch")
                c[2].image(np.transpose(z[f"{k}__dl"], (1, 2, 0)), caption="Hybrid PIF + RadNormUNet (Seamless)", width="stretch")
        else:
            st.info("No mosaic examples found.")

    with tabs[2]:
        st.subheader("Pre-Mosaic Geometric Alignment (Optical-Optical & EOS-04 SAR-Optical)")
        st.dataframe(shifts[["region", "split", "sensor", "modality", "gsd_m", "season", "dx_m", "dy_m", "shift_m", "ncc", "success"]], width="stretch")

    with tabs[3]:
        bpath = os.path.join(ISRO_RES, "benchmark_isro.json")
        if os.path.exists(bpath):
            bench = json.load(open(bpath))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("FP32 -> INT8 Speedup", f"{bench['speedup_fp32_over_int8']}x")
            c2.metric("Model Size", f"{bench['fp32_size_mb']} -> {bench['int8_size_mb']} MB")
            c3.metric("Test PSNR (FP32 / INT8)", f"{bench['fp32_test_psnr_db']} / {bench['int8_test_psnr_db']} dB")
            c4.metric("PSNR Quantization Drop", f"{bench['psnr_drop_db']} dB")
            st.json(bench)
        else:
            st.info("No benchmark_isro.json found.")

    with tabs[4]:
        gp = os.path.join(ISRO_RES, "displacements.gpkg")
        if os.path.exists(gp):
            import geopandas as gpd
            gdf = gpd.read_file(gp)
            st.write(f"{len(gdf)} pre-mosaic shift vectors, CRS `{gdf.crs}`")
            st.dataframe(pd.DataFrame(gdf.drop(columns="geometry")), width="stretch")
            with open(gp, "rb") as f:
                st.download_button("Download ISRO Displacements GeoPackage", f, "displacements.gpkg")
        else:
            st.info("No GeoPackage exported.")
