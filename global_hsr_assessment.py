#!/usr/bin/env python3
"""
Global high-speed rail corridor heatwave assessment and continuous latitude-azimuth cooling nomogram.
- Level 1: 13 iconic heatwave-prone rail corridors across 4 continents (including Japan
  Tohoku N-S vs. Tokaido E-W same-latitude contrast pair & Australia Southern Hemisphere
  symmetry check at doy=29, exact solar-declination mirror of NH doy=213).
  Evaluated on representative 95th-percentile operational summer heatwave days (clear sky)
  plus IPCC AR6 regional warming deltas (Mid-Century SSP2-4.5 & Late-Century SSP5-8.5).
- Level 2: Continuous Global Latitude (20-55 deg N) x Full Track Azimuth (0-180 deg)
  cooling & afternoon-asymmetry adaptation nomogram (resolving NNE-SSW vs. NNW-SSE).
- Outputs:
    1) cee_v2/cee_v8_global_hsr.json
    2) cee_v2/Figures_v6/FigS2_Global_Latitude_Transferability.png (300 dpi, 4 panels)
"""
import os
import math
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "results")
FIG_PATH = os.path.join(OUT_DIR, "Figures_v6/FigS2_Global_Latitude_Transferability.png")
JSON_PATH = os.path.join(OUT_DIR, "cee_v8_global_hsr.json")

# ------------------------------------------------------------------
# 1. Exact UIC60 (60E1) Rail Profile & Coupled Transient Solver
# ------------------------------------------------------------------
def build_uic60_profile(n_sub=4):
    right_pts_mm = [
        (0.0, 0.0), (75.0, 0.0), (75.0, 11.5), (8.25, 31.5), (8.25, 121.5),
        (36.0, 128.5), (36.0, 159.0), (28.0, 170.5), (0.0, 172.0),
    ]
    left_pts_mm = [(-x, y) for (x, y) in reversed(right_pts_mm[1:-1])]
    poly_mm = right_pts_mm + left_pts_mm
    segments = []
    N = len(poly_mm)
    for k in range(N):
        x1, y1 = poly_mm[k]
        x2, y2 = poly_mm[(k + 1) % N]
        dx, dy = x2 - x1, y2 - y1
        edge_len = math.hypot(dx, dy)
        nx, ny = dy / edge_len, -dx / edge_len
        ym = 0.5 * (y1 + y2)
        if abs(y1) < 1e-6 and abs(y2) < 1e-6:
            region = "foot_bottom"
        elif abs(x1 - 8.25) < 1e-6 and abs(x2 - 8.25) < 1e-6:
            region = "web_right"
        elif abs(x1 + 8.25) < 1e-6 and abs(x2 + 8.25) < 1e-6:
            region = "web_left"
        elif ym > 121.0:
            region = "head"
        else:
            region = "foot_top"
        for s in range(n_sub):
            t0, t1 = s / n_sub, (s + 1) / n_sub
            sx1, sy1 = (x1 + t0 * dx) * 1e-3, (y1 + t0 * dy) * 1e-3
            sx2, sy2 = (x1 + t1 * dx) * 1e-3, (y1 + t1 * dy) * 1e-3
            segments.append({
                "x1": sx1, "y1": sy1, "x2": sx2, "y2": sy2,
                "xm": 0.5 * (sx1 + sx2), "ym": 0.5 * (sy1 + sy2),
                "nx": nx, "ny": ny, "length": (edge_len / n_sub) * 1e-3,
                "region": region,
            })
    return segments

def ray_intersects_segment(ox, oy, dx, dy, x1, y1, x2, y2):
    sx, sy = x2 - x1, y2 - y1
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-12:
        return False
    rx, ry = x1 - ox, y1 - oy
    t = (rx * sy - ry * sx) / denom
    u = (rx * dy - ry * dx) / denom
    return (t > 1e-6) and (0.0 <= u <= 1.0)

def compute_view_factors(segments, n_angles=180):
    eps_off = 1e-4
    angles = np.linspace(-math.pi, math.pi, n_angles, endpoint=False)
    for idx, seg in enumerate(segments):
        if seg["region"] == "foot_bottom":
            seg["F_sky"], seg["F_gnd"], seg["F_self"] = 0.0, 0.0, 0.0
            continue
        ox = seg["xm"] + eps_off * seg["nx"]
        oy = seg["ym"] + eps_off * seg["ny"]
        w_sky = w_gnd = w_self = 0.0
        for ang in angles:
            dx, dy = math.cos(ang), math.sin(ang)
            cos_th = dx * seg["nx"] + dy * seg["ny"]
            if cos_th <= 0.0:
                continue
            blocked = False
            for j, oseg in enumerate(segments):
                if j == idx:
                    continue
                if ray_intersects_segment(ox, oy, dx, dy, oseg["x1"], oseg["y1"], oseg["x2"], oseg["y2"]):
                    blocked = True
                    break
            if blocked:
                w_self += cos_th
            elif dy > 0.0:
                w_sky += cos_th
            else:
                w_gnd += cos_th
        tot = w_sky + w_gnd + w_self
        seg["F_sky"] = w_sky / tot if tot > 0 else 0.0
        seg["F_gnd"] = w_gnd / tot if tot > 0 else 0.0
        seg["F_self"] = w_self / tot if tot > 0 else 0.0
    return segments

def solar_position_local(hour_lst, doy=213, lat_deg=36.36):
    B = 2.0 * math.pi * (doy - 1) / 365.0
    decl = (0.006918 - 0.399912 * math.cos(B) + 0.070257 * math.sin(B)
            - 0.006758 * math.cos(2 * B) + 0.000907 * math.sin(2 * B)
            - 0.002697 * math.cos(3 * B) + 0.00148 * math.sin(3 * B))
    ha = math.radians(15.0 * (hour_lst - 12.0))
    lat = math.radians(lat_deg)
    sin_alt = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    alt = math.asin(max(-1.0, min(1.0, sin_alt)))
    if alt <= 0.0:
        return 0.0, 0.0
    cos_az = (math.sin(decl) - math.sin(lat) * math.sin(alt)) / (math.cos(lat) * math.cos(alt))
    cos_az = max(-1.0, min(1.0, cos_az))
    az = math.acos(cos_az)
    if ha > 0.0:
        az = 2.0 * math.pi - az
    return alt, az

def clear_sky_irradiance(alt, ghi_peak=850.0, alt_max=1.249):
    if alt <= math.radians(1.0):
        return 0.0, 0.0, 0.0
    sin_a = math.sin(alt)
    sin_a_max = math.sin(alt_max)
    am = 1.0 / (sin_a + 0.50572 * (math.degrees(alt) + 6.07995) ** (-1.6364))
    am_max = 1.0 / (sin_a_max + 0.50572 * (math.degrees(alt_max) + 6.07995) ** (-1.6364))
    tau = 0.78 if ghi_peak > 950.0 else 0.74
    raw = (tau ** (am ** 0.678)) * sin_a
    raw_max = (tau ** (am_max ** 0.678)) * sin_a_max
    ghi = ghi_peak * (raw / raw_max)
    dhi_frac = min(0.80, (0.11 if ghi_peak > 950.0 else 0.13) / (sin_a ** 0.30))
    dhi = ghi * dhi_frac
    dni = max(0.0, (ghi - dhi) / sin_a)
    return ghi, dni, dhi

def air_temperature(hour_lst, t_max, diurnal_range=9.5):
    t_min = t_max - diurnal_range
    t_pk = 15.25
    if 5.5 <= hour_lst <= t_pk:
        phase = (hour_lst - 5.5) / (t_pk - 5.5)
        return t_min + (t_max - t_min) * math.sin(0.5 * math.pi * phase)
    else:
        dt_cool = (hour_lst - t_pk) if hour_lst > t_pk else (hour_lst + 24.0 - t_pk)
        return t_max - (t_max - t_min) * (1.0 - math.exp(-2.1 * dt_cool / (24.0 - (t_pk - 5.5)))) / (1.0 - math.exp(-2.1))

def precompute_solar_day(segments, rail_azimuth_deg, doy, lat_deg):
    gamma = math.radians(rail_azimuth_deg)
    dt = 120.0
    hours = np.arange(5.0, 20.0 + 1e-9, dt / 3600.0)
    alt_max = max(solar_position_local(h, doy, lat_deg)[0] for h in np.linspace(11.5, 12.5, 41))
    eps_off = 1e-4
    n_seg = len(segments)
    n_t = len(hours)
    alts = np.zeros(n_t)
    cos_inc_mat = np.zeros((n_t, n_seg))
    for ti, h in enumerate(hours):
        alt, az = solar_position_local(h, doy, lat_deg)
        alts[ti] = alt
        if alt <= math.radians(1.0):
            continue
        sx_3d = math.cos(alt) * math.sin(az)
        sy_3d = math.cos(alt) * math.cos(az)
        sz_3d = math.sin(alt)
        s_perp = sx_3d * math.cos(gamma) - sy_3d * math.sin(gamma)
        s_vert = sz_3d
        mag_2d = math.hypot(s_perp, s_vert)
        if mag_2d < 1e-9:
            continue
        rx, ry = s_perp / mag_2d, s_vert / mag_2d
        for i, seg in enumerate(segments):
            if seg["region"] == "foot_bottom":
                continue
            dot = s_perp * seg["nx"] + s_vert * seg["ny"]
            if dot <= 0.0:
                continue
            ox = seg["xm"] + eps_off * seg["nx"]
            oy = seg["ym"] + eps_off * seg["ny"]
            shaded = False
            for j, oseg in enumerate(segments):
                if j == i:
                    continue
                if ray_intersects_segment(ox, oy, rx, ry, oseg["x1"], oseg["y1"], oseg["x2"], oseg["y2"]):
                    shaded = True
                    break
            if not shaded:
                cos_inc_mat[ti, i] = dot
    return hours, alts, alt_max, cos_inc_mat

def run_thermal_fast(segments, hours, alts, alt_max, cos_inc_mat, t_max_air, ghi_peak, apply_fabric=False):
    sigma = 5.670374419e-8
    C_rail = 60.21 * 407.0
    alpha_r, eps_r = 0.80, 0.80
    R_f = 0.490e-3 / 0.169
    alpha_f, eps_f = 1.0 - 0.853, 0.88
    h_conv, h_foot, eps_sky, rho_gnd = 6.5, 3.5, 0.88, 0.25
    dt = 120.0

    T_r = air_temperature(5.0, t_max_air) + 273.15
    T_max_rail = T_r
    for ti, h in enumerate(hours):
        T_a = air_temperature(h, t_max_air) + 273.15
        ghi, dni, dhi = clear_sky_irradiance(alts[ti], ghi_peak, alt_max)
        T_sky = (eps_sky ** 0.25) * T_a
        T_gnd = T_a + 0.018 * ghi

        Q_net = 0.0
        for i, seg in enumerate(segments):
            L = seg["length"]
            reg = seg["region"]
            if reg == "foot_bottom":
                Q_net += -h_foot * (T_r - T_gnd) * L
                continue
            is_fab = apply_fabric and (reg in ("web_right", "web_left"))
            alp = alpha_f if is_fab else alpha_r
            eps = eps_f if is_fab else eps_r
            q_beam = dni * cos_inc_mat[ti, i]
            q_diff = dhi * seg["F_sky"] + rho_gnd * ghi * seg["F_gnd"]
            q_sol = alp * (q_beam + q_diff)
            if is_fab:
                h_rad_sky = eps * sigma * (T_r + T_sky) * (T_r**2 + T_sky**2) * seg["F_sky"]
                h_rad_gnd = eps * sigma * (T_r + T_gnd) * (T_r**2 + T_gnd**2) * seg["F_gnd"]
                T_s = (q_sol + h_conv * T_a + h_rad_sky * T_sky + h_rad_gnd * T_gnd + T_r / R_f) / (
                    h_conv + h_rad_sky + h_rad_gnd + 1.0 / R_f
                )
                Q_net += ((T_s - T_r) / R_f) * L
            else:
                q_conv = h_conv * (T_a - T_r)
                q_rad = eps * sigma * (seg["F_sky"] * (T_sky**4 - T_r**4) + seg["F_gnd"] * (T_gnd**4 - T_r**4))
                Q_net += (q_sol + q_conv + q_rad) * L
        T_r += (Q_net / C_rail) * dt
        if T_r > T_max_rail:
            T_max_rail = T_r
    return T_max_rail - 273.15

def geodesic_azimuth(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    brng = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    return brng % 180.0

# ------------------------------------------------------------------
# 2. Define 13 Iconic Global Heatwave-Prone Rail Corridors
#    t_base = representative 95th-pct operational summer heatwave day T_max (deg C)
#    IPCC AR6 regional warming deltas (Mid SSP2-4.5 / Late SSP5-8.5 vs. ~2020s)
# ------------------------------------------------------------------
CORRIDORS = [
    {
        "id": 1, "code": "UK-ECML", "region": "Europe (WCE)", "country": "United Kingdom",
        "name": "East Coast Main Line (London–Edinburgh)",
        "p1": (51.53, -0.12), "p2": (55.95, -3.19), "route_km": 632,
        "t_base": 31.0, "ghi": 780.0, "dt_mid245": 1.8, "dt_late585": 4.2,
        "sft_c": 27.0, "thresh_local": 48.0, "thresh_note": "Network Rail 46–50°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 2, "code": "FR-TGV", "region": "Europe (WCE/MED)", "country": "France",
        "name": "TGV Sud-Est / Med (Paris–Lyon–Marseille)",
        "p1": (48.84, 2.37), "p2": (43.30, 5.38), "route_km": 750,
        "t_base": 34.0, "ghi": 850.0, "dt_mid245": 2.0, "dt_late585": 4.8,
        "sft_c": 26.0, "thresh_local": 55.0, "thresh_note": "UIC/SNCF ballasted 55°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 3, "code": "DE-ICE", "region": "Europe (WCE)", "country": "Germany",
        "name": "Rhine Valley ICE (Frankfurt–Basel)",
        "p1": (50.11, 8.66), "p2": (47.56, 7.60), "route_km": 335,
        "t_base": 33.0, "ghi": 820.0, "dt_mid245": 1.9, "dt_late585": 4.4,
        "sft_c": 25.0, "thresh_local": 55.0, "thresh_note": "DB/UIC ballasted 55°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 4, "code": "ES-AVE", "region": "Europe (MED)", "country": "Spain",
        "name": "AVE Madrid–Seville",
        "p1": (40.41, -3.69), "p2": (37.39, -5.98), "route_km": 471,
        "t_base": 38.5, "ghi": 950.0, "dt_mid245": 2.3, "dt_late585": 5.3,
        "sft_c": 30.0, "thresh_local": 58.0, "thresh_note": "MED high-SFT 58°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 5, "code": "IT-HSR", "region": "Europe (MED)", "country": "Italy",
        "name": "Frecciarossa (Milan–Rome–Naples)",
        "p1": (45.49, 9.20), "p2": (40.85, 14.27), "route_km": 780,
        "t_base": 35.0, "ghi": 900.0, "dt_mid245": 2.2, "dt_late585": 5.1,
        "sft_c": 29.0, "thresh_local": 55.0, "thresh_note": "RFI/UIC ballasted 55°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 6, "code": "KR-KTX", "region": "East Asia (EAS)", "country": "South Korea",
        "name": "KTX Gyeongbu (Seoul–Busan, Study Anchor)",
        "p1": (37.55, 126.97), "p2": (35.12, 129.04), "route_km": 417,
        "t_base": 34.0, "ghi": 850.0, "dt_mid245": 1.8, "dt_late585": 4.4,
        "sft_c": 28.5, "thresh_local": 55.0, "thresh_note": "KORAIL ballasted 55°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 7, "code": "JP-TOH", "region": "East Asia (EAS)", "country": "Japan",
        "name": "Tohoku Shinkansen (Tokyo–Morioka, N–S)",
        "p1": (35.68, 139.77), "p2": (39.70, 141.14), "route_km": 535,
        "t_base": 33.5, "ghi": 840.0, "dt_mid245": 1.8, "dt_late585": 4.3,
        "sft_c": 28.0, "thresh_local": 55.0, "thresh_note": "JR ballasted 55°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 8, "code": "JP-TOK", "region": "East Asia (EAS)", "country": "Japan",
        "name": "Tokaido Shinkansen (Tokyo–Osaka, E–W)",
        "p1": (35.68, 139.77), "p2": (34.73, 135.50), "route_km": 515,
        "t_base": 34.0, "ghi": 840.0, "dt_mid245": 1.8, "dt_late585": 4.3,
        "sft_c": 28.0, "thresh_local": 55.0, "thresh_note": "JR ballasted 55°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 9, "code": "CN-CRH", "region": "East Asia (EAS)", "country": "China",
        "name": "CRH Beijing–Shanghai",
        "p1": (39.86, 116.38), "p2": (31.19, 121.32), "route_km": 1318,
        "t_base": 35.5, "ghi": 880.0, "dt_mid245": 2.0, "dt_late585": 4.7,
        "sft_c": 30.0, "thresh_local": 58.0, "thresh_note": "CR slab/ballast 58°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 10, "code": "US-CAH", "region": "N. America (WNA)", "country": "USA",
        "name": "California HSR (Merced–Bakersfield)",
        "p1": (37.30, -120.48), "p2": (35.37, -119.02), "route_km": 275,
        "t_base": 39.5, "ghi": 980.0, "dt_mid245": 2.2, "dt_late585": 5.0,
        "sft_c": 38.0, "thresh_local": 60.0, "thresh_note": "FRA high-SFT 60°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 11, "code": "SA-HAR", "region": "Middle East (ARP)", "country": "Saudi Arabia",
        "name": "Haramain HSR (Medina–Jeddah–Mecca)",
        "p1": (24.47, 39.61), "p2": (21.42, 39.83), "route_km": 453,
        "t_base": 44.5, "ghi": 1020.0, "dt_mid245": 2.4, "dt_late585": 5.5,
        "sft_c": 40.0, "thresh_local": 65.0, "thresh_note": "Desert high-SFT slab 65°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 12, "code": "IN-MAH", "region": "South Asia (SAS)", "country": "India",
        "name": "Mumbai–Ahmedabad HSR",
        "p1": (19.07, 72.88), "p2": (23.03, 72.58), "route_km": 508,
        "t_base": 40.5, "ghi": 950.0, "dt_mid245": 1.9, "dt_late585": 4.4,
        "sft_c": 36.0, "thresh_local": 60.0, "thresh_note": "Subtropical slab 60°C",
        "hemisphere": "NH", "doy": 213,
    },
    {
        "id": 13, "code": "AU-SYD", "region": "Oceania (EAU, SH)", "country": "Australia",
        "name": "Sydney–Melbourne Corridor (SH Mirror)",
        "p1": (-33.88, 151.21), "p2": (-37.82, 144.95), "route_km": 878,
        "t_base": 36.5, "ghi": 950.0, "dt_mid245": 1.7, "dt_late585": 4.1,
        "sft_c": 38.0, "thresh_local": 58.0, "thresh_note": "ARTC SFT 38°C / 58°C",
        "hemisphere": "SH", "doy": 29,
    },
]

def main():
    print("Building UIC60 profile & view factors...")
    segs = compute_view_factors(build_uic60_profile(n_sub=4), n_angles=180)
    DF_DT_KN = 18.52305
    DSIG_DT_MPA = 2.415

    # --- LEVEL 1: 13 GLOBAL CORRIDORS ---
    print("Simulating 13 global heatwave-prone rail corridors (95th-pct operational heatwave day)...")
    corridor_results = []
    for c in CORRIDORS:
        lat_mid = 0.5 * (c["p1"][0] + c["p2"][0])
        lon_mid = 0.5 * (c["p1"][1] + c["p2"][1])
        az = geodesic_azimuth(c["p1"][0], c["p1"][1], c["p2"][0], c["p2"][1])
        hours, alts, alt_max, cos_inc = precompute_solar_day(segs, az, c["doy"], lat_mid)
        _, _, _, cos_inc_ew = precompute_solar_day(segs, 90.0, c["doy"], lat_mid)

        t_bare_base = run_thermal_fast(segs, hours, alts, alt_max, cos_inc, c["t_base"], c["ghi"], False)
        t_fab_base = run_thermal_fast(segs, hours, alts, alt_max, cos_inc, c["t_base"], c["ghi"], True)
        t_bare_ew = run_thermal_fast(segs, hours, alts, alt_max, cos_inc_ew, c["t_base"], c["ghi"], False)

        t_bare_mid = run_thermal_fast(segs, hours, alts, alt_max, cos_inc, c["t_base"] + c["dt_mid245"], c["ghi"], False)
        t_fab_mid = run_thermal_fast(segs, hours, alts, alt_max, cos_inc, c["t_base"] + c["dt_mid245"], c["ghi"], True)

        t_bare_late = run_thermal_fast(segs, hours, alts, alt_max, cos_inc, c["t_base"] + c["dt_late585"], c["ghi"], False)
        t_fab_late = run_thermal_fast(segs, hours, alts, alt_max, cos_inc, c["t_base"] + c["dt_late585"], c["ghi"], True)

        cooling_base = t_bare_base - t_fab_base
        az_penalty = t_bare_base - t_bare_ew
        force_relief_kn = cooling_base * DF_DT_KN
        stress_relief_mpa = cooling_base * DSIG_DT_MPA

        thr = c["thresh_local"]
        if t_fab_late <= thr:
            regime = "Regime 1: Passive-Sufficient to 2100"
            regime_id = 1
        elif t_fab_mid <= thr:
            regime = "Regime 2: Passive to Mid-Century, Hybrid Late"
            regime_id = 2
        else:
            regime = "Regime 3: Immediate Hybrid Required"
            regime_id = 3

        t_tip_local = c["t_base"] + (thr - t_fab_base) / 1.01
        res = {
            **c,
            "lat_mid": round(lat_mid, 2),
            "lon_mid": round(lon_mid, 2),
            "azimuth_deg": round(az, 1),
            "t_bare_base": round(t_bare_base, 2),
            "t_fab_base": round(t_fab_base, 2),
            "cooling_base": round(cooling_base, 2),
            "az_penalty_vs_ew": round(az_penalty, 2),
            "t_bare_mid245": round(t_bare_mid, 2),
            "t_fab_mid245": round(t_fab_mid, 2),
            "t_bare_late585": round(t_bare_late, 2),
            "t_fab_late585": round(t_fab_late, 2),
            "force_relief_kn": round(force_relief_kn, 1),
            "stress_relief_mpa": round(stress_relief_mpa, 2),
            "margin_base": round(thr - t_fab_base, 2),
            "margin_mid245": round(thr - t_fab_mid, 2),
            "margin_late585": round(thr - t_fab_late, 2),
            "t_tip_local_air": round(t_tip_local, 1),
            "regime_id": regime_id,
            "regime": regime,
        }
        corridor_results.append(res)
        print(f"  [{res['code']:6s}] lat={lat_mid:6.1f} az={az:5.1f}° | Bare={t_bare_base:5.1f} Fab={t_fab_base:5.1f} dT={cooling_base:4.2f}°C (F={force_relief_kn:5.1f} kN) | Thr={thr:4.0f}°C | MidFab={t_fab_mid:5.1f} LateFab={t_fab_late:5.1f} -> R{regime_id}")

    # --- LEVEL 2: CONTINUOUS GLOBAL LATITUDE (20-55°N) x FULL AZIMUTH (0-180°) NOMOGRAM ---
    print("Computing Level 2 Global Latitude (20-55°N) x Full Azimuth (0-180°) Nomogram...")
    lats_grid = [20, 25, 30, 35, 40, 45, 50, 55]
    azs_grid = list(range(0, 181, 15))  # 0, 15, ..., 180 (13 pts)
    cooling_mat = np.zeros((len(lats_grid), len(azs_grid)))
    bare_mat = np.zeros((len(lats_grid), len(azs_grid)))
    penalty_mat = np.zeros((len(lats_grid), len(azs_grid)))

    T_REF_NOM = 36.0
    GHI_REF_NOM = 900.0
    ew_idx = azs_grid.index(90)
    for li, lat_g in enumerate(lats_grid):
        for ai, az_g in enumerate(azs_grid):
            hours, alts, alt_max, cos_inc = precompute_solar_day(segs, az_g, 213, float(lat_g))
            tb = run_thermal_fast(segs, hours, alts, alt_max, cos_inc, T_REF_NOM, GHI_REF_NOM, False)
            tf = run_thermal_fast(segs, hours, alts, alt_max, cos_inc, T_REF_NOM, GHI_REF_NOM, True)
            bare_mat[li, ai] = round(tb, 2)
            cooling_mat[li, ai] = round(tb - tf, 2)
        for ai in range(len(azs_grid)):
            penalty_mat[li, ai] = round(bare_mat[li, ai] - bare_mat[li, ew_idx], 2)

    max_idx = np.unravel_index(np.argmax(cooling_mat), cooling_mat.shape)
    min_idx = np.unravel_index(np.argmin(cooling_mat), cooling_mat.shape)
    print(f"  Nomogram cooling range: min={cooling_mat[min_idx]:.2f}°C (lat={lats_grid[min_idx[0]]}°, az={azs_grid[min_idx[1]]}°) "
          f"to max={cooling_mat[max_idx]:.2f}°C (lat={lats_grid[max_idx[0]]}°, az={azs_grid[max_idx[1]]}°)")

    payload = {
        "meta": {
            "model": "UIC60 (60E1) 2D ray-traced transient thermal model (rail_sim.py physics, local solar time)",
            "nh_doy": 213,
            "sh_doy": 29,
            "design_day_basis": "95th-percentile operational clear-sky summer heatwave day",
            "nomogram_t_air_c": T_REF_NOM,
            "nomogram_ghi_wm2": GHI_REF_NOM,
            "cwr_df_dt_kn_per_k": DF_DT_KN,
            "cwr_dsig_dt_mpa_per_k": DSIG_DT_MPA,
        },
        "corridors": corridor_results,
        "nomogram": {
            "latitudes_deg": lats_grid,
            "azimuths_deg": azs_grid,
            "cooling_dt_c": cooling_mat.tolist(),
            "bare_peak_c": bare_mat.tolist(),
            "azimuth_penalty_vs_ew_c": penalty_mat.tolist(),
            "peak_cooling_c": float(cooling_mat[max_idx]),
            "peak_cooling_lat": lats_grid[max_idx[0]],
            "peak_cooling_az": azs_grid[max_idx[1]],
            "min_cooling_c": float(cooling_mat[min_idx]),
            "min_cooling_lat": lats_grid[min_idx[0]],
            "min_cooling_az": azs_grid[min_idx[1]],
        },
        "summary_stats": {
            "n_corridors": len(corridor_results),
            "regime_counts": {
                "R1_passive_to_2100": sum(1 for r in corridor_results if r["regime_id"] == 1),
                "R2_passive_mid_hybrid_late": sum(1 for r in corridor_results if r["regime_id"] == 2),
                "R3_immediate_hybrid": sum(1 for r in corridor_results if r["regime_id"] == 3),
            },
            "japan_tohoku_vs_tokaido": {
                "tohoku_cooling_c": next(r["cooling_base"] for r in corridor_results if r["code"] == "JP-TOH"),
                "tokaido_cooling_c": next(r["cooling_base"] for r in corridor_results if r["code"] == "JP-TOK"),
                "tohoku_az_penalty_c": next(r["az_penalty_vs_ew"] for r in corridor_results if r["code"] == "JP-TOH"),
                "tokaido_az_penalty_c": next(r["az_penalty_vs_ew"] for r in corridor_results if r["code"] == "JP-TOK"),
            },
        },
    }
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved JSON -> {JSON_PATH}")

    # ------------------------------------------------------------------
    # 3. Render Publication-Grade 4-Panel FigS2 (300 dpi)
    # ------------------------------------------------------------------
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(15.8, 11.4), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.27, left=0.06, right=0.96, top=0.91, bottom=0.07)

    REGIME_COLORS = {1: "#1B9E77", 2: "#E68A00", 3: "#C0392B"}
    REGIME_LABELS = {
        1: "Regime 1: Passive-Sufficient to 2100",
        2: "Regime 2: Passive to Mid-Century -> Hybrid Late",
        3: "Regime 3: Immediate Hybrid Required",
    }

    # --- Panel (a): Global Map of 13 Heatwave-Prone HSR Corridors ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#EEF5FA")

    continents = [
        [(-165, 65), (-140, 69), (-100, 68), (-80, 62), (-62, 50), (-75, 35), (-82, 25),
         (-98, 25), (-105, 19), (-118, 32), (-125, 48), (-145, 60), (-165, 65)],
        [(-80, 10), (-60, 10), (-35, -6), (-42, -23), (-55, -35), (-68, -54), (-75, -45),
         (-72, -18), (-81, -4), (-80, 10)],
        [(-10, 36), (0, 38), (12, 44), (25, 38), (38, 46), (55, 60), (40, 68), (15, 69),
         (5, 60), (-5, 50), (-10, 43), (-10, 36)],
        [(-6, 50), (2, 51), (-1, 58), (-6, 57), (-6, 50)],
        [(-17, 15), (-6, 35), (12, 37), (33, 31), (43, 12), (51, 11), (40, -10), (32, -26),
         (18, -34), (12, -18), (8, 4), (-8, 5), (-17, 15)],
        [(35, 36), (48, 30), (60, 22), (72, 22), (78, 8), (88, 22), (100, 13), (108, 20),
         (122, 31), (129, 35), (132, 43), (142, 55), (165, 65), (120, 72), (65, 70),
         (55, 55), (42, 44), (35, 36)],
        [(35, 30), (48, 30), (59, 22), (52, 16), (44, 13), (39, 21), (35, 30)],
        [(130, 31), (136, 34), (141, 36), (145, 43), (140, 42), (135, 36), (130, 33), (130, 31)],
        [(114, -22), (130, -12), (143, -12), (153, -27), (150, -37), (138, -35), (115, -34), (114, -22)],
    ]
    for poly in continents:
        xs, ys = zip(*poly)
        ax_a.fill(xs, ys, facecolor="#E2E4DE", edgecolor="#9AA3A8", linewidth=0.65, zorder=1)

    for lat_line in [-35, 0, 23.5, 35, 50]:
        ls = "--" if lat_line != 0 else "-"
        ax_a.axhline(lat_line, color="#9EB2BF", lw=0.6, ls=ls, alpha=0.65, zorder=0)

    label_offsets = {
        "UK-ECML": (-24, 10), "FR-TGV": (-28, -2), "DE-ICE": (22, 11),
        "ES-AVE": (-28, -12), "IT-HSR": (22, -8), "KR-KTX": (-10, 14),
        "JP-TOH": (18, 12), "JP-TOK": (20, -10), "CN-CRH": (-24, -10),
        "US-CAH": (24, 6), "SA-HAR": (-16, -15), "IN-MAH": (18, -11),
        "AU-SYD": (-26, 8),
    }

    for r in corridor_results:
        col = REGIME_COLORS[r["regime_id"]]
        ax_a.plot([r["p1"][1], r["p2"][1]], [r["p1"][0], r["p2"][0]], color=col, lw=2.4, zorder=3)
        ax_a.scatter([r["lon_mid"]], [r["lat_mid"]], s=46, color=col, edgecolor="white", linewidth=0.9, zorder=4)
        dx, dy = label_offsets[r["code"]]
        ax_a.annotate(
            f"{r['code']}\n(-{r['cooling_base']:.1f}°C)",
            xy=(r["lon_mid"], r["lat_mid"]),
            xytext=(r["lon_mid"] + dx, r["lat_mid"] + dy),
            fontsize=6.4, fontweight="bold", color="#1A252F",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col, lw=0.75, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=0, shrinkB=2),
            zorder=5,
        )

    ax_a.set_xlim(-145, 178)
    ax_a.set_ylim(-50, 74)
    ax_a.set_xlabel("Longitude (°E)", fontsize=9.5, fontweight="bold")
    ax_a.set_ylabel("Latitude (°N)", fontsize=9.5, fontweight="bold")
    ax_a.set_title("(a) Global 13-Corridor Passive Cooling & Adaptation Regimes",
                   fontsize=10.5, fontweight="bold", pad=8)
    leg_handles = [mpatches.Patch(color=REGIME_COLORS[k], label=REGIME_LABELS[k]) for k in (1, 2, 3)]
    ax_a.legend(handles=leg_handles, loc="lower left", fontsize=6.9, framealpha=0.95, edgecolor="#CBD5E1")

    # --- Panel (b): Peak Rail Temperature (Bare vs. Fabric) vs. National Thresholds ---
    ax_b = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(corridor_results))
    codes = [f"{r['code']} ({abs(r['lat_mid']):.0f}°{'N' if r['hemisphere']=='NH' else 'S'}, {r['azimuth_deg']:.0f}°)"
             for r in corridor_results]
    bare_b = [r["t_bare_base"] for r in corridor_results]
    fab_b = [r["t_fab_base"] for r in corridor_results]
    fab_m = [r["t_fab_mid245"] for r in corridor_results]
    fab_l = [r["t_fab_late585"] for r in corridor_results]
    thrs = [r["thresh_local"] for r in corridor_results]

    ax_b.barh(y_pos + 0.18, bare_b, height=0.34, color="#D95F02", alpha=0.82, label="Bare rail (Baseline 95th-pct)")
    ax_b.barh(y_pos - 0.18, fab_b, height=0.34, color="#1F78B4", alpha=0.90, label="90 mm Fabric (Baseline)")
    ax_b.scatter(fab_m, y_pos - 0.18, marker="o", s=22, color="#E68A00", edgecolor="white", lw=0.4, zorder=5,
                 label="90 mm Fabric (Mid SSP2-4.5)")
    ax_b.scatter(fab_l, y_pos - 0.18, marker="D", s=24, color="#6A3D9A", zorder=5,
                 label="90 mm Fabric (Late SSP5-8.5)")
    ax_b.scatter(thrs, y_pos, marker="|", s=145, linewidths=2.2, color="#111111", zorder=6,
                 label="Local slow-order threshold")

    for i, r in enumerate(corridor_results):
        ax_b.text(max(r["t_bare_base"], r["t_fab_late585"]) + 0.5, i,
                  f"-{r['cooling_base']:.1f}°C",
                  va="center", ha="left", fontsize=6.9, fontweight="bold",
                  color=REGIME_COLORS[r["regime_id"]])

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(codes, fontsize=7.6)
    ax_b.invert_yaxis()
    ax_b.set_xlim(42, 76)
    ax_b.axvline(55.0, color="#7F8C8D", ls=":", lw=1.0, alpha=0.8)
    ax_b.text(55.3, 12.6, "55°C UIC", fontsize=6.8, color="#566573")
    ax_b.set_xlabel("Peak Rail Temperature (°C)", fontsize=9.5, fontweight="bold")
    ax_b.set_title("(b) Bare vs. Fabric Peaks (Baseline to SSP5-8.5) vs. Local Thresholds",
                   fontsize=10.5, fontweight="bold", pad=8)
    ax_b.grid(axis="x", alpha=0.25)
    ax_b.legend(loc="upper right", fontsize=6.7, framealpha=0.95, edgecolor="#CBD5E1")

    # --- Panel (c): Level 2 Global Latitude x Full Azimuth (0-180°) Cooling Nomogram ---
    ax_c = fig.add_subplot(gs[1, 0])
    AZ_M, LAT_M = np.meshgrid(azs_grid, lats_grid)
    cf = ax_c.contourf(AZ_M, LAT_M, cooling_mat, levels=np.linspace(1.8, 6.0, 22), cmap="YlGnBu")
    cs = ax_c.contour(AZ_M, LAT_M, cooling_mat, levels=[2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5],
                      colors="#1A252F", linewidths=0.85)
    ax_c.clabel(cs, inline=True, fontsize=7.4, fmt="%.1f°C")
    cbar = fig.colorbar(cf, ax=ax_c, pad=0.02)
    cbar.set_label("Fabric Peak Cooling ΔT (°C) at 36°C / 900 W m⁻²", fontsize=8.4, fontweight="bold")

    nom_offsets = {
        "UK-ECML": (-20, -1.7), "FR-TGV": (-19, -1.6), "DE-ICE": (15, 1.2),
        "ES-AVE": (15, 1.1), "IT-HSR": (-17, 1.5), "KR-KTX": (-19, -2.1),
        "JP-TOH": (-7, -2.2), "JP-TOK": (15, -1.5), "CN-CRH": (14, -2.1),
        "US-CAH": (-18, 1.8), "SA-HAR": (-19, 1.4), "IN-MAH": (-19, -1.6),
        "AU-SYD": (12, 1.5),
    }
    for r in corridor_results:
        az_plot = r["azimuth_deg"]
        lat_abs = abs(r["lat_mid"])
        col = REGIME_COLORS[r["regime_id"]]
        ax_c.scatter([az_plot], [lat_abs], s=44, color=col, edgecolor="white", linewidth=0.9, zorder=5)
        dx_n, dy_n = nom_offsets[r["code"]]
        ax_c.text(az_plot + dx_n, lat_abs + dy_n, r["code"], fontsize=6.4, fontweight="bold",
                  color="#111111", ha="center", va="center",
                  bbox=dict(boxstyle="round,pad=0.11", fc="white", ec=col, lw=0.55, alpha=0.84), zorder=6)

    ax_c.axvline(90, color="#FFFFFF", ls="--", lw=1.0, alpha=0.85)
    ax_c.axhline(47.0, color="#FFFFFF", ls=":", lw=0.95, alpha=0.85)
    ax_c.text(90, 56.6, "High-Lat E–W Unshading (>47°N)", ha="center", va="top", fontsize=6.9, fontweight="bold",
              color="#1A252F", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#1A252F", lw=0.5, alpha=0.88))
    ax_c.text(136, 28.2, "Mid-Lat NNW–SSE\nAfternoon Peak", ha="center", va="center", fontsize=6.8, fontweight="bold",
              color="#FFFFFF", bbox=dict(boxstyle="round,pad=0.18", fc="#0B3C5D", ec="none", alpha=0.85))
    ax_c.text(90, 23.5, "Low/Mid-Lat\nE–W Min", ha="center", va="center", fontsize=6.8, fontweight="bold",
              color="#1A252F", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#7F8C8D", lw=0.5, alpha=0.82))

    ax_c.set_xlim(-4, 184)
    ax_c.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax_c.set_xticklabels(["0°\n(N–S)", "30°\n(NNE)", "60°\n(ENE)", "90°\n(E–W)", "120°\n(WNW)", "150°\n(NNW)", "180°\n(N–S)"], fontsize=7.6)
    ax_c.set_ylim(18, 57.5)
    ax_c.set_xlabel("Corridor Track Azimuth (0°–180° Clockwise from North)", fontsize=9.2, fontweight="bold")
    ax_c.set_ylabel("Absolute Latitude (|φ|, °N/S)", fontsize=9.5, fontweight="bold")
    ax_c.set_title("(c) Level 2 Global Latitude × Full Azimuth Cooling Nomogram",
                   fontsize=10.5, fontweight="bold", pad=8)

    # --- Panel (d): CWR Axial Buckling Force Relief & Azimuth Penalty ---
    ax_d = fig.add_subplot(gs[1, 1])
    x_pos = np.arange(len(corridor_results))
    f_rel = [r["force_relief_kn"] for r in corridor_results]
    az_pen = [r["az_penalty_vs_ew"] for r in corridor_results]
    bar_cols = [REGIME_COLORS[r["regime_id"]] for r in corridor_results]

    bars = ax_d.bar(x_pos, f_rel, width=0.58, color=bar_cols, alpha=0.86, edgecolor="#2C3E50", linewidth=0.6)
    ax_d.set_ylabel("UIC60 CWR Thermal Force Relief (kN)", fontsize=9.5, fontweight="bold", color="#1A252F")
    ax_d.set_ylim(0, 112)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels([r["code"] for r in corridor_results], rotation=40, ha="right", fontsize=7.6, fontweight="bold")
    ax_d.grid(axis="y", alpha=0.25)

    for b, val in zip(bars, f_rel):
        ax_d.text(b.get_x() + b.get_width() / 2.0, val + 1.8, f"{val:.0f}",
                  ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1A252F")

    ax_d2 = ax_d.twinx()
    ax_d2.plot(x_pos, az_pen, color="#1F4E79", marker="o", ms=5.0, lw=1.6, ls="--",
               label="Azimuth heating penalty vs. E–W (°C)")
    ax_d2.set_ylabel("Bare-Rail Azimuth Penalty vs. E–W (°C)", fontsize=9.2, fontweight="bold", color="#1F4E79")
    ax_d2.axhline(0.0, color="#1F4E79", ls=":", lw=0.8, alpha=0.6)
    ax_d2.set_ylim(-2.9, 3.6)
    ax_d2.tick_params(axis="y", colors="#1F4E79")
    ax_d2.legend(loc="upper right", fontsize=7.3, framealpha=0.92)

    ax_d.set_title("(d) CWR Buckling Force Relief & Corridor Azimuth Penalty",
                   fontsize=10.5, fontweight="bold", pad=8)

    fig.suptitle(
        "Supplementary Fig. S2 | Global Transferability Across 13 Heatwave-Prone HSR Corridors & Full Latitude–Azimuth Nomogram",
        fontsize=11.8, fontweight="bold", y=0.968, color="#0F172A"
    )
    plt.savefig(FIG_PATH, dpi=300)
    plt.close(fig)
    print(f"Rendered 300-dpi figure -> {FIG_PATH}")

if __name__ == "__main__":
    main()
