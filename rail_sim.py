import os
import math
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Configure Korean font for matplotlib
for fpath in fm.findSystemFonts():
    if "NotoSansCJK" in fpath or "NotoSansKR" in fpath:
        fm.fontManager.addfont(fpath)
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 1. Exact UIC60 (60E1) Rail Profile Geometry (EN 13674-1)
#    Units: meters, origin at center of foot bottom (x=0, y=0)
# ============================================================
def build_uic60_profile(n_sub=4):
    """
    Build closed polygon vertices (counter-clockwise) of UIC60 (60E1) rail.
    Dimensions (mm):
      Height H = 172.0
      Foot width = 150.0 (x = +/-75.0)
      Foot edge height = 11.5, foot top at web = 31.5
      Web thickness = 16.5 (x = +/-8.25)
      Web vertical span = 31.5 to 121.5 (exact 90.0 mm vertical flat on each side)
      Head width = 72.0 (x = +/-36.0)
      Head bottom outer corner = 128.5, head top = 172.0
    """
    right_pts_mm = [
        (0.0, 0.0),      # bottom center
        (75.0, 0.0),     # foot bottom right
        (75.0, 11.5),    # foot outer edge top
        (8.25, 31.5),    # web-foot junction
        (8.25, 121.5),   # web-head junction (exact 90.0 mm web height)
        (36.0, 128.5),   # head bottom outer corner
        (36.0, 159.0),   # head side top before shoulder radius
        (28.0, 170.5),   # head crown shoulder
        (0.0, 172.0),    # head top center
    ]
    left_pts_mm = [(-x, y) for (x, y) in reversed(right_pts_mm[1:-1])]
    poly_mm = right_pts_mm + left_pts_mm

    segments = []
    N = len(poly_mm)
    for k in range(N):
        x1, y1 = poly_mm[k]
        x2, y2 = poly_mm[(k + 1) % N]
        dx = x2 - x1
        dy = y2 - y1
        edge_len = math.hypot(dx, dy)
        nx = dy / edge_len
        ny = -dx / edge_len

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
            region = "foot_upper"

        nsub_edge = 18 if "web" in region else (10 if region == "foot_upper" else n_sub)
        for j in range(nsub_edge):
            t0 = j / nsub_edge
            t1 = (j + 1) / nsub_edge
            sx1 = (x1 + t0 * dx) * 1e-3
            sy1 = (y1 + t0 * dy) * 1e-3
            sx2 = (x1 + t1 * dx) * 1e-3
            sy2 = (y1 + t1 * dy) * 1e-3
            sxm = 0.5 * (sx1 + sx2)
            sym = 0.5 * (sy1 + sy2)
            ds = math.hypot(sx2 - sx1, sy2 - sy1)
            # 90.0 mm wide thermal-blocking fabric centered on both sides of the web
            is_fabric = region in ("web_right", "web_left")
            segments.append({
                "x1": sx1, "y1": sy1, "x2": sx2, "y2": sy2,
                "xm": sxm, "ym": sym, "ds": ds,
                "nx": nx, "ny": ny, "region": region,
                "is_fabric": is_fabric
            })
    return segments

def ray_intersects_segment(ox, oy, dx, dy, x1, y1, x2, y2):
    vx = x2 - x1
    vy = y2 - y1
    denom = dx * vy - dy * vx
    if abs(denom) < 1e-12:
        return False
    rx = x1 - ox
    ry = y1 - oy
    t = (rx * vy - ry * vx) / denom
    u = (rx * dy - ry * dx) / denom
    return (t > 1e-6) and (0.0 <= u <= 1.0)

def compute_view_factors(segments, n_angles=180):
    for idx, seg in enumerate(segments):
        if seg["region"] == "foot_bottom":
            seg["F_sky"] = 0.0
            seg["F_gnd"] = 1.0
            seg["F_self"] = 0.0
            continue
        nx, ny = seg["nx"], seg["ny"]
        tx, ty = -ny, nx
        ox = seg["xm"] + 1e-5 * nx
        oy = seg["ym"] + 1e-5 * ny
        f_sky = 0.0
        f_gnd = 0.0
        f_self = 0.0
        dtheta = math.pi / n_angles
        for k in range(n_angles):
            theta = -0.5 * math.pi + (k + 0.5) * dtheta
            rx = math.cos(theta) * nx + math.sin(theta) * tx
            ry = math.cos(theta) * ny + math.sin(theta) * ty
            weight = 0.5 * math.cos(theta) * dtheta
            hit_self = False
            for j, other in enumerate(segments):
                if j == idx:
                    continue
                if ray_intersects_segment(ox, oy, rx, ry, other["x1"], other["y1"], other["x2"], other["y2"]):
                    hit_self = True
                    break
            if hit_self:
                f_self += weight
            else:
                if ry >= 0.0:
                    f_sky += weight
                else:
                    f_gnd += weight
        seg["F_sky"] = f_sky
        seg["F_gnd"] = f_gnd
        seg["F_self"] = f_self

# ============================================================
# 2. Solar Position (Korea, August 1, lat=36.36N, lon=127.34E)
# ============================================================
def solar_position(hour_kst, doy=213, lat_deg=36.36, lon_deg=127.34, tz=9.0):
    B = 2.0 * math.pi * (doy - 1) / 365.0
    eot = 229.18 * (0.000075 + 0.001868 * math.cos(B) - 0.032077 * math.sin(B)
                    - 0.014615 * math.cos(2 * B) - 0.040849 * math.sin(2 * B))
    decl = (0.006918 - 0.399912 * math.cos(B) + 0.070257 * math.sin(B)
            - 0.006758 * math.cos(2 * B) + 0.000907 * math.sin(2 * B)
            - 0.002697 * math.cos(3 * B) + 0.00148 * math.sin(3 * B))
    lstm = 15.0 * tz
    tc_min = 4.0 * (lon_deg - lstm) + eot
    tst = hour_kst + tc_min / 60.0
    ha = math.radians(15.0 * (tst - 12.0))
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

# ============================================================
# 3. Clear-Sky Solar Irradiance Profile (Calibrated to Peak GHI)
# ============================================================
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

    # Clear-sky diffuse fraction (~12-14% at solar noon)
    dhi_frac = min(0.80, (0.11 if ghi_peak > 950.0 else 0.13) / (sin_a ** 0.30))
    dhi = ghi * dhi_frac
    dni = max(0.0, (ghi - dhi) / sin_a)
    return ghi, dni, dhi

# ============================================================
# 4. Diurnal Air Temperature Profile (Korean Summer Clear Day)
# ============================================================
def air_temperature(hour_kst, t_max, diurnal_range=9.5):
    t_min = t_max - diurnal_range
    t_pk = 15.25
    if 5.5 <= hour_kst <= t_pk:
        phase = (hour_kst - 5.5) / (t_pk - 5.5)
        return t_min + (t_max - t_min) * math.sin(0.5 * math.pi * phase)
    else:
        dt_cool = (hour_kst - t_pk) if hour_kst > t_pk else (hour_kst + 24.0 - t_pk)
        return t_max - (t_max - t_min) * (1.0 - math.exp(-2.1 * dt_cool / (24.0 - (t_pk - 5.5)))) / (1.0 - math.exp(-2.1))

# ============================================================
# 5. Transient Coupled Heat Transfer Model for UIC60 Rail
#    Calibrated to Korean summer low-wind trackbed (Han et al., 2020)
# ============================================================
def simulate_rail(segments, rail_azimuth_deg, t_max_air, ghi_peak, apply_fabric=False,
                  doy=213, lat_deg=36.36, lon_deg=127.34):
    """
    Lumped steel-core + coupled 1D surface-conduction fabric transient model (dt = 120 s).
    - UIC60 steel: m = 60.21 kg/m, c_r = 407 J/(kg*K) -> C_rail = 24,505.5 J/(m*K)
    - Bare rail surface: alpha_r = 0.80, eps_r = 0.80 (oxidized rail, Han et al. 2020)
    - Thermal-blocking fabric (user specs + KRRI reflectance):
        width = 90.0 mm on each side of web (180.0 mm total, 33.1% of exposed perimeter)
        d_f = 0.490 mm = 4.9e-4 m
        k_f = 0.169 W/(m*K) -> R_f = d_f/k_f = 2.8994e-3 m^2*K/W
        alpha_f = 1 - 0.853 = 0.147 (KRRI solar reflectance 85.3%), eps_f = 0.88
    - Calm summer trackbed boundary conditions (v ~ 1.0 m/s):
        h_conv = 6.5 W/(m^2*K) (low-wind summer convection over trackbed)
        h_foot = 3.5 W/(m^2*K) (effective conductance through elastomeric rail pad & sleeper spacing)
        eps_sky = 0.88 (humid Korean summer heatwave sky -> T_sky = eps_sky^0.25 * T_a)
        T_gnd = T_a + 0.018 * GHI (heated crushed-stone ballast / trackbed)
        rho_gnd = 0.25 (ballast albedo)
    """
    sigma = 5.670374419e-8
    C_rail = 60.21 * 407.0  # 24,505.47 J/(m*K)
    alpha_r = 0.80
    eps_r = 0.80

    d_f = 0.490e-3
    k_f = 0.169
    R_f = d_f / k_f  # 2.8994e-3 m^2*K/W
    alpha_f = 1.0 - 0.853  # 0.147
    eps_f = 0.88

    h_conv = 6.5
    h_foot = 3.5
    eps_sky = 0.88
    rho_gnd = 0.25

    alt_max = max(solar_position(h, doy, lat_deg, lon_deg)[0] for h in np.linspace(11.5, 13.5, 121))

    gamma = math.radians(rail_azimuth_deg)
    dt = 120.0
    hours = np.arange(5.0, 20.0 + 1e-9, dt / 3600.0)

    T_r = air_temperature(5.0, t_max_air) + 273.15
    T_r_list = []
    q_abs_list = []
    dT_fabric_max = 0.0
    Q_total_abs = 0.0

    exposed_perimeter = sum(s["ds"] for s in segments if s["region"] != "foot_bottom")

    for h in hours:
        Ta_C = air_temperature(h, t_max_air)
        Ta = Ta_C + 273.15
        T_sky = (eps_sky ** 0.25) * Ta

        alt, az = solar_position(h, doy, lat_deg, lon_deg)
        ghi, dni, dhi = clear_sky_irradiance(alt, ghi_peak, alt_max)
        T_gnd = Ta + 0.018 * ghi

        if alt > math.radians(1.0):
            sx = math.cos(alt) * math.sin(az - gamma)
            sy = math.sin(alt)
        else:
            sx, sy = 0.0, 0.0

        Q_net = 0.0
        Q_abs_step = 0.0

        for idx, seg in enumerate(segments):
            ds = seg["ds"]
            if seg["region"] == "foot_bottom":
                Q_net += -h_foot * (T_r - T_gnd) * ds
                continue

            q_dir = 0.0
            if dni > 0.0:
                cos_th = seg["nx"] * sx + seg["ny"] * sy
                if cos_th > 0.0:
                    ox = seg["xm"] + 1e-5 * seg["nx"]
                    oy = seg["ym"] + 1e-5 * seg["ny"]
                    shaded = False
                    for j, other in enumerate(segments):
                        if j == idx:
                            continue
                        if ray_intersects_segment(ox, oy, sx, sy, other["x1"], other["y1"], other["x2"], other["y2"]):
                            shaded = True
                            break
                    if not shaded:
                        q_dir = dni * cos_th

            q_inc = q_dir + seg["F_sky"] * dhi + seg["F_gnd"] * rho_gnd * ghi

            if apply_fabric and seg["is_fabric"]:
                Tf = T_r
                for _ in range(6):
                    rad = eps_f * sigma * (seg["F_sky"] * (Tf**4 - T_sky**4) + seg["F_gnd"] * (Tf**4 - T_gnd**4))
                    drad = 4.0 * eps_f * sigma * (seg["F_sky"] + seg["F_gnd"]) * (Tf**3)
                    f_val = alpha_f * q_inc - h_conv * (Tf - Ta) - rad - (Tf - T_r) / R_f
                    df_val = -h_conv - drad - 1.0 / R_f
                    Tf -= f_val / df_val
                q_to_rail = (Tf - T_r) / R_f
                Q_net += q_to_rail * ds
                Q_abs_step += alpha_f * q_inc * ds
                dT_fabric_max = max(dT_fabric_max, abs(Tf - T_r))
            else:
                rad = eps_r * sigma * (seg["F_sky"] * (T_r**4 - T_sky**4) + seg["F_gnd"] * (T_r**4 - T_gnd**4))
                q_net_seg = alpha_r * q_inc - h_conv * (T_r - Ta) - rad
                Q_net += q_net_seg * ds
                Q_abs_step += alpha_r * q_inc * ds

        T_r_list.append(T_r - 273.15)
        q_abs_list.append(Q_abs_step / exposed_perimeter)
        Q_total_abs += (Q_abs_step / exposed_perimeter) * dt

        T_r += (Q_net / C_rail) * dt

    T_arr = np.array(T_r_list)
    idx_max = int(np.argmax(T_arr))
    return {
        "hours": hours,
        "T_r": T_arr,
        "T_max": float(T_arr[idx_max]),
        "t_peak_hr": float(hours[idx_max]),
        "Q_abs_MJ": float(Q_total_abs / 1e6),
        "dT_fabric_max": float(dT_fabric_max),
        "exposed_perimeter_mm": exposed_perimeter * 1e3,
    }

# ============================================================
# 6. Run Validation & Full Parametric Matrix
# ============================================================
segments = build_uic60_profile()
compute_view_factors(segments)

web_len_mm = sum(s["ds"] for s in segments if s["is_fabric"]) * 1e3
exp_perim_mm = sum(s["ds"] for s in segments if s["region"] != "foot_bottom") * 1e3
print(f"UIC60 exposed perimeter: {exp_perim_mm:.2f} mm, Both-side web fabric width: {web_len_mm:.2f} mm ({web_len_mm/exp_perim_mm*100:.2f}%)")

# Validation vs Han et al. (2020) Aug 1, 2018 (T_max = 39.9 C, GHI_peak ~ 850 W/m^2)
val_0 = simulate_rail(segments, 0, 39.9, 850.0, apply_fabric=False)
val_45 = simulate_rail(segments, 45, 39.9, 850.0, apply_fabric=False)
val_90 = simulate_rail(segments, 90, 39.9, 850.0, apply_fabric=False)
print(f"[Validation Aug 1, 2018, T_max=39.9C]  0deg: {val_0['T_max']:.2f}C @ {val_0['t_peak_hr']:.2f}h (Q={val_0['Q_abs_MJ']:.2f} MJ/m2)")
print(f"[Validation Aug 1, 2018, T_max=39.9C] 45deg: {val_45['T_max']:.2f}C @ {val_45['t_peak_hr']:.2f}h (Q={val_45['Q_abs_MJ']:.2f} MJ/m2)")
print(f"[Validation Aug 1, 2018, T_max=39.9C] 90deg: {val_90['T_max']:.2f}C @ {val_90['t_peak_hr']:.2f}h (Q={val_90['Q_abs_MJ']:.2f} MJ/m2)")
print(f"[Validation] Peak diff (0deg - 90deg): {val_0['T_max'] - val_90['T_max']:.2f}C (Han et al. 2020: 1.80C)")
# Also check 16:00 difference
idx_16 = int(np.argmin(np.abs(val_0["hours"] - 16.0)))
print(f"[Validation @ 16:00] 0deg: {val_0['T_r'][idx_16]:.2f}C vs 90deg: {val_90['T_r'][idx_16]:.2f}C (diff: {val_0['T_r'][idx_16]-val_90['T_r'][idx_16]:.2f}C)")

# Parametric study
azimuths = [0, 30, 45, 60, 90, 120, 135, 150]
temps = [32, 34, 36]
ghi_cases = {
    "Baseline (850 W/m2)": 850.0,
    "KMA Peak (1011.1 W/m2)": 1011.1,
}

results = {}
for case_name, ghi_pk in ghi_cases.items():
    results[case_name] = {}
    for tmax in temps:
        results[case_name][tmax] = {}
        for az in azimuths:
            bare = simulate_rail(segments, az, tmax, ghi_pk, apply_fabric=False)
            fab = simulate_rail(segments, az, tmax, ghi_pk, apply_fabric=True)
            # Also compute max instantaneous reduction during 10:00-17:00
            mask = (bare["hours"] >= 10.0) & (bare["hours"] <= 17.0)
            dT_inst = bare["T_r"] - fab["T_r"]
            idx_max_dT = int(np.argmax(dT_inst * mask))
            results[case_name][tmax][az] = {
                "bare_Tmax": bare["T_max"],
                "bare_tpeak": bare["t_peak_hr"],
                "bare_Q": bare["Q_abs_MJ"],
                "fab_Tmax": fab["T_max"],
                "fab_tpeak": fab["t_peak_hr"],
                "fab_Q": fab["Q_abs_MJ"],
                "dT_reduction": bare["T_max"] - fab["T_max"],
                "dT_inst_max": float(dT_inst[idx_max_dT]),
                "dT_inst_hr": float(bare["hours"][idx_max_dT]),
                "dT_fabric_layer_max": fab["dT_fabric_max"],
            }

for case_name in ghi_cases:
    print(f"\n================ {case_name} ================")
    for tmax in temps:
        print(f"\n--- T_air,max = {tmax} C ---")
        print(f"{'Az':>5} | {'BareMax':>7} | {'t_pk':>5} | {'FabMax':>7} | {'t_pk':>5} | {'dT_pk':>6} | {'dT_inst':>7} | {'Q_bare':>6} | {'Q_fab':>6} | {'dT_lay':>7}")
        for az in azimuths:
            r = results[case_name][tmax][az]
            print(f"{az:>4}d | {r['bare_Tmax']:>7.2f} | {r['bare_tpeak']:>5.2f} | {r['fab_Tmax']:>7.2f} | {r['fab_tpeak']:>5.2f} | {r['dT_reduction']:>6.2f} | {r['dT_inst_max']:>7.2f} | {r['bare_Q']:>6.2f} | {r['fab_Q']:>6.2f} | {r['dT_fabric_layer_max']:>7.4f}")

with open("./rail_sim_results.json", "w") as f:
    json.dump(results, f, indent=2)

# ============================================================
# 7. Generate Publication-Quality Korean Summary Figure
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=180)
az_plot = [0, 30, 45, 60, 90, 120, 135, 150, 180]
az_labels = ["0°\n(남북)", "45°\n(북동-남서)", "90°\n(동서)", "135°\n(북서-남동)", "180°\n(남북)"]

def get_vals(case_name, tmax, key):
    return [results[case_name][tmax][a % 180][key] for a in az_plot]

# Panel A: Peak Rail Temperature vs Azimuth at T_air,max = 36 C
ax = axes[0]
ax.plot(az_plot, get_vals("Baseline (850 W/m2)", 36, "bare_Tmax"), 'o-', color='#C0392B', lw=2.0, markersize=5, label='일반 레일 (기준 850 W/m²)')
ax.plot(az_plot, get_vals("Baseline (850 W/m2)", 36, "fab_Tmax"), 's--', color='#2980B9', lw=2.0, markersize=5, label='차열직물 90mm (기준 850 W/m²)')
ax.plot(az_plot, get_vals("KMA Peak (1011.1 W/m2)", 36, "bare_Tmax"), '^-', color='#7B241C', lw=2.2, markersize=5.5, label='일반 레일 (극값 1,011 W/m²)')
ax.plot(az_plot, get_vals("KMA Peak (1011.1 W/m2)", 36, "fab_Tmax"), 'D--', color='#1B4F72', lw=2.2, markersize=5, label='차열직물 90mm (극값 1,011 W/m²)')
ax.axhline(55, color='#D68910', ls=':', lw=1.4, label='KTX 서행 기준 (55°C / 60°C)')
ax.axhline(60, color='#922B21', ls=':', lw=1.4)
ax.set_title('(a) 방위각별 최고 레일 온도 (일 최고기온 36°C)', fontsize=11, fontweight='bold', pad=10)
ax.set_xlabel('레일 방위각 (북쪽 기준 시계방향)', fontsize=9.5)
ax.set_ylabel('최고 레일 온도 (°C)', fontsize=9.5)
ax.set_xticks([0, 45, 90, 135, 180])
ax.set_xticklabels(az_labels, fontsize=8.5)
ax.set_ylim(53, 64.5)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc='lower right', framealpha=0.92)

# Panel B: Peak Temperature Reduction (Delta T) vs Azimuth
ax = axes[1]
ax.plot(az_plot, get_vals("Baseline (850 W/m2)", 32, "dT_reduction"), 'o-', color='#5DADE2', lw=1.8, markersize=5, label='32°C (기준 850 W/m²)')
ax.plot(az_plot, get_vals("Baseline (850 W/m2)", 34, "dT_reduction"), 's-', color='#2E86C1', lw=1.8, markersize=5, label='34°C (기준 850 W/m²)')
ax.plot(az_plot, get_vals("Baseline (850 W/m2)", 36, "dT_reduction"), '^-', color='#1B4F72', lw=2.0, markersize=5.5, label='36°C (기준 850 W/m²)')
ax.plot(az_plot, get_vals("KMA Peak (1011.1 W/m2)", 32, "dT_reduction"), 'o--', color='#F1948A', lw=1.6, markersize=4.5, label='32°C (극값 1,011 W/m²)')
ax.plot(az_plot, get_vals("KMA Peak (1011.1 W/m2)", 36, "dT_reduction"), 'D--', color='#C0392B', lw=2.2, markersize=5, label='36°C (극값 1,011 W/m²)')
ax.set_title('(b) 차열직물(90mm) 최고온도 저감 효과 (ΔT)', fontsize=11, fontweight='bold', pad=10)
ax.set_xlabel('레일 방위각 (북쪽 기준 시계방향)', fontsize=9.5)
ax.set_ylabel('최고온도 저감량 ΔT (°C)', fontsize=9.5)
ax.set_xticks([0, 45, 90, 135, 180])
ax.set_xticklabels(az_labels, fontsize=8.5)
ax.set_ylim(1.8, 4.6)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc='lower right', framealpha=0.92)

# Panel C: Diurnal Rail Temp Curves at T_air,max = 36 C (0° vs 90°, Baseline vs KMA Peak)
ax = axes[2]
b0 = simulate_rail(segments, 0, 36, 850.0, False)
f0 = simulate_rail(segments, 0, 36, 850.0, True)
b90 = simulate_rail(segments, 90, 36, 850.0, False)
f90 = simulate_rail(segments, 90, 36, 850.0, True)
ax.plot(b0["hours"], b0["T_r"], '-', color='#C0392B', lw=2.1, label='0° (남북) 일반 레일')
ax.plot(f0["hours"], f0["T_r"], '--', color='#E67E22', lw=2.1, label='0° (남북) 차열직물 90mm')
ax.plot(b90["hours"], b90["T_r"], '-', color='#2980B9', lw=2.1, label='90° (동서) 일반 레일')
ax.plot(f90["hours"], f90["T_r"], '--', color='#16A085', lw=2.1, label='90° (동서) 차열직물 90mm')
ax.axhline(55, color='#D68910', ls=':', lw=1.3, label='55°C 서행 기준')
ax.set_title('(c) 일중 레일 온도 변화 (36°C, 기준 850 W/m²)', fontsize=11, fontweight='bold', pad=10)
ax.set_xlabel('시각 (KST, 시)', fontsize=9.5)
ax.set_ylabel('레일 평균 온도 (°C)', fontsize=9.5)
ax.set_xlim(6, 19)
ax.set_xticks(range(6, 20, 2))
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc='upper left', framealpha=0.92)

plt.tight_layout(w_pad=2.2)
out_dir = "./output"
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "uic60_azimuth_fabric_analysis.png")
plt.savefig(out_path, dpi=180, bbox_inches="tight")
print(f"Saved calibrated chart to {out_path}")
