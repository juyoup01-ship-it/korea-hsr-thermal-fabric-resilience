import os
import math
import json
import numpy as np
from scipy.stats import norm

# ==============================================================================
# 1. Load Calibrated UIC60 Simulation Results (from rail_sim_results.json)
# ==============================================================================
with open("./rail_sim_results.json") as f:
    sim_raw = json.load(f)

az_grid = np.array([0, 30, 45, 60, 90, 120, 135, 150, 180], dtype=float)

def get_rail_Tmax(Ta, az_deg, ghi_peak, fabric=False):
    az = az_deg % 180.0
    key = "fab_Tmax" if fabric else "bare_Tmax"

    def eval_at_case(case_name):
        vals_32 = np.array([sim_raw[case_name]["32"][str(int(a % 180))][key] for a in az_grid])
        vals_36 = np.array([sim_raw[case_name]["36"][str(int(a % 180))][key] for a in az_grid])
        t32 = np.interp(az, az_grid, vals_32)
        t36 = np.interp(az, az_grid, vals_36)
        slope = (t36 - t32) / 4.0
        return t32 + slope * (Ta - 32.0)

    t_850 = eval_at_case("Baseline (850 W/m2)")
    t_1011 = eval_at_case("KMA Peak (1011.1 W/m2)")
    return t_850 + (t_1011 - t_850) * (ghi_peak - 850.0) / (1011.1 - 850.0)

def get_critical_Ta(T_thresh, az_deg, ghi_peak, fabric=False):
    t32 = get_rail_Tmax(32.0, az_deg, ghi_peak, fabric)
    t36 = get_rail_Tmax(36.0, az_deg, ghi_peak, fabric)
    slope = (t36 - t32) / 4.0
    return 32.0 + (T_thresh - t32) / slope

# ==============================================================================
# 2. Official 2026 Jun-Sep (4 Months, 122 Days) KMA Station Heatwave Data
#    Non-rainy clear-sky probability from KMA 2026 Jun-Sep rain days:
#    Jun(6.9) + Jul(13.0) + Aug(11.4) + Sep(4.4) = 35.7 rain days -> 1 - 35.7/122 = 0.7074
# ==============================================================================
p_clear = 1.0 - (6.9 + 13.0 + 11.4 + 4.4) / 122.0  # 0.7074

kma_2026 = {
    "서울":   (15, 36.8, "수도권"),
    "수원":   (13, 36.5, "수도권"),
    "이천":   (26, 37.5, "수도권"),
    "양평":   (15, 36.8, "수도권"),
    "원주":   (26, 37.6, "강원권"),
    "대관령": (0,  32.4, "강원권"),
    "강릉":   (18, 37.8, "강원권"),
    "천안":   (12, 36.4, "충청권"),
    "청주":   (32, 38.2, "충청권"),
    "대전":   (29, 37.9, "충청권"),
    "충주":   (24, 37.4, "충청권"),
    "제천":   (8,  35.6, "충청권"),
    "추풍령": (12, 36.2, "충청권"),
    "전주":   (39, 38.4, "호남권"),
    "정읍":   (38, 37.8, "호남권"),
    "광주":   (36, 38.8, "호남권"),
    "문경":   (18, 36.8, "영남권"),
    "영주":   (9,  36.0, "영남권"),
    "안동":   (32, 38.2, "영남권"),
    "의성":   (36, 39.2, "영남권"),
    "구미":   (45, 39.8, "영남권"),
    "대구":   (40, 39.6, "영남권"),
    "영천":   (32, 38.8, "영남권"),
    "포항":   (25, 38.5, "영남권"),
    "울산":   (24, 38.0, "영남권"),
    "부산":   (23, 38.8, "영남권"),
}

# 5 Regional Solar Irradiance Zones
# I_base: clear-sky seasonal baseline; I_peak: observed regional record;
# I_var_hi: seasonal upper-variability regime = I_base + 0.5*(I_peak - I_base)
solar_zones = {
    "수도권": {"base": 850.0, "peak": 900.0,  "var_hi": 875.0, "ref": "백령도 850 / KSAS 권고 900 W/m²"},
    "강원권": {"base": 803.0, "peak": 850.0,  "var_hi": 826.5, "ref": "강릉 803 / 기준 상한 850 W/m²"},
    "충청권": {"base": 850.0, "peak": 920.0,  "var_hi": 885.0, "ref": "중부내륙 보간 850~920 W/m²"},
    "호남권": {"base": 850.0, "peak": 930.0,  "var_hi": 890.0, "ref": "광주 878 / 호남 상한 930 W/m²"},
    "영남권": {"base": 850.0, "peak": 1011.1, "var_hi": 930.6, "ref": "부산 1,011.1 / 대구 991.7 W/m²"},
}

def fit_temp_exceedance(N33, Tmax_obs, N_total=122.0):
    if N33 <= 0.5:
        mu, sigma = 25.5, 2.8
    else:
        p33 = min(0.85, max(0.015, N33 / N_total))
        p_pk = 1.0 / N_total
        z33 = norm.isf(p33)
        z_pk = norm.isf(p_pk)
        sigma = max(1.8, (Tmax_obs - 33.0) / max(0.3, (z_pk - z33)))
        mu = 33.0 - z33 * sigma
    return lambda x: float(N_total * norm.sf((x - mu) / sigma))

stations = {
    "서울(시흥)": (37.450, 126.900),
    "광명":       (37.416, 126.885),
    "천안아산":   (36.794, 127.105),
    "오송":       (36.620, 127.327),
    "대전":       (36.332, 127.434),
    "김천구미":   (36.113, 128.181),
    "동대구":     (35.879, 128.628),
    "경주":       (35.798, 129.139),
    "울산":       (35.551, 129.139),
    "부산":       (35.115, 129.042),
    "수서":       (37.487, 127.101),
    "동탄":       (37.200, 127.096),
    "평택지제":   (37.019, 127.070),
    "공주":       (36.332, 127.094),
    "익산":       (35.940, 126.946),
    "정읍":       (35.575, 126.843),
    "광주송정":   (35.137, 126.791),
    "서원주":     (37.367, 127.875),
    "횡성":       (37.499, 127.991),
    "평창":       (37.562, 128.431),
    "진부":       (37.638, 128.560),
    "강릉":       (37.764, 128.899),
    "청량리":     (37.580, 127.048),
    "양평":       (37.493, 127.492),
    "원주":       (37.322, 127.947),
    "제천":       (37.127, 128.204),
    "영주":       (36.811, 128.625),
    "안동":       (36.564, 128.678),
    "의성":       (36.353, 128.693),
    "영천":       (35.962, 128.943),
    "부발":       (37.260, 127.490),
    "충주":       (36.986, 127.903),
    "문경":       (36.733, 128.116),
}

lines_spec = [
    ("경부고속선", "전용고속선", 398.2, [
        ("서울(시흥)", "광명",     "서울"),
        ("광명",       "천안아산", "수원"),
        ("천안아산",   "오송",     "천안"),
        ("오송",       "대전",     "청주"),
        ("대전",       "김천구미", "대전"),
        ("김천구미",   "동대구",   "구미"),
        ("동대구",     "경주",     "대구"),
        ("경주",       "울산",     "울산"),
        ("울산",       "부산",     "부산"),
    ]),
    ("호남고속선", "전용고속선", 183.8, [
        ("오송",       "공주",     "청주"),
        ("공주",       "익산",     "대전"),
        ("익산",       "정읍",     "전주"),
        ("정읍",       "광주송정", "광주"),
    ]),
    ("수서평택고속선", "전용고속선", 61.1, [
        ("수서",       "동탄",     "서울"),
        ("동탄",       "평택지제", "수원"),
    ]),
    ("경강선(강릉선)", "준고속선", 120.7, [
        ("서원주",     "횡성",     "원주"),
        ("횡성",       "평창",     "원주"),
        ("평창",       "진부",     "대관령"),
        ("진부",       "강릉",     "강릉"),
    ]),
    ("중앙선", "준고속선", 323.0, [
        ("청량리",     "양평",     "양평"),
        ("양평",       "원주",     "원주"),
        ("원주",       "제천",     "제천"),
        ("제천",       "영주",     "영주"),
        ("영주",       "안동",     "안동"),
        ("안동",       "의성",     "의성"),
        ("의성",       "영천",     "영천"),
        ("영천",       "경주",     "포항"),
    ]),
    ("중부내륙선", "준고속선", 94.1, [
        ("부발",       "충주",     "이천"),
        ("충주",       "문경",     "충주"),
    ]),
]

def haversine_km_and_azimuth(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam / 2)**2
    dist = 2 * R * math.asin(math.sqrt(a))
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dlam)
    bearing = (math.degrees(math.atan2(y, x)) + 360.0) % 180.0
    return dist, bearing

segment_rows = []
for line_name, line_type, official_km, segs in lines_spec:
    raw_dists = [haversine_km_and_azimuth(*stations[s1], *stations[s2])[0] for s1, s2, _ in segs]
    scale = official_km / sum(raw_dists)

    for (s1, s2, kma_st), d_raw in zip(segs, raw_dists):
        lat1, lon1 = stations[s1]
        lat2, lon2 = stations[s2]
        _, az = haversine_km_and_azimuth(lat1, lon1, lat2, lon2)
        km = d_raw * scale

        N33, Tmax26, zone = kma_2026[kma_st]
        zinfo = solar_zones[zone]
        I_base, I_var_hi, I_peak = zinfo["base"], zinfo["var_hi"], zinfo["peak"]

        N_exc = fit_temp_exceedance(N33, Tmax26)
        d_32_34 = max(0.0, N_exc(32.0) - N_exc(34.0))
        d_34_36 = max(0.0, N_exc(34.0) - N_exc(36.0))
        d_36p   = max(0.0, N_exc(36.0))

        # Critical air temps
        Ta55_base = get_critical_Ta(55.0, az, I_base, fabric=False)
        Ta55_hi   = get_critical_Ta(55.0, az, I_var_hi, fabric=False)
        Ta60_base = get_critical_Ta(60.0, az, I_base, fabric=False)
        Ta60_hi   = get_critical_Ta(60.0, az, I_var_hi, fabric=False)

        Ta55_fab_base = get_critical_Ta(55.0, az, I_base, fabric=True)
        Ta55_fab_hi   = get_critical_Ta(55.0, az, I_var_hi, fabric=True)

        # Slow-order potential days (Jun-Sep 2026, non-rainy fraction p_clear = 0.707)
        s55_base = p_clear * N_exc(Ta55_base)
        s55_hi   = p_clear * N_exc(Ta55_hi)
        s55_mid  = 0.5 * (s55_base + s55_hi)  # expected midpoint including solar variability

        s60_base = p_clear * N_exc(Ta60_base)
        s60_hi   = p_clear * N_exc(Ta60_hi)
        s60_mid  = 0.5 * (s60_base + s60_hi)

        fab55_base = p_clear * N_exc(Ta55_fab_base)
        fab55_hi   = p_clear * N_exc(Ta55_fab_hi)
        fab55_mid  = 0.5 * (fab55_base + fab55_hi)

        az_pen = get_rail_Tmax(36.0, az, 850.0, False) - get_rail_Tmax(36.0, 90.0, 850.0, False)

        # 4-Tier Classification based on expected slow-order potential days (s55_mid)
        # Tier 1 (>=30 days): Extreme Risk (최우선 차열직물 적용)
        # Tier 2 (20~29.9 days): High Risk (우선 적용)
        # Tier 3 (10~19.9 days): Moderate Risk (선별 적용)
        # Tier 4 (<10 days): Low Risk (모니터링)
        if s55_mid >= 30.0:
            tier = "Tier 1"
        elif s55_mid >= 20.0:
            tier = "Tier 2"
        elif s55_mid >= 10.0:
            tier = "Tier 3"
        else:
            tier = "Tier 4"

        segment_rows.append({
            "line": line_name, "type": line_type,
            "s1": s1, "s2": s2, "lat1": lat1, "lon1": lon1, "lat2": lat2, "lon2": lon2,
            "km": km, "az": az, "az_pen": az_pen,
            "kma_st": kma_st, "zone": zone,
            "I_base": I_base, "I_var_hi": I_var_hi, "I_peak": I_peak,
            "N33": N33, "Tmax26": Tmax26,
            "d_32_34": d_32_34, "d_34_36": d_34_36, "d_36p": d_36p,
            "Ta55_base": Ta55_base, "Ta55_hi": Ta55_hi,
            "s55_base": s55_base, "s55_hi": s55_hi, "s55_mid": s55_mid,
            "s60_base": s60_base, "s60_hi": s60_hi, "s60_mid": s60_mid,
            "fab55_base": fab55_base, "fab55_hi": fab55_hi, "fab55_mid": fab55_mid,
            "tier": tier
        })

total_km = sum(r["km"] for r in segment_rows)
ded_km = sum(r["km"] for r in segment_rows if r["type"] == "전용고속선")
print(f"p_clear (2026 Jun-Sep non-rainy) = {p_clear:.4f}")
print(f"Total Network: {total_km:.1f} km (Dedicated HSR: {ded_km:.1f} km, Semi-HSR: {total_km-ded_km:.1f} km)\n")
print(f"{'Line':<10} | {'Segment':<14} | {'km':>5} | {'Az':>4} | {'KMA':<4} | {'Zone':<4} | {'N33':>3} | {'32-34':>5} | {'34-36':>5} | {'36+':>4} | {'S55_b':>5} | {'S55_h':>5} | {'S55_m':>5} | {'Fab_m':>5} | {'Tier'}")
for r in segment_rows:
    seg_lbl = f"{r['s1']}-{r['s2']}"
    print(f"{r['line']:<10} | {seg_lbl:<14} | {r['km']:>5.1f} | {r['az']:>3.0f}d | {r['kma_st']:<4} | {r['zone']:<4} | {r['N33']:>3d} | {r['d_32_34']:>5.1f} | {r['d_34_36']:>5.1f} | {r['d_36p']:>4.1f} | {r['s55_base']:>5.1f} | {r['s55_hi']:>5.1f} | {r['s55_mid']:>5.1f} | {r['fab55_mid']:>5.1f} | {r['tier']}")

print("\n=== TIER SUMMARY (전체 고속·준고속 철도망 1,180.9 km) ===")
tier_summary = {}
for t in ["Tier 1", "Tier 2", "Tier 3", "Tier 4"]:
    rows = [r for r in segment_rows if r["tier"] == t]
    km_t = sum(r["km"] for r in rows)
    pct_t = km_t / total_km * 100.0
    ded_t = sum(r["km"] for r in rows if r["type"] == "전용고속선")
    ded_pct = ded_t / ded_km * 100.0
    if km_t > 0:
        w = lambda k: sum(r[k] * r["km"] for r in rows) / km_t
        tier_summary[t] = {
            "km": km_t, "pct": pct_t, "ded_km": ded_t, "ded_pct": ded_pct,
            "w_n33": w("N33"), "w_32_34": w("d_32_34"), "w_34_36": w("d_34_36"), "w_36p": w("d_36p"),
            "s55_base": w("s55_base"), "s55_hi": w("s55_hi"), "s55_mid": w("s55_mid"),
            "s60_base": w("s60_base"), "s60_hi": w("s60_hi"), "s60_mid": w("s60_mid"),
            "fab55_base": w("fab55_base"), "fab55_hi": w("fab55_hi"), "fab55_mid": w("fab55_mid"),
        }
    ts = tier_summary[t]
    print(f"{t}: {ts['km']:6.1f} km ({ts['pct']:5.1f}%) | Ded: {ts['ded_km']:5.1f} km ({ts['ded_pct']:5.1f}%) | N33={ts['w_n33']:4.1f}d | Slow55={ts['s55_mid']:4.1f}d ({ts['s55_base']:4.1f}~{ts['s55_hi']:4.1f}) | Slow60={ts['s60_mid']:4.1f}d ({ts['s60_base']:4.1f}~{ts['s60_hi']:4.1f}) | Fab55={ts['fab55_mid']:4.1f}d ({ts['fab55_base']:4.1f}~{ts['fab55_hi']:4.1f})")

with open("./hsr_tier_results.json", "w") as f:
    json.dump({"segments": segment_rows, "tier_summary": tier_summary, "p_clear": p_clear}, f, indent=2, ensure_ascii=False)
