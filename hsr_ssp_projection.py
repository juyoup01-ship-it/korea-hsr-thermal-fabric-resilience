import json
import math
import numpy as np
from scipy.stats import norm

# Load calibrated UIC60 simulation table and 2026 baseline segment data
with open("./rail_sim_results.json") as f:
    sim_raw = json.load(f)

with open("./hsr_tier_results.json") as f:
    base_data = json.load(f)

p_clear = base_data["p_clear"]  # 0.707377049180328 (2026 Jun-Sep non-rainy fraction)
segments = base_data["segments"]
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

def fit_mu_sigma(N33, Tmax_obs, N_total=122.0):
    if N33 <= 0.5:
        return 25.5, 2.8
    p33 = min(0.85, max(0.015, N33 / N_total))
    p_pk = 1.0 / N_total
    z33 = norm.isf(p33)
    z_pk = norm.isf(p_pk)
    sigma = max(1.8, (Tmax_obs - 33.0) / max(0.3, (z_pk - z33)))
    mu = 33.0 - z33 * sigma
    return mu, sigma

# Official KMA (2022/2023) South Korea Detailed Climate Change Projections (vs 2000-2019)
# Incremental warming dT_inc relative to Near-Term (2021-2040, which anchors 2026 observed baseline)
scenarios = [
    {"id": "Base_2026",     "label": "2026 Baseline",       "horizon": "2026",      "ssp": "Baseline", "dT_vs_2000": 1.3, "dT_inc": 0.0, "dP_pct": 0},
    {"id": "Mid_SSP126",    "label": "Mid SSP1-2.6",        "horizon": "2041-2060", "ssp": "SSP1-2.6", "dT_vs_2000": 1.6, "dT_inc": 0.3, "dP_pct": 7},
    {"id": "Mid_SSP245",    "label": "Mid SSP2-4.5",        "horizon": "2041-2060", "ssp": "SSP2-4.5", "dT_vs_2000": 2.2, "dT_inc": 1.0, "dP_pct": 7},
    {"id": "Mid_SSP370",    "label": "Mid SSP3-7.0",        "horizon": "2041-2060", "ssp": "SSP3-7.0", "dT_vs_2000": 2.7, "dT_inc": 1.4, "dP_pct": 7},
    {"id": "Mid_SSP585",    "label": "Mid SSP5-8.5",        "horizon": "2041-2060", "ssp": "SSP5-8.5", "dT_vs_2000": 2.9, "dT_inc": 1.4, "dP_pct": 6},
    {"id": "Late_SSP126",   "label": "Late SSP1-2.6",       "horizon": "2081-2100", "ssp": "SSP1-2.6", "dT_vs_2000": 2.3, "dT_inc": 1.0, "dP_pct": 4},
    {"id": "Late_SSP245",   "label": "Late SSP2-4.5",       "horizon": "2081-2100", "ssp": "SSP2-4.5", "dT_vs_2000": 3.5, "dT_inc": 2.3, "dP_pct": 15},
    {"id": "Late_SSP370",   "label": "Late SSP3-7.0",       "horizon": "2081-2100", "ssp": "SSP3-7.0", "dT_vs_2000": 5.4, "dT_inc": 4.1, "dP_pct": 13},
    {"id": "Late_SSP585",   "label": "Late SSP5-8.5",       "horizon": "2081-2100", "ssp": "SSP5-8.5", "dT_vs_2000": 6.3, "dT_inc": 4.8, "dP_pct": 16},
]

def classify_tier_5(days):
    if days >= 60.0:
        return "Tier 1+"
    elif days >= 30.0:
        return "Tier 1"
    elif days >= 20.0:
        return "Tier 2"
    elif days >= 10.0:
        return "Tier 3"
    else:
        return "Tier 4"

def classify_tier_4(days):
    if days >= 30.0:
        return "Tier 1"
    elif days >= 20.0:
        return "Tier 2"
    elif days >= 10.0:
        return "Tier 3"
    else:
        return "Tier 4"

total_km = sum(s["km"] for s in segments)
ded_km_total = sum(s["km"] for s in segments if s["type"] == "전용고속선")

def evaluate_warming(dT_inc, N_total=122.0):
    seg_out = []
    for s in segments:
        mu, sigma = fit_mu_sigma(s["N33"], s["Tmax26"], N_total)
        mu_f = mu + dT_inc
        N_exc = lambda x: float(N_total * norm.sf((x - mu_f) / sigma))

        az = s["az"]
        Ib, Ih = s["I_base"], s["I_var_hi"]

        def calc_days(thresh, fabric=False):
            ta_b = get_critical_Ta(thresh, az, Ib, fabric)
            ta_h = get_critical_Ta(thresh, az, Ih, fabric)
            db = p_clear * N_exc(ta_b)
            dh = p_clear * N_exc(ta_h)
            return db, dh, 0.5 * (db + dh)

        s55_b, s55_h, s55_m = calc_days(55.0, False)
        s60_b, s60_h, s60_m = calc_days(60.0, False)
        s64_b, s64_h, s64_m = calc_days(64.0, False)
        s65_b, s65_h, s65_m = calc_days(65.0, False)

        f55_b, f55_h, f55_m = calc_days(55.0, True)
        f60_b, f60_h, f60_m = calc_days(60.0, True)
        f64_b, f64_h, f64_m = calc_days(64.0, True)

        n33_f = N_exc(33.0)

        seg_out.append({
            "line": s["line"], "type": s["type"], "s1": s["s1"], "s2": s["s2"],
            "km": s["km"], "az": az, "zone": s["zone"], "kma_st": s["kma_st"],
            "n33_f": n33_f,
            "s55_base": s55_b, "s55_hi": s55_h, "s55_mid": s55_m,
            "s60_mid": s60_m, "s64_mid": s64_m, "s65_mid": s65_m,
            "f55_base": f55_b, "f55_hi": f55_h, "f55_mid": f55_m,
            "f60_mid": f60_m, "f64_mid": f64_m,
            "tier5_bare": classify_tier_5(s55_m),
            "tier4_bare": classify_tier_4(s55_m),
            "tier5_fab": classify_tier_5(f55_m),
            "tier4_fab": classify_tier_4(f55_m),
        })

    def agg_tiers(key_tier, key_val):
        tiers = ["Tier 1+", "Tier 1", "Tier 2", "Tier 3", "Tier 4"]
        res = {}
        for t in tiers:
            sub = [x for x in seg_out if x[key_tier] == t]
            km = sum(x["km"] for x in sub)
            dkm = sum(x["km"] for x in sub if x["type"] == "전용고속선")
            res[t] = {
                "km": km, "pct": 100.0 * km / total_km,
                "ded_km": dkm, "ded_pct": 100.0 * dkm / ded_km_total,
                "n_seg": len(sub)
            }
        # Combined Tier 1 (Tier 1+ + Tier 1)
        t1_all_km = res["Tier 1+"]["km"] + res["Tier 1"]["km"]
        t1_all_dkm = res["Tier 1+"]["ded_km"] + res["Tier 1"]["ded_km"]
        res["Tier 1_all"] = {
            "km": t1_all_km, "pct": 100.0 * t1_all_km / total_km,
            "ded_km": t1_all_dkm, "ded_pct": 100.0 * t1_all_dkm / ded_km_total,
        }
        return res

    wavg = lambda k: sum(x["km"] * x[k] for x in seg_out) / total_km
    summary = {
        "n33_wavg": wavg("n33_f"),
        "s55_base": wavg("s55_base"), "s55_hi": wavg("s55_hi"), "s55_mid": wavg("s55_mid"),
        "s60_mid": wavg("s60_mid"), "s64_mid": wavg("s64_mid"), "s65_mid": wavg("s65_mid"),
        "f55_base": wavg("f55_base"), "f55_hi": wavg("f55_hi"), "f55_mid": wavg("f55_mid"),
        "f60_mid": wavg("f60_mid"), "f64_mid": wavg("f64_mid"),
        "tiers_bare": agg_tiers("tier5_bare", "s55_mid"),
        "tiers_fab": agg_tiers("tier5_fab", "f55_mid"),
    }
    return seg_out, summary

results = {"scenarios": {}, "sweep": []}
for sc in scenarios:
    seg_out, summary = evaluate_warming(sc["dT_inc"])
    results["scenarios"][sc["id"]] = {
        "meta": sc,
        "summary": summary,
        "segments": seg_out,
    }

# Continuous warming sweep from 0.0 to 5.0 C for smooth threshold escalation curves
for dt in np.linspace(0.0, 5.0, 51):
    _, summ = evaluate_warming(float(dt))
    results["sweep"].append({
        "dT_inc": round(float(dt), 2),
        "s55_mid": summ["s55_mid"],
        "s60_mid": summ["s60_mid"],
        "s64_mid": summ["s64_mid"],
        "s65_mid": summ["s65_mid"],
        "f55_mid": summ["f55_mid"],
        "f60_mid": summ["f60_mid"],
        "t1_all_pct": summ["tiers_bare"]["Tier 1_all"]["pct"],
        "t1p_pct": summ["tiers_bare"]["Tier 1+"]["pct"],
        "t1_all_fab_pct": summ["tiers_fab"]["Tier 1_all"]["pct"],
    })

out_path = "./hsr_ssp_results.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# Print clean tabular summary for verification
print(f"{'Scenario':<15} {'dT_inc':>6} | {'T1+(>=60)':>9} {'T1(30-60)':>9} {'T1_All':>7} {'T2':>6} {'T3':>6} {'T4':>6} | {'s55':>6} {'s60':>5} {'s64':>5} {'s65':>5} | {'f55':>6} {'fT1_All':>7}")
print("-" * 122)
for sc in scenarios:
    s = results["scenarios"][sc["id"]]["summary"]
    tb = s["tiers_bare"]
    tf = s["tiers_fab"]
    print(f"{sc['label']:<15} +{sc['dT_inc']:4.1f}C | "
          f"{tb['Tier 1+']['pct']:8.1f}% {tb['Tier 1']['pct']:8.1f}% {tb['Tier 1_all']['pct']:6.1f}% "
          f"{tb['Tier 2']['pct']:5.1f}% {tb['Tier 3']['pct']:5.1f}% {tb['Tier 4']['pct']:5.1f}% | "
          f"{s['s55_mid']:5.1f}d {s['s60_mid']:4.1f}d {s['s64_mid']:4.1f}d {s['s65_mid']:4.1f}d | "
          f"{s['f55_mid']:5.1f}d {tf['Tier 1_all']['pct']:6.1f}%")
