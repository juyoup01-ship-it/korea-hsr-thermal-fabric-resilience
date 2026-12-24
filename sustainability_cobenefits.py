"""
Quantify Water-Energy-Carbon Co-Benefits and Avoided Passenger Delay-Hours
for Detachable 90 mm Thermal Insulation Fabrics (d_f = 0.490 mm) on South Korea's HSR Network.

All inputs are grounded in:
  1. Calibrated 2D UIC60 thermal model (rail_sim_results.json, d_f = 0.490 mm)
     and 29-segment network inventory (hsr_tier_results.json).
  2. KORAIL automatic rail water-spraying system trigger (>=48 deg C; 338 sites
     across Gyeongbu Phase 1 ballasted HSR, 175.6 km effective open-air length;
     457 sites / ~220 km nationwide; KORAIL 2025).
  3. Ministry of Land, Infrastructure and Transport (MOLIT, Jan 2026):
     2025 South Korea HSR ridership = 118.7M/yr; Gyeongbu HSR (KTX + SRT) = 61.4M/yr
     (168,219 passengers/day).
  4. Ministry of Climate, Energy and Environment / Greenhouse Gas Inventory &
     Research Center (GIR, Dec 2025): 2023 Korea national electricity grid emission
     factor = 0.4173 tCO2eq/MWh.

Economic/monetary pricing is intentionally excluded pending finalized commercial unit prices.
"""

import json
import os
import numpy as np
from scipy.stats import norm

BASE_DIR = "."
with open(os.path.join(BASE_DIR, "rail_sim_results.json"), encoding="utf-8") as f:
    sim_raw = json.load(f)
with open(os.path.join(BASE_DIR, "hsr_tier_results.json"), encoding="utf-8") as f:
    base_data = json.load(f)

p_clear = base_data["p_clear"]
segments = base_data["segments"]
az_grid = np.array([0, 30, 45, 60, 90, 120, 135, 150, 180], dtype=float)

# Gyeongbu Phase 1 ballasted segments (Seoul-Gwangmyeong through Gimcheon-Dongdaegu)
# Raw length = 268.4 km (nominal 268.5 km), verified tunnel share = 34.6% -> open-air fraction = 0.654 (175.6 km)
GB1_NAMES = {
    "서울–광명", "광명–천안아산", "천안아산–오송", "오송–대전", "대전–김천구미", "김천구미–동대구",
    "Seoul–Gwangmyeong", "Gwangmyeong–Cheonan", "Cheonan–Osong", "Osong–Daejeon",
    "Daejeon–Gimcheon", "Gimcheon–Dongdaegu"
}
OPEN_FRAC_GB1 = 0.654  # 1 - 0.346 verified tunnel fraction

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

# ---------------------------------------------------------------------------
# Physical constants for Water-Energy-Carbon & Kinematic Passenger Delay
# ---------------------------------------------------------------------------
# 1. Double-track rail web covered area: 4 UIC60 rails * 2 sides * 0.09 m = 0.72 m2/m = 720 m2/km
AREA_WEB_KM = 720.0               # m2 per double-track km
DELTA_RHO = 0.853 - 0.250         # Net solar reflectance gain (fabric vs bare steel) = 0.603
G_WEB_AVG = 380.0                 # Mean midday-afternoon oblique web irradiance (W/m2, 11:00-16:00)
H_SPRAY_DAY = 5.0                 # Active daytime peak window (h/day, 11:00-16:00)
H_FG_WATER = 2260.0               # Latent heat of vaporization of water at 40-50 C (kJ/kg)

# Daily heat rejected per double-track km (kJ / (km * day))
Q_COOL_KW_KM = AREA_WEB_KM * DELTA_RHO * G_WEB_AVG / 1000.0  # 164.98 kW/km
Q_COOL_KJ_KM_DAY = Q_COOL_KW_KM * H_SPRAY_DAY * 3600.0       # 2,969,654 kJ/(km*day)
WATER_THERMO_MIN = Q_COOL_KJ_KM_DAY / (H_FG_WATER * 1000.0)  # m3/(km*day) at eta_evap = 100%

# Wayside rail-sprinkler evaporative efficiency (narrow-rail overspray, wind drift, ballast runoff)
ETA_EVAP_CENTRAL = 0.15
ETA_EVAP_LOW_WATER = 0.25   # Higher efficiency -> lower water demand
ETA_EVAP_HIGH_WATER = 0.10  # Lower efficiency -> higher water demand

WATER_CENTRAL = WATER_THERMO_MIN / ETA_EVAP_CENTRAL        # m3/(km*day)
WATER_LOW = WATER_THERMO_MIN / ETA_EVAP_LOW_WATER
WATER_HIGH = WATER_THERMO_MIN / ETA_EVAP_HIGH_WATER

# Hydraulic pumping specific energy: e = rho * g * H / (3.6e6 * eta_pump)
G_ACCEL = 9.81
E_PUMP_CENTRAL = 1000.0 * G_ACCEL * 40.0 / (3.6e6 * 0.55)  # 0.1982 kWh/m3 (H=40m, eta=0.55)
E_PUMP_LOW = 1000.0 * G_ACCEL * 30.0 / (3.6e6 * 0.65)      # 0.1258 kWh/m3 (H=30m, eta=0.65)
E_PUMP_HIGH = 1000.0 * G_ACCEL * 50.0 / (3.6e6 * 0.50)     # 0.2725 kWh/m3 (H=50m, eta=0.50)

EF_GRID_KR = 0.4173  # tCO2eq/MWh (2023 Korea official national grid factor, MCEE/GIR Dec 2025)

# 2. Passenger ridership & exact kinematic slow-order penalties (Gyeongbu Phase 1 HSR)
PAX_YEAR_GB = 61_400_000.0            # MOLIT Jan 2026 (2025 Gyeongbu HSR KTX+SRT)
PAX_DAY_GB = PAX_YEAR_GB / 365.0      # 168,219.2 pax/day
F_DAY_CENTRAL = 0.35                  # Share of daily HSR traffic in 11:00-17:00 peak heat window
F_DAY_LOW = 0.30
F_DAY_HIGH = 0.45

# Kinematic speed-restriction time penalties (hours per km)
DT_55_H_KM = (1.0 / 230.0) - (1.0 / 300.0)   # 0.00101449 h/km (3.65 s/km)
DT_60_H_KM = (1.0 / 70.0)  - (1.0 / 300.0)   # 0.01095238 h/km (39.43 s/km)

SCENARIOS = [
    ("1991–2020 Normal", -1.3),
    ("2026 Baseline",     0.0),
    ("Mid SSP1-2.6",      0.3),
    ("Mid SSP2-4.5",      1.0),
    ("Mid SSP5-8.5",      1.4),
    ("Late SSP2-4.5",     2.3),
    ("Late SSP3-7.0",     4.1),
    ("Late SSP5-8.5",     4.8),
]

def run_scenario(label, dT_inc):
    gb1_km_raw = 0.0
    gb1_open_km = 0.0
    net_km = 0.0

    # Gyeongbu Phase 1 open-air accumulators (route-km*days)
    gb1_bare_48 = 0.0
    gb1_bare_55_60 = 0.0
    gb1_bare_60 = 0.0
    gb1_fab_55_60 = 0.0
    gb1_fab_60 = 0.0

    # Nationwide open-air equivalent accumulators (route-km*days)
    net_bare_48 = 0.0
    net_avoid_55 = 0.0

    for s in segments:
        km = s["km"]
        net_km += km
        az = s["az"]
        ghi = 0.5 * (s["I_base"] + s["I_var_hi"])
        mu, sigma = fit_mu_sigma(s["N33"], s["Tmax26"])
        mu_s = mu + dT_inc

        def exp_days(T_thr, fab):
            Tc = get_critical_Ta(T_thr, az, ghi, fabric=fab)
            return 122.0 * p_clear * norm.sf(Tc, loc=mu_s, scale=sigma)

        b48 = exp_days(48.0, False)
        b55 = exp_days(55.0, False)
        b60 = exp_days(60.0, False)
        f55 = exp_days(55.0, True)
        f60 = exp_days(60.0, True)

        net_bare_48 += km * b48
        net_avoid_55 += km * max(0.0, b55 - f55)

        seg_name = f"{s['s1']}–{s['s2']}"
        if s.get("line", "") == "경부고속선" and s["s1"] in {"서울(시흥)", "서울", "광명", "천안아산", "오송", "대전", "김천구미"}:
            gb1_km_raw += km
            open_km = km * OPEN_FRAC_GB1
            gb1_open_km += open_km
            gb1_bare_48 += open_km * b48
            gb1_bare_55_60 += open_km * max(0.0, b55 - b60)
            gb1_bare_60 += open_km * b60
            gb1_fab_55_60 += open_km * max(0.0, f55 - f60)
            gb1_fab_60 += open_km * f60

    gb1_avoid_55_total = (gb1_bare_55_60 + gb1_bare_60) - (gb1_fab_55_60 + gb1_fab_60)
    gb1_avoid_60 = gb1_bare_60 - gb1_fab_60

    # Water savings on Gyeongbu Phase 1 (175.6 km open-air ballasted, KORAIL active sprinkler corridor)
    # (a) Operational >=48 C sprinkler-trigger basis
    w48_gb1_c = gb1_bare_48 * WATER_CENTRAL
    w48_gb1_lo = gb1_bare_48 * WATER_LOW
    w48_gb1_hi = gb1_bare_48 * WATER_HIGH
    w48_gb1_min = gb1_bare_48 * WATER_THERMO_MIN

    # (b) Conservative >=55 C avoided-risk basis
    w55_gb1_c = gb1_avoid_55_total * WATER_CENTRAL
    w55_gb1_lo = gb1_avoid_55_total * WATER_LOW
    w55_gb1_hi = gb1_avoid_55_total * WATER_HIGH

    # (c) Nationwide open-air equivalent (>=48 C sprinkler basis)
    w48_net_c = net_bare_48 * WATER_CENTRAL
    w48_net_lo = net_bare_48 * WATER_LOW
    w48_net_hi = net_bare_48 * WATER_HIGH

    # Pumping electricity (MWh/summer) & Operational CO2e (tCO2eq/summer) on Gyeongbu Phase 1 (>=48 C basis)
    e48_gb1_c = w48_gb1_c * E_PUMP_CENTRAL / 1000.0
    e48_gb1_lo = w48_gb1_lo * E_PUMP_LOW / 1000.0
    e48_gb1_hi = w48_gb1_hi * E_PUMP_HIGH / 1000.0
    co2_48_gb1_c = e48_gb1_c * EF_GRID_KR
    co2_48_gb1_lo = e48_gb1_lo * EF_GRID_KR
    co2_48_gb1_hi = e48_gb1_hi * EF_GRID_KR

    # Nationwide open-air equivalent pumping electricity & CO2e (>=48 C basis)
    e48_net_c = w48_net_c * E_PUMP_CENTRAL / 1000.0
    co2_48_net_c = e48_net_c * EF_GRID_KR

    # Kinematic passenger delay-hours on Gyeongbu Phase 1 (175.6 km open-air ballasted)
    bare_delay_hr_per_pax = gb1_bare_55_60 * DT_55_H_KM + gb1_bare_60 * DT_60_H_KM
    fab_delay_hr_per_pax  = gb1_fab_55_60  * DT_55_H_KM + gb1_fab_60  * DT_60_H_KM
    avoid_delay_hr_per_pax = bare_delay_hr_per_pax - fab_delay_hr_per_pax

    pax_delay_bare_c  = bare_delay_hr_per_pax  * PAX_DAY_GB * F_DAY_CENTRAL
    pax_delay_fab_c   = fab_delay_hr_per_pax   * PAX_DAY_GB * F_DAY_CENTRAL
    pax_delay_avoid_c = avoid_delay_hr_per_pax * PAX_DAY_GB * F_DAY_CENTRAL
    pax_delay_avoid_lo = avoid_delay_hr_per_pax * PAX_DAY_GB * F_DAY_LOW
    pax_delay_avoid_hi = avoid_delay_hr_per_pax * PAX_DAY_GB * F_DAY_HIGH
    delay_red_pct = (pax_delay_avoid_c / pax_delay_bare_c * 100.0) if pax_delay_bare_c > 0 else 0.0

    # Exposed passenger-trips (sum over days with >=55 C on GB1 worst-bottleneck vs mean open-air days)
    mean_bare_55_gb1 = (gb1_bare_55_60 + gb1_bare_60) / gb1_open_km
    mean_fab_55_gb1  = (gb1_fab_55_60  + gb1_fab_60)  / gb1_open_km
    avoid_pax_trips_c = (mean_bare_55_gb1 - mean_fab_55_gb1) * PAX_DAY_GB * F_DAY_CENTRAL

    return {
        "scenario": label,
        "dT_inc": dT_inc,
        "gb1_open_km": round(gb1_open_km, 1),
        "gb1_bare_48_km_d": round(gb1_bare_48, 0),
        "gb1_avoid_55_km_d": round(gb1_avoid_55_total, 0),
        "gb1_avoid_60_km_d": round(gb1_avoid_60, 0),
        "water_gb1_48_m3_central": round(w48_gb1_c, 0),
        "water_gb1_48_m3_range": [round(w48_gb1_lo, 0), round(w48_gb1_hi, 0)],
        "water_gb1_48_thermo_min_m3": round(w48_gb1_min, 0),
        "water_gb1_55_m3_central": round(w55_gb1_c, 0),
        "water_gb1_55_m3_range": [round(w55_gb1_lo, 0), round(w55_gb1_hi, 0)],
        "elec_gb1_48_MWh_central": round(e48_gb1_c, 1),
        "elec_gb1_48_MWh_range": [round(e48_gb1_lo, 1), round(e48_gb1_hi, 1)],
        "co2_gb1_48_t_central": round(co2_48_gb1_c, 1),
        "co2_gb1_48_t_range": [round(co2_48_gb1_lo, 1), round(co2_48_gb1_hi, 1)],
        "water_net_48_m3_central": round(w48_net_c, 0),
        "water_net_48_m3_range": [round(w48_net_lo, 0), round(w48_net_hi, 0)],
        "elec_net_48_MWh_central": round(e48_net_c, 1),
        "co2_net_48_t_central": round(co2_48_net_c, 1),
        "pax_delay_bare_hr": round(pax_delay_bare_c, 0),
        "pax_delay_fab_hr": round(pax_delay_fab_c, 0),
        "pax_delay_avoid_hr_central": round(pax_delay_avoid_c, 0),
        "pax_delay_avoid_hr_range": [round(pax_delay_avoid_lo, 0), round(pax_delay_avoid_hi, 0)],
        "pax_delay_red_pct": round(delay_red_pct, 1),
        "avoid_pax_exposures_M": round(avoid_pax_trips_c / 1e6, 2),
    }

results = [run_scenario(lbl, dT) for lbl, dT in SCENARIOS]

print(f"Physics constants: Q_cool={Q_COOL_KW_KM:.1f} kW/km | Thermo min={WATER_THERMO_MIN:.2f} m3/(km*d) | "
      f"Wayside central={WATER_CENTRAL:.2f} (range {WATER_LOW:.2f}-{WATER_HIGH:.2f}) m3/(km*d) | "
      f"Pump e={E_PUMP_CENTRAL:.3f} ({E_PUMP_LOW:.3f}-{E_PUMP_HIGH:.3f}) kWh/m3 | EF={EF_GRID_KR} tCO2e/MWh")
print(f"Gyeongbu Phase 1 open-air length: {results[0]['gb1_open_km']} km | Daily Pax: {PAX_DAY_GB:,.0f} (Daytime 35%: {PAX_DAY_GB*F_DAY_CENTRAL:,.0f})\n")

print(f"{'Scenario':17s} | {'GB1 >=48 km·d':>13s} | {'Water GB1 (m3)':>22s} | {'Elec (MWh)':>14s} | {'CO2e (t)':>10s} | {'Avoid Pax-hr (GB1)':>24s} | {'Red%':>5s} | {'Avoid Pax(M)':>12s}")
print("-" * 135)
for r in results:
    w_str = f"{r['water_gb1_48_m3_central']:,.0f} ({r['water_gb1_48_m3_range'][0]/1e3:.0f}-{r['water_gb1_48_m3_range'][1]/1e3:.0f}k)"
    e_str = f"{r['elec_gb1_48_MWh_central']:.1f} ({r['elec_gb1_48_MWh_range'][0]:.1f}-{r['elec_gb1_48_MWh_range'][1]:.1f})"
    p_str = f"{r['pax_delay_avoid_hr_central']:,.0f} ({r['pax_delay_avoid_hr_range'][0]/1e3:.0f}-{r['pax_delay_avoid_hr_range'][1]/1e3:.0f}k)"
    print(f"{r['scenario']:17s} | {r['gb1_bare_48_km_d']:13,.0f} | {w_str:>22s} | {e_str:>14s} | {r['co2_gb1_48_t_central']:10.1f} | {p_str:>24s} | {r['pax_delay_red_pct']:5.1f} | {r['avoid_pax_exposures_M']:12.2f}")

out_json = "./sustainability_cobenefits.json"
os.makedirs(os.path.dirname(out_json), exist_ok=True)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({
        "constants": {
            "Q_cool_kW_per_km": round(Q_COOL_KW_KM, 2),
            "water_thermo_min_m3_per_km_day": round(WATER_THERMO_MIN, 3),
            "water_central_m3_per_km_day": round(WATER_CENTRAL, 3),
            "water_range_m3_per_km_day": [round(WATER_LOW, 3), round(WATER_HIGH, 3)],
            "e_pump_central_kWh_per_m3": round(E_PUMP_CENTRAL, 4),
            "e_pump_range_kWh_per_m3": [round(E_PUMP_LOW, 4), round(E_PUMP_HIGH, 4)],
            "EF_grid_KR_tCO2e_per_MWh": EF_GRID_KR,
            "pax_year_GB": PAX_YEAR_GB,
            "pax_day_GB": round(PAX_DAY_GB, 1),
            "f_day_central": F_DAY_CENTRAL,
            "f_day_range": [F_DAY_LOW, F_DAY_HIGH],
            "dt_55_min_per_km": round(DT_55_H_KM * 60.0, 4),
            "dt_60_min_per_km": round(DT_60_H_KM * 60.0, 4),
        },
        "scenarios": results
    }, f, indent=2, ensure_ascii=False)
print("\nSaved:", out_json)
