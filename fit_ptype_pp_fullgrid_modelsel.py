import numpy as np
import pandas as pd
import math
from scipy.optimize import curve_fit

# -----------------------------
# INPUT / OUTPUT
# -----------------------------
DATA_PATH = "p type-PP G.xlsx"
OUT_PATH = "ptype_pp_first_order_fits_model_selected_FULLGRID.xlsx"

# -----------------------------
# LOAD DATA
# -----------------------------
raw = pd.read_excel(DATA_PATH)
x = raw.iloc[:, 0].to_numpy()
y = raw.iloc[:, 1].to_numpy()
sh_all = raw.columns[2:].astype(float).to_numpy()
Y_all = raw.iloc[:, 2:].to_numpy(dtype=float)

mask = (sh_all >= 1306) & (sh_all <= 1705)
sh = sh_all[mask]
Y = Y_all[:, mask]

# -----------------------------
# MODELS
# -----------------------------
def lorentz(xx, A, x0, g):
    return A * (g*g / ((xx - x0)**2 + g*g))

def model5(xx,
           AD,xD,gD,
           AP14,xP14,gP14,
           AG1,xG1,gG1,
           AGm,xGm,gGm,
           AGp,xGp,gGp,
           m,b):
    return (lorentz(xx,AD,xD,gD) +
            lorentz(xx,AP14,xP14,gP14) +
            lorentz(xx,AG1,xG1,gG1) +
            lorentz(xx,AGm,xGm,gGm) +
            lorentz(xx,AGp,xGp,gGp) +
            m*xx + b)

def model6(xx,
           AD,xD,gD,
           AP14,xP14,gP14,
           AP15,xP15,gP15,
           AG1,xG1,gG1,
           AGm,xGm,gGm,
           AGp,xGp,gGp,
           m,b):
    return (lorentz(xx,AD,xD,gD) +
            lorentz(xx,AP14,xP14,gP14) +
            lorentz(xx,AP15,xP15,gP15) +
            lorentz(xx,AG1,xG1,gG1) +
            lorentz(xx,AGm,xGm,gGm) +
            lorentz(xx,AGp,xGp,gGp) +
            m*xx + b)

# -----------------------------
# BOUNDS (same logic as before)
# -----------------------------
lb5 = np.array([0,1320,1,  0,1415,1,  0,1525,1,  0,1555,1,  0,1580,1, -0.2,-50], float)
ub5 = np.array([200,1385,80,200,1470,80,200,1570,80,200,1590,80,200,1620,80, 0.2,150], float)

# P1510 tightly constrained to 1495–1520 (cannot drift into G region)
lb6 = np.array([0,1320,1,  0,1415,1,  0,1495,1,  0,1525,1,  0,1555,1,  0,1580,1, -0.2,-50], float)
ub6 = np.array([200,1385,80,200,1470,80,200,1520,80,200,1570,80,200,1590,80,200,1620,80, 0.2,150], float)

def clamp(p, lb, ub):
    p = np.array(p, float)
    p = np.where(np.isfinite(p), p, (lb+ub)/2)
    return np.minimum(np.maximum(p, lb+1e-9), ub-1e-9)

# Initial guesses
p0_5 = [40,1350,15,  6,1440,12,  25,1550,12,  35,1569,12,  50,1594,12,  0.0,0.0]
p0_6 = [40,1350,15,  6,1440,12,  4,1507,10,  25,1550,12,  35,1569,12,  50,1594,12,  0.0,0.0]

win_sel = (sh >= 1500) & (sh <= 1520)
win_p   = (sh >= 1498) & (sh <= 1520)

# -----------------------------
# STEP 1: 5-PEAK FIT EVERYWHERE (FULL GRID)
# -----------------------------
rows = []
warm = None

for i in range(Y.shape[0]):
    inten = Y[i]
    maxv = np.nanmax(inten)
    if (not np.isfinite(maxv)) or maxv == 0:
        rows.append({"idx": i, "x": x[i], "y": y[i], "model_class":"5peak", "converged": False})
        continue

    yn = inten / maxv * 100.0

    p0 = warm if warm is not None else p0_5
    p0 = list(p0)
    p0[-1] = float(np.nanmin(yn))  # baseline offset guess
    p0 = clamp(p0, lb5, ub5)

    try:
        popt, _ = curve_fit(model5, sh, yn, p0=p0, bounds=(lb5,ub5), method="trf", maxfev=6000)
        conv = True
        warm = popt
    except Exception:
        popt = np.full(17, np.nan)
        conv = False

    if conv:
        fit = model5(sh, *popt)
        resid = yn - fit
        ss_res = float(np.nansum(resid**2))
        ss_tot = float(np.nansum((yn - float(np.nanmean(yn)))**2))
        r2 = 1 - ss_res/ss_tot if ss_tot != 0 else np.nan
        chi2 = ss_res
        red_chi2 = chi2 / (len(sh) - len(popt))

        rwin = resid[win_sel]
        rms_win = float(np.sqrt(np.nanmean(rwin**2)))
        area_pos = float(np.trapz(np.maximum(rwin,0), sh[win_sel]))
    else:
        chi2 = red_chi2 = r2 = rms_win = area_pos = np.nan

    AD,xD,gD, AP14,xP14,gP14, AG1,xG1,gG1, AGm,xGm,gGm, AGp,xGp,gGp, m,b = popt

    D_area   = math.pi * AD  * gD
    P14_area = math.pi * AP14* gP14
    G1_area  = math.pi * AG1 * gG1
    Gm_area  = math.pi * AGm * gGm
    Gp_area  = math.pi * AGp * gGp
    G_height = AG1 + AGm + AGp
    G_area   = G1_area + Gm_area + Gp_area

    rows.append({
        "idx": i, "x": x[i], "y": y[i],
        "model_class":"5peak",
        "converged": conv,
        "iterations": np.nan,
        "chi2": chi2, "red_chi2": red_chi2, "R2": r2,
        "resid1500_1520_rms": rms_win,
        "resid1500_1520_area_pos": area_pos,

        "D_pos": xD, "D_FWHM": 2*gD, "D_height": AD, "D_area": D_area,
        "P1440_pos": xP14, "P1440_FWHM": 2*gP14, "P1440_height": AP14, "P1440_area": P14_area,

        "P1510_pos": np.nan, "P1510_FWHM": np.nan, "P1510_height": np.nan, "P1510_area": np.nan,

        "G1_pos": xG1, "G1_FWHM": 2*gG1, "G1_height": AG1, "G1_area": G1_area,
        "Gm_pos": xGm, "Gm_FWHM": 2*gGm, "Gm_height": AGm, "Gm_area": Gm_area,
        "Gp_pos": xGp, "Gp_FWHM": 2*gGp, "Gp_height": AGp, "Gp_area": Gp_area,

        "ID_IG_height": (AD/G_height) if (np.isfinite(G_height) and G_height != 0) else np.nan,
        "AD_AG_area": (D_area/G_area) if (np.isfinite(G_area) and G_area != 0) else np.nan,
    })

res5 = pd.DataFrame(rows)

# -----------------------------
# SELECT PIXELS THAT NEED P1510
# (same percentile logic as before)
# -----------------------------
conv5 = res5[res5["converged"] == True].copy()
rms_thr  = float(np.nanpercentile(conv5["resid1500_1520_rms"], 95))
area_thr = float(np.nanpercentile(conv5["resid1500_1520_area_pos"], 90))

need = (res5["converged"]==True) & \
       (res5["resid1500_1520_rms"]>=rms_thr) & \
       (res5["resid1500_1520_area_pos"]>=area_thr)

need_idx = res5.loc[need, "idx"].astype(int).tolist()

# -----------------------------
# STEP 2: REFIT SELECTED PIXELS WITH 6-PEAK (FULL GRID)
# -----------------------------
res = res5.copy()
warm6 = None

for idx in need_idx:
    inten = Y[idx]
    maxv = np.nanmax(inten)
    if (not np.isfinite(maxv)) or maxv == 0:
        continue

    yn = inten / maxv * 100.0
    row = res5.loc[res5["idx"]==idx].iloc[0]

    # Build P1510 initial amplitude from positive residual in 1498–1520
    b0 = float(np.nanmin(yn))
    fit5 = (lorentz(sh,row.D_height,row.D_pos,row.D_FWHM/2) +
            lorentz(sh,row.P1440_height,row.P1440_pos,row.P1440_FWHM/2) +
            lorentz(sh,row.G1_height,row.G1_pos,row.G1_FWHM/2) +
            lorentz(sh,row.Gm_height,row.Gm_pos,row.Gm_FWHM/2) +
            lorentz(sh,row.Gp_height,row.Gp_pos,row.Gp_FWHM/2) + b0)

    resid = yn - fit5
    A15_0 = float(np.nanmax(np.maximum(resid[win_p], 0)))

    p0 = warm6 if warm6 is not None else [
        row.D_height,row.D_pos,row.D_FWHM/2,
        row.P1440_height,row.P1440_pos,row.P1440_FWHM/2,
        max(A15_0,0.5),1507.0,8.0,
        row.G1_height,row.G1_pos,row.G1_FWHM/2,
        row.Gm_height,row.Gm_pos,row.Gm_FWHM/2,
        row.Gp_height,row.Gp_pos,row.Gp_FWHM/2,
        0.0,b0
    ]
    p0 = clamp(p0, lb6, ub6)

    try:
        popt, _ = curve_fit(model6, sh, yn, p0=p0, bounds=(lb6,ub6), method="trf", maxfev=7000)
        warm6 = popt
    except Exception:
        continue

    fit = model6(sh, *popt)
    resid2 = yn - fit
    ss_res = float(np.nansum(resid2**2))
    ss_tot = float(np.nansum((yn - float(np.nanmean(yn)))**2))
    r2 = 1 - ss_res/ss_tot if ss_tot != 0 else np.nan
    chi2 = ss_res
    red_chi2 = chi2 / (len(sh) - len(popt))

    AD,xD,gD, AP14,xP14,gP14, AP15,xP15,gP15, AG1,xG1,gG1, AGm,xGm,gGm, AGp,xGp,gGp, m,b = popt

    D_area   = math.pi * AD  * gD
    P14_area = math.pi * AP14* gP14
    P15_area = math.pi * AP15* gP15
    G1_area  = math.pi * AG1 * gG1
    Gm_area  = math.pi * AGm * gGm
    Gp_area  = math.pi * AGp * gGp
    G_height = AG1 + AGm + AGp
    G_area   = G1_area + Gm_area + Gp_area

    j = res.index[res["idx"]==idx][0]
    res.loc[j, "model_class"] = "6peak"
    res.loc[j, ["chi2","red_chi2","R2"]] = [chi2, red_chi2, r2]

    res.loc[j, ["D_pos","D_FWHM","D_height","D_area"]] = [xD,2*gD,AD,D_area]
    res.loc[j, ["P1440_pos","P1440_FWHM","P1440_height","P1440_area"]] = [xP14,2*gP14,AP14,P14_area]
    res.loc[j, ["P1510_pos","P1510_FWHM","P1510_height","P1510_area"]] = [xP15,2*gP15,AP15,P15_area]

    res.loc[j, ["G1_pos","G1_FWHM","G1_height","G1_area"]] = [xG1,2*gG1,AG1,G1_area]
    res.loc[j, ["Gm_pos","Gm_FWHM","Gm_height","Gm_area"]] = [xGm,2*gGm,AGm,Gm_area]
    res.loc[j, ["Gp_pos","Gp_FWHM","Gp_height","Gp_area"]] = [xGp,2*gGp,AGp,Gp_area]

    res.loc[j, "ID_IG_height"] = (AD/G_height) if (np.isfinite(G_height) and G_height != 0) else np.nan
    res.loc[j, "AD_AG_area"]   = (D_area/G_area) if (np.isfinite(G_area) and G_area != 0) else np.nan

# -----------------------------
# EXPORT EXCEL (same structure)
# -----------------------------
res["model_used"] = np.where(
    res["model_class"]=="6peak",
    "6peak full-grid: Lorentz(D)+Lorentz(P1440)+Lorentz(P1510[1495-1520])+Lorentz(G1)+Lorentz(G-)+Lorentz(G+)+linear baseline; normalize 0-100; no smoothing; bounded TRF; warm-start; fit on full grid.",
    "5peak full-grid: Lorentz(D)+Lorentz(P1440)+Lorentz(G1)+Lorentz(G-)+Lorentz(G+)+linear baseline; normalize 0-100; no smoothing; bounded TRF; warm-start; fit on full grid."
)

conv_all = res[res["converged"]==True].copy()
avg_all = conv_all.drop(columns=["model_used"]).describe().loc[["mean","std"]].T
avg_5   = conv_all[conv_all["model_class"]=="5peak"].drop(columns=["model_used"]).describe().loc[["mean","std"]].T
avg_6   = conv_all[conv_all["model_class"]=="6peak"].drop(columns=["model_used"]).describe().loc[["mean","std"]].T

model_map = res.assign(model_code=np.where(res["model_class"]=="6peak",6,5)).pivot(index="y", columns="x", values="model_code")

maps={}
for col in res.columns:
    if col in ["idx","x","y","converged","iterations","model_used","model_class"]:
        continue
    maps[col] = res.pivot(index="y", columns="x", values=col)

summary = pd.DataFrame([{
    "total_pixels": int(res.shape[0]),
    "converged_5peak": int(res5["converged"].sum()),
    "rms_thr_95pct": rms_thr,
    "area_thr_90pct": area_thr,
    "pixels_selected_for_6peak": int(len(need_idx)),
    "pixels_6peak_final": int((res["model_class"]=="6peak").sum())
}])

with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as w:
    res.drop(columns=["idx"]).to_excel(w, sheet_name="pixel_fits", index=False)
    summary.to_excel(w, sheet_name="selection_summary", index=False)
    avg_all.to_excel(w, sheet_name="averages_converged_only")
    avg_5.to_excel(w, sheet_name="averages_5peak_only")
    avg_6.to_excel(w, sheet_name="averages_6peak_only")
    model_map.to_excel(w, sheet_name="model_code_map")
    for name, mat in maps.items():
        mat.to_excel(w, sheet_name=name[:31])

print("Wrote:", OUT_PATH)
