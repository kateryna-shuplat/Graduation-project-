"""
Сектори:
  Сектор 1 — Промисловість і сільське господарство (MA)
  Сектор 2 — Торгівля, нерухомість, фінанси (TF)
  Сектор 3 — Сфера послуг (SV)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import integrate
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# 0. ВХІДНІ ДАНІ (зчитані з файлів Держстату, млн грн / тис. грн → уніфіковано)

РОКИ = list(range(2015, 2025))          # τ₀ = 2015, τ₁ = 2024 (N = 10)
N = len(РОКИ)                            # обсяг вибірки

# ВВП загальний (млн грн, ввп.xlsx)
Y_fact = np.array([1988544, 2385367, 2981227, 3560302,
                   3977198, 4222026, 5450849, 5239114,
                   6627961, 7662376], dtype=float)

# Секторальні ВВП: Y1 — Сектор 1; Y2 — Сектор 2; Y3 — Сектор 3 (млн грн, вдв.xlsx)
Y1_fact = np.array([671876, 832590, 997711, 1190311,
                    1254631, 1271256, 1855441, 1392756,
                    1765603, 2018576], dtype=float)
Y2_fact = np.array([611446, 701800, 873874, 1028908,
                    1182943, 1282535, 1563285, 1294668,
                    1682643, 1961700], dtype=float)
Y3_fact = np.array([310980, 365773, 481523, 585888,
                    717398, 766401, 929549, 801831,
                    954458, 1119113], dtype=float)

# Залишкова вартість основних фондів 
X1_fact = np.array([1055923629,  1186140214,  1298016910.4, 1462425864.5,
                    1760056186.7, 1850184736.3, 2091460195.1, 1993998924.1,
                    2227311304.1, 2459403049.7], dtype=float)   # тис. грн
X2_fact = np.array([1157711936.4, 1261857374.7, 1100097714.7, 1113516579.5,
                    1086441886.7, 1203188111.8, 1230127396.6, 1245055938.1,
                    1383681607.2, 1464224281.7], dtype=float)
X3_fact = np.array([447903892.4,  323580987.4,  371849564.9,  411014824.5,
                    424898877.5,  485639625.7,  497359304.7,  490357470.1,
                    536540330.5,  599818047.1], dtype=float)

# Знос основних фондів (тис. грн, знос.xlsx)
D1_fact = np.array([3163472578.2, 2207095986.1, 1644923785.5, 2256999885.1,
                    2277792369.9, 2853364128.0, 2803421189.1, 2251518428.1,
                    2952243126.2, 3104590762.4], dtype=float)
D2_fact = np.array([933189831.1,  1110728632.9,  962922724.3, 1437633797.5,
                    931069135.7,   981155740.2, 1018901295.9, 1079969221.0,
                    1171664437.0, 1312966709.3], dtype=float)
D3_fact = np.array([501770179.4, 1067474303.3, 1279796942.0, 1422542077.3,
                    1514889415.9, 1725070209.6, 1775067046.0, 1369274908.4,
                    1566147113.1, 1616376599.3], dtype=float)

# Конвертуємо дані основних фондів у млн грн для однорідності
X1_fact /= 1e3; X2_fact /= 1e3; X3_fact /= 1e3
D1_fact /= 1e3; D2_fact /= 1e3; D3_fact /= 1e3

# КРОК 1: ЗНЕРОЗМІРЕННЯ (базовий рік τ₀ = 2015 → t = 0)
print("=" * 70)
print("КРОК 1: ЗНЕРОЗМІРЕННЯ ДАНИХ (базовий рік 2015 = t=0)")
print("=" * 70)

# Нормуємо кожний ряд на значення 2015 (τ₀)
y  = Y_fact  / Y_fact[0]
y1 = Y1_fact / Y1_fact[0]
y2 = Y2_fact / Y2_fact[0]
y3 = Y3_fact / Y3_fact[0]
x1 = X1_fact / X1_fact[0]
x2 = X2_fact / X2_fact[0]
x3 = X3_fact / X3_fact[0]
d1 = D1_fact / X1_fact[0]   # знос нормуємо на X(τ₀)
d2 = D2_fact / X2_fact[0]
d3 = D3_fact / X3_fact[0]

# Часова вісь: t ∈ {-9, -8, ..., -1, 0}  (τ₁+1 = 2025 → t*=0)
t_vals = np.array(РОКИ) - 2025           # t = τ - τ* = τ - 2025

print(f"Часова вісь t: {t_vals}")
print(f"Знерозмірений y(t=−9)=1.000, y(t=0)={y[-1]:.4f} (прогнозна точка)")

# КРОК 2: РОЗРАХУНОК КОЕФІЦІЄНТІВ АМОРТИЗАЦІЇ λᵢ (формула 3.1)
print("\n" + "=" * 70)
print("КРОК 2: КОЕФІЦІЄНТИ АМОРТИЗАЦІЇ λᵢ (формула 3.1)")
print("=" * 70)

def obchysly_lambdu(D_arr, X_arr):
    """λᵢ = (1/N) · Σ(Dτi / Xτi)  — формула (3.1)"""
    return np.mean(D_arr / X_arr)

lam1 = obchysly_lambdu(D1_fact, X1_fact)
lam2 = obchysly_lambdu(D2_fact, X2_fact)
lam3 = obchysly_lambdu(D3_fact, X3_fact)

print(f"λ₁ (Промисловість, С/Г)  = {lam1:.6f}")
print(f"λ₂ (Торгівля, Фінанси)   = {lam2:.6f}")
print(f"λ₃ (Сфера послуг)        = {lam3:.6f}")

lambdy = [lam1, lam2, lam3]

# ДОПОМІЖНІ ФУНКЦІЇ ДЛЯ АНАЛІТИЧНОГО ІНТЕГРУВАННЯ Ji(t)
def J_constant(lam, t):
    """∫₀ᵗ e^{−λs} · d₁ ds → e^{λt} · d₁/λ · (1 − e^{−λt})"""
    # Внесок від сталого члена d₁i: Ji = e^{λt} ∫₀ᵗ e^{−λs} ds
    # Аналітично: (e^{λt} - 1) / λ
    return (np.exp(lam * t) - 1.0) / lam

def J_exp(v, lam, t):
    """Внесок від e^{vt}: e^{λt} ∫₀ᵗ e^{−λs}·e^{vs} ds = (e^{vt}−e^{λt})/(v−λ)
       Формула (3.3): d₂·(e^{vt}−e^{λt})/(v−λ)"""
    if abs(v - lam) < 1e-10:
        # Вироджений випадок: e^{λt}·t
        return t * np.exp(lam * t)
    return (np.exp(v * t) - np.exp(lam * t)) / (v - lam)

def J_cos(omega, k, lam, t):
    """Внесок від cos(k·ω·t): e^{λt} ∫₀ᵗ e^{−λs}·cos(kωs) ds
       Аналітично: [λ·cos(kωt) + kω·sin(kωt) − λ·e^{−λt}] / (λ²+(kω)²) · e^{λt}
    """
    kw = k * omega
    denom = lam**2 + kw**2
    return (lam * np.cos(kw * t) + kw * np.sin(kw * t) - lam * np.exp(-lam * t)) / denom * np.exp(lam * t)

def J_sin(omega, k, lam, t):
    """Внесок від sin(k·ω·t): e^{λt} ∫₀ᵗ e^{−λs}·sin(kωs) ds
       Аналітично: [λ·sin(kωt) − kω·cos(kωt) + kω·e^{−λt}] / (λ²+(kω)²) · e^{λt}
    """
    kw = k * omega
    denom = lam**2 + kw**2
    return (lam * np.sin(kw * t) - kw * np.cos(kw * t) + kw * np.exp(-lam * t)) / denom * np.exp(lam * t)

def pobuduvaty_Ji(coefs_y, lam, v, omega, t_arr):
    """
    Будує аналітично Ji(t) = e^{λt} ∫₀ᵗ e^{−λs} · yi(s) ds
    де yi(s) = d1 + d2·e^{vs} + d3·cos(ωs) + d4·sin(ωs) + d5·cos(2ωs) + d6·sin(2ωs)
    coefs_y — словник {назва: (коефіцієнт, функція_регресора)}
    """
    Ji = np.zeros_like(t_arr, dtype=float)
    for name, coef in coefs_y.items():
        if name == 'const':
            Ji += coef * J_constant(lam, t_arr)
        elif name == 'exp':
            Ji += coef * J_exp(v, lam, t_arr)
        elif name == 'cos1':
            Ji += coef * J_cos(omega, 1, lam, t_arr)
        elif name == 'sin1':
            Ji += coef * J_sin(omega, 1, lam, t_arr)
        elif name == 'cos2':
            Ji += coef * J_cos(omega, 2, lam, t_arr)
        elif name == 'sin2':
            Ji += coef * J_sin(omega, 2, lam, t_arr)
    return Ji

# ФУНКЦІЯ ДЛЯ РАФІНУВАННЯ МНК-МОДЕЛІ ВВП (підрозділ 3.2, алгоритм рафінування)
# ─────────────────────────────────────────────────────────────────────────────

def mhk_rafynuvannya(Z, y_obs, alpha=0.05):
    """
    Послідовне рафінування: виключаємо найменш значущий регресор
    до тих пір, поки всі |t_j| ≥ t_крит.

    Повертає:
        result   — об'єкт statsmodels
        mask     — булева маска збережених стовпців Z
        R2       — коефіцієнт детермінації
        CI       — індекс обумовленості (формула 3.14)
        coefs    — масив оцінених коефіцієнтів (у порядку mask)
    """
    n, p = Z.shape
    mask = np.ones(p, dtype=bool)

    while True:
        Z_cur = Z[:, mask]
        result = sm.OLS(y_obs, Z_cur).fit()
        t_stat = np.abs(result.tvalues)
        df = n - mask.sum()
        t_crit = 1.96 if df > 30 else (2.0 if df > 20 else 2.262)  # α=0.05

        if np.all(t_stat >= t_crit) or mask.sum() <= 1:
            break
        # Виключаємо коефіцієнт з найменшим |t|
        idx_cur = np.where(mask)[0]
        worst = idx_cur[np.argmin(t_stat)]
        mask[worst] = False

    Z_fin = Z[:, mask]
    result_fin = sm.OLS(y_obs, Z_fin).fit()

    # Індекс обумовленості CI = sqrt(λmax / λmin) матриці Z'Z (формула 3.14)
    ZtZ = Z_fin.T @ Z_fin
    eigvals = np.linalg.eigvalsh(ZtZ)
    eigvals = eigvals[eigvals > 0]
    CI = np.sqrt(eigvals[-1] / eigvals[0]) if len(eigvals) > 0 else np.inf

    return result_fin, mask, result_fin.rsquared, CI

# КРОК 3: МУЛЬТИКРИТЕРІАЛЬНИЙ РЕГУЛЯТОР — цикл по v
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("КРОК 3: МУЛЬТИКРИТЕРІАЛЬНИЙ РЕГУЛЯТОР — перебір v ∈ [0.01, 0.15]")
print("=" * 70)

# Оптимальна частота ω (за максимумом R² для рівнянь ВВП)
# ω ∈ {2πk/N, k=1,..., N//2}
def optimalna_omega(y_obs, v, t_arr):
    """Перебираємо k та повертаємо ω з максимальним R² для yi"""
    N_loc = len(t_arr)
    best_R2, best_omega = -np.inf, 2 * np.pi / N_loc
    for k in range(1, N_loc // 2 + 1):
        omega_k = 2 * np.pi * k / N_loc
        z_exp   = np.exp(v * t_arr)
        Z_trial = np.column_stack([
            np.ones(N_loc), z_exp,
            np.cos(omega_k * t_arr), np.sin(omega_k * t_arr),
            np.cos(2 * omega_k * t_arr), np.sin(2 * omega_k * t_arr)
        ])
        try:
            r = sm.OLS(y_obs, Z_trial).fit()
            if r.rsquared > best_R2:
                best_R2 = r.rsquared
                best_omega = omega_k
        except Exception:
            pass
    return best_omega

# Сітка v (крок 0.005)
v_grid = np.arange(0.01, 0.151, 0.005)

# Зберігаємо результати для кожного v
resultaty_v = []

for v_k in v_grid:
    # Обираємо оптимальну ω для даного v (по усередненому R²)
    R2_omega = []
    for yi_obs in [y1, y2, y3]:
        R2_omega.append(optimalna_omega(yi_obs, v_k, t_vals))
    omega_k = np.mean(R2_omega)   # усереднена частота (на практиці ≈ однакова)

    e_lam1 = np.exp(lam1 * t_vals)
    e_lam2 = np.exp(lam2 * t_vals)
    e_lam3 = np.exp(lam3 * t_vals)

    # Матриця регресорів ВВП: [1, e^{vt}, cos(ωt), sin(ωt), cos(2ωt), sin(2ωt)]
    def matrycya_vvp(v_loc, omega_loc, t_arr):
        return np.column_stack([
            np.ones(len(t_arr)),
            np.exp(v_loc * t_arr),
            np.cos(omega_loc * t_arr),
            np.sin(omega_loc * t_arr),
            np.cos(2 * omega_loc * t_arr),
            np.sin(2 * omega_loc * t_arr)
        ])

    Z_vvp = matrycya_vvp(v_k, omega_k, t_vals)

    #  Рафінування моделей ВВП
    res_y1, mask_y1, R2_y1, CI_y1 = mhk_rafynuvannya(Z_vvp, y1)
    res_y2, mask_y2, R2_y2, CI_y2 = mhk_rafynuvannya(Z_vvp, y2)
    res_y3, mask_y3, R2_y3, CI_y3 = mhk_rafynuvannya(Z_vvp, y3)

    # Перевірка умови CI < 35 для ВВП-моделей
    if any(ci >= 35 for ci in [CI_y1, CI_y2, CI_y3]):
        continue

    #  Аналітичний J_i(t) для кожного сектора
    nazvy_reg = ['const', 'exp', 'cos1', 'sin1', 'cos2', 'sin2']

    def coefs_dict(result, mask):
        """Повертає словник {назва: коеф} для ненульових регресорів"""
        d = {}
        idx = 0
        for j, name in enumerate(nazvy_reg):
            if mask[j]:
                d[name] = result.params[idx]
                idx += 1
        return d

    cd1 = coefs_dict(res_y1, mask_y1)
    cd2 = coefs_dict(res_y2, mask_y2)
    cd3 = coefs_dict(res_y3, mask_y3)

    J1 = pobuduvaty_Ji(cd1, lam1, v_k, omega_k, t_vals)
    J2 = pobuduvaty_Ji(cd2, lam2, v_k, omega_k, t_vals)
    J3 = pobuduvaty_Ji(cd3, lam3, v_k, omega_k, t_vals)

    #  МНК для основних фондів (формула 3.4)
    # xᵢ(t) = p₁ᵢ + p₂ᵢ·e^{λᵢt} + bᵢ·Jᵢ(t)
    Zx1 = np.column_stack([np.ones(N), e_lam1, J1])
    Zx2 = np.column_stack([np.ones(N), e_lam2, J2])
    Zx3 = np.column_stack([np.ones(N), e_lam3, J3])

    res_x1, mask_x1, R2_x1, CI_x1 = mhk_rafynuvannya(Zx1, x1)
    res_x2, mask_x2, R2_x2, CI_x2 = mhk_rafynuvannya(Zx2, x2)
    res_x3, mask_x3, R2_x3, CI_x3 = mhk_rafynuvannya(Zx3, x3)

    if any(ci >= 35 for ci in [CI_x1, CI_x2, CI_x3]):
        continue

    # ВВП-система (формула 2.7)
    # y(t) = c₀ + c₁·y₁(t) + c₂·y₂(t) + c₃·y₃(t)
    y1_fit = (Z_vvp[:, mask_y1] @ res_y1.params)
    y2_fit = (Z_vvp[:, mask_y2] @ res_y2.params)
    y3_fit = (Z_vvp[:, mask_y3] @ res_y3.params)

    Z_sys = np.column_stack([np.ones(N), y1_fit, y2_fit, y3_fit])
    res_sys, mask_sys, R2_sys, CI_sys = mhk_rafynuvannya(Z_sys, y)

    if CI_sys >= 35:
        continue

    #  Сума R² (критерій 3.12)
    suma_R2 = R2_y1 + R2_y2 + R2_y3 + R2_x1 + R2_x2 + R2_x3 + R2_sys

    #  Теоретичний довірчий інтервал у точці t=0 (формула 3.11) 
    def delta_prognoz(result, Z_full, mask, t_prog=0.0, v_loc=v_k, omega_loc=omega_k):
        """Відносна ширина довірчого інтервалу в точці прогнозу t=0"""
        z0 = np.array([1.0, np.exp(v_loc * t_prog),
                       np.cos(omega_loc * t_prog), np.sin(omega_loc * t_prog),
                       np.cos(2 * omega_loc * t_prog), np.sin(2 * omega_loc * t_prog)])
        z0_cur = z0[mask]
        n_loc = len(result.resid)
        p_loc = len(result.params)
        ZtZ_inv = np.linalg.inv(Z_full[:, mask].T @ Z_full[:, mask])
        sigma2  = result.mse_resid
        var_pred = sigma2 * (1.0 + z0_cur @ ZtZ_inv @ z0_cur)
        se_pred  = np.sqrt(var_pred)
        t_crit   = 2.0
        y_hat    = z0_cur @ result.params
        if abs(y_hat) < 1e-12:
            return np.inf
        return t_crit * se_pred / abs(y_hat)

    delta_y1 = delta_prognoz(res_y1, Z_vvp, mask_y1)
    delta_y2 = delta_prognoz(res_y2, Z_vvp, mask_y2)
    delta_y3 = delta_prognoz(res_y3, Z_vvp, mask_y3)

    # Для основних фондів — прогнозна точка потребує z0 з J(0)=0
    # При t=0: J_i(0) = 0, тому z0 = [1, 1, 0]
    def delta_kapital(result, Zx, mask_x):
        z0 = np.array([1.0, 1.0, 0.0])[mask_x]
        n_loc = len(result.resid)
        ZtZ_inv = np.linalg.inv(Zx[:, mask_x].T @ Zx[:, mask_x])
        sigma2   = result.mse_resid
        var_pred = sigma2 * (1.0 + z0 @ ZtZ_inv @ z0)
        se_pred  = np.sqrt(var_pred)
        t_crit   = 2.0
        y_hat    = z0 @ result.params
        if abs(y_hat) < 1e-12:
            return np.inf
        return t_crit * se_pred / abs(y_hat)

    delta_x1 = delta_kapital(res_x1, Zx1, mask_x1)
    delta_x2 = delta_kapital(res_x2, Zx2, mask_x2)
    delta_x3 = delta_kapital(res_x3, Zx3, mask_x3)

    suma_delta = delta_y1 + delta_y2 + delta_y3 + delta_x1 + delta_x2 + delta_x3

    resultaty_v.append({
        'v': v_k, 'omega': omega_k,
        'R2_y1': R2_y1, 'R2_y2': R2_y2, 'R2_y3': R2_y3,
        'R2_x1': R2_x1, 'R2_x2': R2_x2, 'R2_x3': R2_x3,
        'R2_sys': R2_sys, 'suma_R2': suma_R2,
        'CI_y1': CI_y1, 'CI_y2': CI_y2, 'CI_y3': CI_y3,
        'CI_x1': CI_x1, 'CI_x2': CI_x2, 'CI_x3': CI_x3,
        'CI_sys': CI_sys,
        'suma_delta': suma_delta,
        # Зберігання об'єктів моделей
        'res_y1': res_y1, 'res_y2': res_y2, 'res_y3': res_y3,
        'mask_y1': mask_y1, 'mask_y2': mask_y2, 'mask_y3': mask_y3,
        'res_x1': res_x1, 'res_x2': res_x2, 'res_x3': res_x3,
        'mask_x1': mask_x1, 'mask_x2': mask_x2, 'mask_x3': mask_x3,
        'res_sys': res_sys, 'mask_sys': mask_sys,
        'cd1': cd1, 'cd2': cd2, 'cd3': cd3,
        'Zx1': Zx1, 'Zx2': Zx2, 'Zx3': Zx3,
    })

df_res = pd.DataFrame([{k: v for k, v in r.items()
                         if not isinstance(v, (np.ndarray, dict, object.__class__)
                                           ) or isinstance(v, (float, int))}
                        for r in resultaty_v])

# Відбираємо стовпці з числовими значеннями для DataFrame
scalar_keys = ['v','omega','R2_y1','R2_y2','R2_y3','R2_x1','R2_x2','R2_x3',
               'R2_sys','suma_R2','CI_y1','CI_y2','CI_y3',
               'CI_x1','CI_x2','CI_x3','CI_sys','suma_delta']
df_res = pd.DataFrame([{k: r[k] for k in scalar_keys} for r in resultaty_v])

print(f"\nКількість допустимих значень v (CI<35 для всіх): {len(df_res)}")
print("\nТоп-5 значень v за сумою R²:")
print(df_res.sort_values('suma_R2', ascending=False)[
    ['v','R2_y1','R2_y2','R2_y3','R2_x1','R2_x2','R2_x3','R2_sys','suma_R2']
].head(5).to_string(index=False))

# Вибір оптимального v* (максимум суми R², при CI < 35 гарантовано)
idx_opt  = df_res['suma_R2'].idxmax()
v_opt    = resultaty_v[idx_opt]

print(f"\n★ Оптимальне v* = {v_opt['v']:.4f}")
print(f"  ω  = {v_opt['omega']:.4f}  (≈ {2*np.pi/v_opt['omega']:.1f} років/цикл)")
print(f"  Σ R² = {v_opt['suma_R2']:.4f}")

# КРОК 4: ПАРАМЕТРИ ПРИ ОПТИМАЛЬНОМУ v*
print("\n" + "=" * 70)
print("КРОК 4: ПАРАМЕТРИ ВВП-ФУНКЦІЙ ТА ОСНОВНИХ ФОНДІВ при v*")
print("=" * 70)

v_star  = v_opt['v']
omega_s = v_opt['omega']

res_y1_s = v_opt['res_y1']; mask_y1_s = v_opt['mask_y1']
res_y2_s = v_opt['res_y2']; mask_y2_s = v_opt['mask_y2']
res_y3_s = v_opt['res_y3']; mask_y3_s = v_opt['mask_y3']
res_x1_s = v_opt['res_x1']; mask_x1_s = v_opt['mask_x1']
res_x2_s = v_opt['res_x2']; mask_x2_s = v_opt['mask_x2']
res_x3_s = v_opt['res_x3']; mask_x3_s = v_opt['mask_x3']
res_sys_s = v_opt['res_sys']; mask_sys_s = v_opt['mask_sys']
cd1_s = v_opt['cd1']; cd2_s = v_opt['cd2']; cd3_s = v_opt['cd3']
Zx1_s = v_opt['Zx1']; Zx2_s = v_opt['Zx2']; Zx3_s = v_opt['Zx3']

# Назви регресорів для ВВП
reg_nazvy_vvp = ['1', 'e^{vt}', 'cos(ωt)', 'sin(ωt)', 'cos(2ωt)', 'sin(2ωt)']
reg_nazvy_x   = ['1', 'e^{λt}', 'J(t)']

def drukuy_model(name, result, mask, reg_list):
    print(f"\n{'─'*55}")
    print(f"Модель: {name}")
    print(f"{'─'*55}")
    print(f"  R² = {result.rsquared:.6f}   R²_adj = {result.rsquared_adj:.6f}")
    print(f"  {'Регресор':<18} {'Коеф.':<14} {'Ст.похибка':<14} {'t-стат.':<10} {'p-знач.'}")
    idxr = 0
    for j, nm in enumerate(reg_list):
        if mask[j]:
            p = result.params[idxr]
            se = result.bse[idxr]
            tv = result.tvalues[idxr]
            pv = result.pvalues[idxr]
            sig = '***' if pv < 0.01 else ('**' if pv < 0.05 else ('*' if pv < 0.10 else ''))
            print(f"  {nm:<18} {p:<14.6f} {se:<14.6f} {tv:<10.4f} {pv:.4f} {sig}")
            idxr += 1

drukuy_model("ВВП Сектор 1 y₁(t)", res_y1_s, mask_y1_s, reg_nazvy_vvp)
drukuy_model("ВВП Сектор 2 y₂(t)", res_y2_s, mask_y2_s, reg_nazvy_vvp)
drukuy_model("ВВП Сектор 3 y₃(t)", res_y3_s, mask_y3_s, reg_nazvy_vvp)
drukuy_model("Основні фонди x₁(t)", res_x1_s, mask_x1_s, reg_nazvy_x)
drukuy_model("Основні фонди x₂(t)", res_x2_s, mask_x2_s, reg_nazvy_x)
drukuy_model("Основні фонди x₃(t)", res_x3_s, mask_x3_s, reg_nazvy_x)

# КРОК 5: ВВП-СИСТЕМА (формула 2.7)
print("\n" + "=" * 70)
print("КРОК 5: ВВП-СИСТЕМА  Y(t) = c₀ + c₁·y₁ + c₂·y₂ + c₃·y₃ (формула 2.7)")
print("=" * 70)

Z_vvp_opt = np.column_stack([
    np.ones(N),
    np.exp(v_star * t_vals),
    np.cos(omega_s * t_vals), np.sin(omega_s * t_vals),
    np.cos(2 * omega_s * t_vals), np.sin(2 * omega_s * t_vals)
])

y1_fit_s = Z_vvp_opt[:, mask_y1_s] @ res_y1_s.params
y2_fit_s = Z_vvp_opt[:, mask_y2_s] @ res_y2_s.params
y3_fit_s = Z_vvp_opt[:, mask_y3_s] @ res_y3_s.params
y_fit_sys = np.column_stack([np.ones(N), y1_fit_s, y2_fit_s, y3_fit_s])[:, mask_sys_s] @ res_sys_s.params

reg_nazvy_sys = ['1', 'y₁(t)', 'y₂(t)', 'y₃(t)']
drukuy_model("ВВП-система Y(t)", res_sys_s, mask_sys_s, reg_nazvy_sys)

# ЗВЕДЕНА ТАБЛИЦЯ ПАРАМЕТРІВ
print("\n" + "=" * 70)
print("ЗВЕДЕНА ТАБЛИЦЯ ПАРАМЕТРІВ ПРИ v* = {:.4f}".format(v_star))
print("=" * 70)

# Витягуємо p₁, p₂, b із моделей основних фондів
def extract_p1_p2_b(result, mask_x):
    """Повертає (p1, p2, b) — можуть бути NaN якщо виключені"""
    p = np.full(3, np.nan)
    idx = 0
    for j in range(3):
        if mask_x[j]:
            p[j] = result.params[idx]
            idx += 1
    return p[0], p[1], p[2]

p1_1, p2_1, b1 = extract_p1_p2_b(res_x1_s, mask_x1_s)
p1_2, p2_2, b2 = extract_p1_p2_b(res_x2_s, mask_x2_s)
p1_3, p2_3, b3 = extract_p1_p2_b(res_x3_s, mask_x3_s)

# α₀ᵢ = −λᵢ·p̂₁ᵢ
alpha0_1 = -lam1 * (p1_1 if not np.isnan(p1_1) else 0.0)
alpha0_2 = -lam2 * (p1_2 if not np.isnan(p1_2) else 0.0)
alpha0_3 = -lam3 * (p1_3 if not np.isnan(p1_3) else 0.0)

tabl_param = pd.DataFrame({
    'Параметр':   ['λᵢ', 'p₁ᵢ', 'p₂ᵢ', 'bᵢ', 'α₀ᵢ',
                   'R²(yᵢ)', 'R²(xᵢ)', 'CI(yᵢ)', 'CI(xᵢ)'],
    'Сектор 1':   [lam1, p1_1, p2_1, b1, alpha0_1,
                   v_opt['R2_y1'], v_opt['R2_x1'],
                   v_opt['CI_y1'], v_opt['CI_x1']],
    'Сектор 2':   [lam2, p1_2, p2_2, b2, alpha0_2,
                   v_opt['R2_y2'], v_opt['R2_x2'],
                   v_opt['CI_y2'], v_opt['CI_x2']],
    'Сектор 3':   [lam3, p1_3, p2_3, b3, alpha0_3,
                   v_opt['R2_y3'], v_opt['R2_x3'],
                   v_opt['CI_y3'], v_opt['CI_x3']],
})
print(tabl_param.to_string(index=False))

print(f"\nR²(ВВП-система) = {v_opt['R2_sys']:.6f}")
print(f"CI(ВВП-система) = {v_opt['CI_sys']:.4f}")

# КРОК 6: ПІДСУМКОВА ТАБЛИЦЯ ЯКОСТІ PO ВСІХ v
print("\n" + "=" * 70)
print("ТАБЛИЦЯ ЯКОСТІ: ТОП-10 ЗНАЧЕНЬ v (SORTED by Σ R²)")
print("=" * 70)
show_cols = ['v','R2_y1','R2_y2','R2_y3','R2_x1','R2_x2','R2_x3','R2_sys','suma_R2']
print(df_res.sort_values('suma_R2', ascending=False)[show_cols].head(10).to_string(index=False))

print("\n— CI таблиця для оптимального v* —")
ci_cols = ['CI_y1','CI_y2','CI_y3','CI_x1','CI_x2','CI_x3','CI_sys']
for col in ci_cols:
    print(f"  {col}: {v_opt[col]:.4f}")

# КРОК 7: ПОБУДОВА ЗМОДЕЛЬОВАНИХ ТРАЄКТОРІЙ для ВІЗУАЛІЗАЦІЇ
# ─────────────────────────────────────────────────────────────────────────────

# Прогнозний горизонт (включно з t=0 та +2 роки вперед для ілюстрації)
t_prog = np.linspace(t_vals[0], 2.0, 200)

Z_prog = np.column_stack([
    np.ones(len(t_prog)),
    np.exp(v_star * t_prog),
    np.cos(omega_s * t_prog), np.sin(omega_s * t_prog),
    np.cos(2 * omega_s * t_prog), np.sin(2 * omega_s * t_prog)
])

y1_mod = Z_prog[:, mask_y1_s] @ res_y1_s.params
y2_mod = Z_prog[:, mask_y2_s] @ res_y2_s.params
y3_mod = Z_prog[:, mask_y3_s] @ res_y3_s.params

# Основні фонди (прогноз)
e_lam1_p = np.exp(lam1 * t_prog)
e_lam2_p = np.exp(lam2 * t_prog)
e_lam3_p = np.exp(lam3 * t_prog)

# Будуємо J для прогнозної сітки (на основі рафінованих cd)
J1_p = pobuduvaty_Ji(cd1_s, lam1, v_star, omega_s, t_prog)
J2_p = pobuduvaty_Ji(cd2_s, lam2, v_star, omega_s, t_prog)
J3_p = pobuduvaty_Ji(cd3_s, lam3, v_star, omega_s, t_prog)

Zx1_p = np.column_stack([np.ones(len(t_prog)), e_lam1_p, J1_p])
Zx2_p = np.column_stack([np.ones(len(t_prog)), e_lam2_p, J2_p])
Zx3_p = np.column_stack([np.ones(len(t_prog)), e_lam3_p, J3_p])

x1_mod = Zx1_p[:, mask_x1_s] @ res_x1_s.params
x2_mod = Zx2_p[:, mask_x2_s] @ res_x2_s.params
x3_mod = Zx3_p[:, mask_x3_s] @ res_x3_s.params

# ВВП-система прогноз
Z_sys_p = np.column_stack([np.ones(len(t_prog)), y1_mod, y2_mod, y3_mod])
y_sys_mod = Z_sys_p[:, mask_sys_s] @ res_sys_s.params

# Переводимо t_prog → роки
rokiv_prog = t_prog + 2025
rokiv_data = np.array(РОКИ)

# КРОК 8: ВІЗУАЛІЗАЦІЯ
fig = plt.figure(figsize=(18, 20))
fig.suptitle(
    f"Трисекторна модель Солоу — Україна (2015–2024)\n"
    f"Оптимальне v* = {v_star:.4f}  |  ω = {omega_s:.4f}  |  ΣR² = {v_opt['suma_R2']:.4f}",
    fontsize=14, fontweight='bold', y=0.98
)

gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.42, wspace=0.32)
clr_fact = '#2563EB'
clr_mod  = '#DC2626'
clr_prog = '#16A34A'

# Допоміжна функція для субграфіка
def subplot_ax(ax, t_d, y_d_raw, y_d_base, t_m, y_m, title, ylabel, y_label_unit='(знерозм.)'):
    """
    t_d, y_d_raw — роки та фактичні абсолютні дані
    y_d_base     — нормуючий базовий рік (y_d_raw[0])
    y_m          — змодельовані (знерозмірені)
    """
    y_fact_norm = y_d_raw / y_d_base
    # Вертикальна лінія t*=0 (2025)
    ax.axvline(2025, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.axvspan(2025, rokiv_prog[-1], alpha=0.06, color='green', label='Прогноз')
    ax.plot(t_d, y_fact_norm, 'o-', color=clr_fact, linewidth=2,
            markersize=5, label='Фактичні дані')
    ax.plot(t_m, y_m, '-', color=clr_mod, linewidth=2.0, label='Модель/Прогноз')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Рік', fontsize=9)
    ax.set_ylabel(f'{ylabel} {y_label_unit}', fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=30)

# 1. ВВП Сектор 1
ax1 = fig.add_subplot(gs[0, 0])
subplot_ax(ax1, rokiv_data, Y1_fact, Y1_fact[0], rokiv_prog, y1_mod,
           f'ВВП Сектор 1 (Пром. + С/Г)\nR²={v_opt["R2_y1"]:.4f}, CI={v_opt["CI_y1"]:.2f}',
           'y₁(t)')

# 2. ВВП Сектор 2
ax2 = fig.add_subplot(gs[0, 1])
subplot_ax(ax2, rokiv_data, Y2_fact, Y2_fact[0], rokiv_prog, y2_mod,
           f'ВВП Сектор 2 (Торгівля + Фінанси)\nR²={v_opt["R2_y2"]:.4f}, CI={v_opt["CI_y2"]:.2f}',
           'y₂(t)')

# 3. ВВП Сектор 3
ax3 = fig.add_subplot(gs[1, 0])
subplot_ax(ax3, rokiv_data, Y3_fact, Y3_fact[0], rokiv_prog, y3_mod,
           f'ВВП Сектор 3 (Сфера послуг)\nR²={v_opt["R2_y3"]:.4f}, CI={v_opt["CI_y3"]:.2f}',
           'y₃(t)')

# 4. Основні фонди Сектор 1
ax4 = fig.add_subplot(gs[1, 1])
subplot_ax(ax4, rokiv_data, X1_fact, X1_fact[0], rokiv_prog, x1_mod,
           f'Осн. фонди Сектор 1\nR²={v_opt["R2_x1"]:.4f}, CI={v_opt["CI_x1"]:.2f}',
           'x₁(t)')

# 5. Основні фонди Сектор 2
ax5 = fig.add_subplot(gs[2, 0])
subplot_ax(ax5, rokiv_data, X2_fact, X2_fact[0], rokiv_prog, x2_mod,
           f'Осн. фонди Сектор 2\nR²={v_opt["R2_x2"]:.4f}, CI={v_opt["CI_x2"]:.2f}',
           'x₂(t)')

# 6. Основні фонди Сектор 3
ax6 = fig.add_subplot(gs[2, 1])
subplot_ax(ax6, rokiv_data, X3_fact, X3_fact[0], rokiv_prog, x3_mod,
           f'Осн. фонди Сектор 3\nR²={v_opt["R2_x3"]:.4f}, CI={v_opt["CI_x3"]:.2f}',
           'x₃(t)')

# 7. ВВП-система
ax7 = fig.add_subplot(gs[3, 0])
y_fact_norm_sys = Y_fact / Y_fact[0]
ax7.axvline(2025, color='gray', linestyle='--', alpha=0.5, linewidth=1)
ax7.axvspan(2025, rokiv_prog[-1], alpha=0.06, color='green')
ax7.plot(rokiv_data, y_fact_norm_sys, 'o-', color=clr_fact, linewidth=2, markersize=5, label='Фактичний ВВП')
ax7.plot(rokiv_prog, y_sys_mod, '-', color=clr_mod, linewidth=2.0, label='ВВП-система (2.7)')
ax7.set_title(f'ВВП-система Y(t)\nR²={v_opt["R2_sys"]:.4f}, CI={v_opt["CI_sys"]:.2f}', fontsize=11, fontweight='bold')
ax7.set_xlabel('Рік', fontsize=9)
ax7.set_ylabel('y(t) (знерозм.)', fontsize=9)
ax7.legend(fontsize=8)
ax7.grid(True, alpha=0.3)
ax7.tick_params(axis='x', rotation=30)

# 8. Крива ΣR² від v
ax8 = fig.add_subplot(gs[3, 1])
df_sort = df_res.sort_values('v')
ax8.plot(df_sort['v'], df_sort['suma_R2'], 'b-o', markersize=4)
ax8.axvline(v_star, color='red', linestyle='--', linewidth=1.5,
            label=f'v*={v_star:.4f}')
ax8.set_title('Мультикритеріальний регулятор\nΣR²(v)', fontsize=11, fontweight='bold')
ax8.set_xlabel('v (параметр тренду)', fontsize=9)
ax8.set_ylabel('Σ R²', fontsize=9)
ax8.legend(fontsize=9)
ax8.grid(True, alpha=0.3)


import os
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'solow_3sector_ukraine.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f'\n✓ Графік збережено: {output_path}')

print("\n" + "=" * 70)
print("ФІНАЛЬНЕ РЕЗЮМЕ ІДЕНТИФІКОВАНОЇ МОДЕЛІ")
print("=" * 70)
print(f"\n  v* = {v_star:.4f}   ω = {omega_s:.4f} рад/рік")
print(f"\n  Коефіцієнти амортизації:")
print(f"    λ₁ = {lam1:.6f}  λ₂ = {lam2:.6f}  λ₃ = {lam3:.6f}")
print(f"\n  Коефіцієнти інвестування bᵢ (якщо ≠ NaN):")
print(f"    b₁ = {b1}   b₂ = {b2}   b₃ = {b3}")
print(f"\n  Стала α₀ᵢ = −λᵢ·p₁ᵢ:")
print(f"    α₀₁ = {alpha0_1:.6f}  α₀₂ = {alpha0_2:.6f}  α₀₃ = {alpha0_3:.6f}")
print(f"\n  Якість підгонки R²:")
print(f"    y₁: {v_opt['R2_y1']:.5f}  y₂: {v_opt['R2_y2']:.5f}  y₃: {v_opt['R2_y3']:.5f}")
print(f"    x₁: {v_opt['R2_x1']:.5f}  x₂: {v_opt['R2_x2']:.5f}  x₃: {v_opt['R2_x3']:.5f}")
print(f"    Y:  {v_opt['R2_sys']:.5f}  (ВВП-система)")
print(f"\n  Індекси обумовленості CI:")
print(f"    y₁: {v_opt['CI_y1']:.3f}  y₂: {v_opt['CI_y2']:.3f}  y₃: {v_opt['CI_y3']:.3f}")
print(f"    x₁: {v_opt['CI_x1']:.3f}  x₂: {v_opt['CI_x2']:.3f}  x₃: {v_opt['CI_x3']:.3f}")
print(f"    Y:  {v_opt['CI_sys']:.3f}")
crit_ok = all(
    ci < 35 for ci in [v_opt['CI_y1'], v_opt['CI_y2'], v_opt['CI_y3'],
                        v_opt['CI_x1'], v_opt['CI_x2'], v_opt['CI_x3'],
                        v_opt['CI_sys']]
)
print(f"\n  {'✓' if crit_ok else '✗'} Усі CI < 35: {crit_ok}")
r2_ok = all(
    r2 >= 0.90 for r2 in [v_opt['R2_y1'], v_opt['R2_y2'], v_opt['R2_y3'],
                            v_opt['R2_x1'], v_opt['R2_x2'], v_opt['R2_x3'],
                            v_opt['R2_sys']]
)
print(f"  {'✓' if r2_ok else '✗'} Усі R² ≥ 0.90: {r2_ok}")
print("=" * 70)
print("\nВиконання завершено. Збережено: solow_3sector_ukraine.png")
