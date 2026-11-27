import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import statsmodels.api as sm
import statsmodels.formula.api as smf


# 0. Параметры эксперимента

np.random.seed(42)

g = 9.81                 # м/с²
I_c_true = 0.02          # «истинный» момент инерции подвеса, кг·м²
sigma_T = 0.005          # СКО погрешности измерения периода, с

d_levels = [0.2, 0.4]    # м
m_levels = [0.5, 1.0]    # кг
n_repeats = 10           # повторов на каждую комбинацию


# 1. Модель

def period(d, m, I_c, g=9.81):
    return 2.0 * np.pi * np.sqrt((I_c + m * d ** 2) / (m * g * d))


def model_for_fit(xdata, I_c):
    """xdata: массив N×2, столбцы [d, m]."""
    d = xdata[:, 0]
    m = xdata[:, 1]
    return period(d, m, I_c)



# 2. Генерация «экспериментальных» данных (2²-план, 10 повторов)

rows = []
for m in m_levels:
    for d in d_levels:
        for k in range(n_repeats):
            T_true = period(d, m, I_c_true)
            T_meas = T_true + np.random.normal(0.0, sigma_T)
            rows.append({"m": m, "d": d, "run": k + 1,
                         "T_true": T_true, "T_meas": T_meas})

df = pd.DataFrame(rows)


# 3. Глобальная подгонка I_c по всем 40 точкам

xdata = df[["d", "m"]].to_numpy()
ydata = df["T_meas"].to_numpy()

popt, pcov = curve_fit(model_for_fit, xdata, ydata, p0=[0.01])
I_c_est = popt[0]
I_c_err = np.sqrt(np.diag(pcov))[0]

ci_low = I_c_est - 1.96 * I_c_err
ci_high = I_c_est + 1.96 * I_c_err
ci_half = 1.96 * I_c_err

y_pred = model_for_fit(xdata, I_c_est)
resid = ydata - y_pred
ss_res = np.sum(resid ** 2)
ss_tot = np.sum((ydata - ydata.mean()) ** 2)
r2 = 1.0 - ss_res / ss_tot
rel_err = abs(I_c_est - I_c_true) / I_c_true

print("=" * 62)
print("ГЛОБАЛЬНАЯ ПОДГОНКА (по всем 40 точкам)")
print("=" * 62)
print(f"I_c (истинное)       = {I_c_true:.5f} кг·м²")
print(f"I_c (оценка)         = {I_c_est:.5f} кг·м²")
print(f"Относительная ошибка = {rel_err * 100:.2f} %")
print(f"R^2                  = {r2:.5f}")
print(f"95%-й ДИ для I_c     = [{ci_low:.5f}; {ci_high:.5f}]")
print(f"Полуширина ДИ        = ±{ci_half:.5f} кг·м² "
      f"({ci_half / I_c_est * 100:.2f}% от оценки)")


# 4. Подгонка отдельно по каждой комбинации (описательная таблица)

per_combo = []
for m in m_levels:
    for d in d_levels:
        sub = df[(df["m"] == m) & (df["d"] == d)]
        xs = sub[["d", "m"]].to_numpy()
        ys = sub["T_meas"].to_numpy()
        popt_i, pcov_i = curve_fit(model_for_fit, xs, ys, p0=[0.01])
        I_i = popt_i[0]
        err_i = np.sqrt(np.diag(pcov_i))[0]
        pred_i = model_for_fit(xs, I_i)
        rss = float(np.sum((ys - pred_i) ** 2))
        per_combo.append({
            "m": m, "d": d,
            "I_c_hat": I_i, "I_c_std": err_i,
            "abs_err": abs(I_i - I_c_true),
            "rel_err": abs(I_i - I_c_true) / I_c_true,
            "RSS": rss,
        })

df_combo = pd.DataFrame(per_combo)

print("\n" + "=" * 62)
print("ПОДГОНКА ПО КОМБИНАЦИЯМ ФАКТОРОВ")
print("=" * 62)
print(df_combo.to_string(index=False))


# 5. ANOVA: влияние d и m на точность (по |остаткам| глобальной модели)

df["abs_resid"] = np.abs(resid)
df["d_cat"] = df["d"].astype(str)
df["m_cat"] = df["m"].astype(str)

model_aov = smf.ols("abs_resid ~ C(d_cat) * C(m_cat)", data=df).fit()
aov_table = sm.stats.anova_lm(model_aov, typ=2)

print("\n" + "=" * 62)
print("ANOVA: влияние d и m на |остатки| глобальной модели")
print("=" * 62)
print(aov_table)
print("\nПояснение: p > 0,05 для факторов означает, что модель")
print("адекватно описывает данные при всех уровнях d и m.")


# 6. Проверка гипотезы (3 количественных критерия)

print("\n" + "=" * 62)
print("ПРОВЕРКА ГИПОТЕЗЫ")
print("=" * 62)
crit_1 = r2 >= 0.99
crit_2 = rel_err <= 0.05
crit_3 = ci_half / I_c_est <= 0.05

print(f"Критерий 1: R^2 >= 0,99              -> {r2:.4f}  -> "
      f"{'OK' if crit_1 else 'FAIL'}")
print(f"Критерий 2: отн. ошибка <= 5%        -> {rel_err * 100:.2f}%  -> "
      f"{'OK' if crit_2 else 'FAIL'}")
print(f"Критерий 3: полуширина ДИ <= 5%      -> "
      f"{ci_half / I_c_est * 100:.2f}%  -> {'OK' if crit_3 else 'FAIL'}")
print(f"\nГипотеза подтверждена: {crit_1 and crit_2 and crit_3}")


# 7. Сохранение таблиц

df.to_csv("measurements.csv", index=False, encoding="utf-8")
df_combo.to_csv("per_combo_fit.csv", index=False, encoding="utf-8")
aov_table.to_csv("anova_residuals.csv", encoding="utf-8")
print("\nТаблицы сохранены: measurements.csv, per_combo_fit.csv, "
      "anova_residuals.csv")


# 8. Графики

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
colors = {0.5: "tab:blue", 1.0: "tab:red"}

# 8a. T(d): экспериментальные точки + модельные кривые
ax = axes[0, 0]
d_smooth = np.linspace(0.15, 0.45, 200)
for m in m_levels:
    sub = df[df["m"] == m]
    ax.scatter(sub["d"], sub["T_meas"], color=colors[m],
               alpha=0.55, label=f"m = {m} кг (эксп.)")
    ax.plot(d_smooth, period(d_smooth, m, I_c_est),
            color=colors[m], lw=2, label=f"m = {m} кг (модель)")
ax.set_xlabel("d, м")
ax.set_ylabel("T, с")
ax.set_title("Период колебаний T(d)")
ax.legend(fontsize=8)
ax.grid(True)

# 8b. T²(d): линеаризация
ax = axes[0, 1]
for m in m_levels:
    sub = df[df["m"] == m]
    ax.scatter(sub["d"], sub["T_meas"] ** 2, color=colors[m],
               alpha=0.6, label=f"m = {m} кг")
ax.set_xlabel("d, м")
ax.set_ylabel("T², с²")
ax.set_title("Линеаризация: T²(d)")
ax.legend(fontsize=8)
ax.grid(True)

# 8c. Остатки vs номер измерения
ax = axes[1, 0]
ax.scatter(np.arange(len(resid)), resid, s=22, alpha=0.75)
ax.axhline(0, color="k", lw=1)
ax.set_xlabel("№ измерения")
ax.set_ylabel("остаток, с")
ax.set_title("Остатки глобальной модели")
ax.grid(True)

# 8d. Гистограмма остатков
ax = axes[1, 1]
ax.hist(resid, bins=12, edgecolor="k", alpha=0.75)
ax.set_xlabel("остаток, с")
ax.set_ylabel("частота")
ax.set_title(f"Распределение остатков (СКО = {resid.std():.4f} с)")
ax.grid(True)

plt.tight_layout()
plt.savefig("results.png", dpi=150)
print("График сохранён: results.png")

plt.show()