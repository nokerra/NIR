"""Практическое занятие №7.

Тема: «Построение математической модели и численное решение
дифференциальных уравнений».

Вариант 13 (повышенный уровень): модель эпидемии SIR.
    S0 = 999, I0 = 1, R0 = 0, beta = 0.3, gamma = 0.1, N = 1000.

Реализованы:
  * векторный метод Эйлера для системы ОДУ;
  * метод Рунге-Кутты 4-го порядка (RK4);
  * эталонное решение scipy.integrate.solve_ivp (DOP853);
  * исследование влияния шага и оценка порядка точности;
  * анализ устойчивости (линеаризация, границы устойчивости, потеря
    положительности при больших шагах);
  * графики сохраняются в папку img/ рядом со скриптом.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # без открытия интерактивного окна
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# 0. Параметры модели и настройки
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "img"
IMG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

N = 1000.0          # численность населения
BETA = 0.3          # скорость заражения
GAMMA = 0.1         # скорость выздоровления
T0 = 0.0            # начальное время
T_END = 120.0       # конец интервала интегрирования
Y0 = np.array([999.0, 1.0, 0.0])  # S0, I0, R0
H_BASE = 1.0        # базовый шаг (в методичке для варианта 13 не задан)

# Шаги для исследования сходимости
EULER_STEPS = [4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]
RK4_STEPS = [4.0, 2.0, 1.0, 0.5, 0.25, 0.125]

# Большие шаги для анализа устойчивости / потери положительности
EULER_STABILITY_STEPS = [1.0, 2.0, 4.0, 6.0, 8.0, 9.0, 10.0,
                         12.0, 15.0, 20.0, 25.0, 30.0, 40.0]
RK4_STABILITY_STEPS = [1.0, 2.0, 4.0, 8.0, 10.0, 12.0, 15.0, 20.0,
                       25.0, 30.0, 32.0, 35.0, 40.0, 50.0]


# ---------------------------------------------------------------------------
# 1. Математическая модель
# ---------------------------------------------------------------------------

def sir_rhs(t, y):
    """Правая часть системы SIR: dy/dt = f(t, y).

    dS/dt = -beta * S * I / N
    dI/dt =  beta * S * I / N - gamma * I
    dR/dt =  gamma * I
    """
    S, I, R = y
    infection = BETA * S * I / N
    return np.array([-infection, infection - GAMMA * I, GAMMA * I])


def jacobian_sir(y):
    """Матрица Якоби системы по переменным (S, I)."""
    S, I = y[0], y[1]
    return np.array([
        [-BETA * I / N, -BETA * S / N],
        [BETA * I / N, BETA * S / N - GAMMA],
    ])


# ---------------------------------------------------------------------------
# 2. Численные методы (векторная версия для системы ОДУ)
# ---------------------------------------------------------------------------

def euler(f, y0, t0, t_end, h):
    """Явный метод Эйлера для системы ОДУ dy/dt = f(t, y).

    Возвращает массивы t (n+1,) и y (n+1, m), где m - размерность системы.
    """
    n_steps = int(round((t_end - t0) / h))
    t = np.linspace(t0, t_end, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0
    for i in range(n_steps):
        y[i + 1] = y[i] + h * f(t[i], y[i])
    return t, y


def rk4(f, y0, t0, t_end, h):
    """Классический метод Рунге-Кутты 4-го порядка для системы ОДУ."""
    n_steps = int(round((t_end - t0) / h))
    t = np.linspace(t0, t_end, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0
    for i in range(n_steps):
        ti, yi = t[i], y[i]
        k1 = f(ti, yi)
        k2 = f(ti + h / 2, yi + h * k1 / 2)
        k3 = f(ti + h / 2, yi + h * k2 / 2)
        k4 = f(ti + h, yi + h * k3)
        y[i + 1] = yi + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return t, y


# ---------------------------------------------------------------------------
# 3. Эталонное решение (численное, повышенной точности)
# ---------------------------------------------------------------------------

def build_reference():
    """Эталон: DOP853, rtol=1e-12, atol=1e-14, плотный выход."""
    sol = solve_ivp(
        sir_rhs, [T0, T_END], Y0,
        method="DOP853", rtol=1e-12, atol=1e-14,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Эталонное решение не получено: {sol.message}")
    return sol


def component_errors(t, y, reference):
    """Максимальная по времени абсолютная ошибка для каждой компоненты (S, I, R)."""
    ref = reference(t).T
    return np.max(np.abs(y - ref), axis=0)


def rk4_amplification(z):
    """Полином устойчивости RK4: R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24."""
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24


def euler_stability_limit(lam):
    """Граница устойчивости явного Эйлера для собственного значения lam.

    Для Re(lam) < 0 условие |1 + h*lam| <= 1:
      * вещественное lam: h <= 2 / |Re(lam)|;
      * комплексное lam = a + i*b: h <= -2*a / (a^2 + b^2).
    Для Re(lam) >= 0 возвращается бесконечность (мода физически растёт).
    """
    a, b = lam.real, lam.imag
    if a >= 0:
        return np.inf
    if abs(b) < 1e-12:
        return 2.0 / abs(a)
    return -2.0 * a / (a * a + b * b)


def rk4_stability_limit(lam, h_max=100.0, dh=0.05):
    """Первая граница h, где |R(h*lam)| = 1 для Re(lam) < 0."""
    if lam.real >= 0:
        return np.inf
    h_prev = 0.0
    h = dh
    while h <= h_max:
        if abs(rk4_amplification(h * lam)) > 1.0:
            lo, hi = h_prev, h
            for _ in range(60):
                mid = (lo + hi) / 2
                if abs(rk4_amplification(mid * lam)) <= 1.0:
                    lo = mid
                else:
                    hi = mid
            return lo
        h_prev, h = h, h + dh
    return np.inf


# ---------------------------------------------------------------------------
# 4. Основные расчёты
# ---------------------------------------------------------------------------

def main():
    np.set_printoptions(precision=6, suppress=True)
    ref_sol = build_reference()
    reference = lambda tt: ref_sol.sol(tt)  # noqa: E731

    print("=" * 72)
    print("ПРАКТИЧЕСКОЕ ЗАНЯТИЕ №7. ВАРИАНТ 13 (ПОВЫШЕННЫЙ) - МОДЕЛЬ SIR")
    print("=" * 72)
    print(f"Параметры: N={N:.0f}, beta={BETA}, gamma={GAMMA}, "
          f"y0={Y0.tolist()}, t in [{T0}; {T_END}], базовый h={H_BASE}")
    print(f"Эталон: solve_ivp(DOP853), nfev={ref_sol.nfev}, "
          f"rtol=1e-12, atol=1e-14")

    # --- 4.1. Физические характеристики модели ---
    R0_basic = BETA / GAMMA
    S_herd = GAMMA * N / BETA
    eig0 = np.linalg.eigvals(jacobian_sir(Y0))
    print("\n--- Физические характеристики ---")
    print(f"Базовая репродукция R0 = beta/gamma = {R0_basic:.4f}")
    print(f"Порог коллективного иммунитета S* = gamma*N/beta = {S_herd:.3f}")
    print(f"Собственные значения Якоби в t=0: {eig0}")
    print(f"Начальная скорость роста I: dI/dt(0) = "
          f"{BETA * Y0[0] * Y0[1] / N - GAMMA * Y0[1]:.4f} чел./ед. времени")

    # Неявное соотношение для конечного размера эпидемии:
    # S_inf = S0 * exp(-R0 * (N - S_inf - R0_init) / N)
    def final_size_eq(S_inf):
        return S_inf - Y0[0] * np.exp(-R0_basic * (N - S_inf - Y0[2]) / N)

    S_inf_theory = brentq(final_size_eq, 1e-6, Y0[0])
    print(f"Теоретический конечный размер S_inf (неявное уравнение): "
          f"{S_inf_theory:.4f}")

    # --- 4.2. Эталонная траектория ---
    tt_dense = np.linspace(T0, T_END, 12001)
    ref_dense = reference(tt_dense)
    peak_idx = int(np.argmax(ref_dense[1]))
    print("\n--- Эталонное решение ---")
    print(f"Пик I: I_max = {ref_dense[1, peak_idx]:.4f} при t = "
          f"{tt_dense[peak_idx]:.2f} (S в пике = {ref_dense[0, peak_idx]:.2f})")
    print(f"Конец t={T_END}: S={ref_dense[0, -1]:.4f}, "
          f"I={ref_dense[1, -1]:.4f}, R={ref_dense[2, -1]:.4f}")
    print(f"Макс. отклонение S+I+R от N на сетке: "
          f"{np.max(np.abs(ref_dense.sum(axis=0) - N)):.3e}")

    # --- 4.3. Базовое решение h=1: Эйлер и RK4 ---
    t_e, y_e = euler(sir_rhs, Y0, T0, T_END, H_BASE)
    t_r, y_r = rk4(sir_rhs, Y0, T0, T_END, H_BASE)
    err_e_comp = component_errors(t_e, y_e, reference)
    err_r_comp = component_errors(t_r, y_r, reference)
    err_e = float(np.max(err_e_comp))
    err_r = float(np.max(err_r_comp))
    peak_e_idx = int(np.argmax(y_e[:, 1]))
    peak_r_idx = int(np.argmax(y_r[:, 1]))
    sum_err_e = float(np.max(np.abs(y_e.sum(axis=1) - N)))
    sum_err_r = float(np.max(np.abs(y_r.sum(axis=1) - N)))

    print("\n--- Сравнение при базовом шаге h = 1.0 ---")
    print(f"Эйлер: макс. ошибка {err_e:.6f} чел.; "
          f"по компонентам (S,I,R) = {err_e_comp}")
    print(f"  S({T_END})={y_e[-1, 0]:.4f}, I({T_END})={y_e[-1, 1]:.4f}, "
          f"R({T_END})={y_e[-1, 2]:.4f}")
    print(f"  пик I = {y_e[peak_e_idx, 1]:.4f} при t = {t_e[peak_e_idx]:.1f}; "
          f"нарушение S+I+R = {sum_err_e:.3e}")
    print(f"RK4:   макс. ошибка {err_r:.6f} чел.; "
          f"по компонентам (S,I,R) = {err_r_comp}")
    print(f"  S({T_END})={y_r[-1, 0]:.4f}, I({T_END})={y_r[-1, 1]:.4f}, "
          f"R({T_END})={y_r[-1, 2]:.4f}")
    print(f"  пик I = {y_r[peak_r_idx, 1]:.4f} при t = {t_r[peak_r_idx]:.1f}; "
          f"нарушение S+I+R = {sum_err_r:.3e}")

    # --- 4.4. Исследование влияния шага ---
    print("\n--- Исследование шага: метод Эйлера ---")
    euler_rows = []
    prev = None
    for h in EULER_STEPS:
        t, y = euler(sir_rhs, Y0, T0, T_END, h)
        e_max = float(np.max(np.abs(y - reference(t).T)))
        e_end = float(abs(y[-1, 1] - reference(np.array([T_END]))[1, 0]))
        order = np.nan if prev is None else np.log(prev[1] / e_max) / np.log(prev[0] / h)
        euler_rows.append({"h": h, "n_steps": len(t) - 1,
                           "max_error": e_max, "err_I_end": e_end,
                           "order": order})
        prev = (h, e_max)

    print(f"{'h':>8} {'шагов':>8} {'max err':>14} {'|dI(T)|':>14} {'p':>8}")
    for row in euler_rows:
        print(f"{row['h']:>8g} {row['n_steps']:>8d} "
              f"{row['max_error']:>14.6f} {row['err_I_end']:>14.6f} "
              f"{row['order']:>8.3f}")

    # Наклон МНК на асимптотическом участке h <= 1
    fit_e = [r for r in euler_rows if r["h"] <= 1.0]
    slope_e = np.polyfit(np.log([r["h"] for r in fit_e]),
                         np.log([r["max_error"] for r in fit_e]), 1)[0]
    print(f"Эмпирический порядок точности Эйлера (наклон log-log, h<=1): "
          f"p = {slope_e:.3f}")

    print("\n--- Исследование шага: метод RK4 ---")
    rk4_rows = []
    prev = None
    for h in RK4_STEPS:
        t, y = rk4(sir_rhs, Y0, T0, T_END, h)
        e_max = float(np.max(np.abs(y - reference(t).T)))
        e_end = float(abs(y[-1, 1] - reference(np.array([T_END]))[1, 0]))
        order = np.nan if prev is None else np.log(prev[1] / e_max) / np.log(prev[0] / h)
        rk4_rows.append({"h": h, "n_steps": len(t) - 1,
                         "max_error": e_max, "err_I_end": e_end,
                         "order": order})
        prev = (h, e_max)

    print(f"{'h':>8} {'шагов':>8} {'max err':>14} {'|dI(T)|':>14} {'p':>8}")
    for row in rk4_rows:
        print(f"{row['h']:>8g} {row['n_steps']:>8d} "
              f"{row['max_error']:>14.6e} {row['err_I_end']:>14.6e} "
              f"{row['order']:>8.3f}")

    fit_r = [r for r in rk4_rows if r["h"] <= 1.0]
    slope_r = np.polyfit(np.log([r["h"] for r in fit_r]),
                         np.log([r["max_error"] for r in fit_r]), 1)[0]
    print(f"Эмпирический порядок точности RK4 (наклон log-log, h<=1): "
          f"p = {slope_r:.3f}")

    # --- 4.5. Анализ устойчивости ---
    print("\n--- Анализ устойчивости: собственные значения Якоби ---")
    tt_eig = np.linspace(T0, T_END, 2401)
    ref_eig = reference(tt_eig)
    eigs = np.zeros((len(tt_eig), 2), dtype=complex)
    he_lim = np.full(len(tt_eig), np.inf)
    hr_lim = np.full(len(tt_eig), np.inf)
    for k in range(len(tt_eig)):
        vals = np.linalg.eigvals(jacobian_sir(ref_eig[:, k]))
        eigs[k] = vals
        he_lim[k] = min(euler_stability_limit(v) for v in vals)
        hr_lim[k] = min(rk4_stability_limit(v) for v in vals)

    # Информативные минимумы: моды с заметным затуханием Re < -0.02
    he_meaningful = [(he_lim[k], tt_eig[k]) for k in range(len(tt_eig))
                     if any(v.real < -0.02 for v in eigs[k])]
    hr_meaningful = [(hr_lim[k], tt_eig[k]) for k in range(len(tt_eig))
                     if any(v.real < -0.02 and np.isfinite(hr_lim[k])
                            for v in eigs[k])]
    he_min, he_t = min(he_meaningful)
    hr_min, hr_t = min(hr_meaningful)
    print(f"Мин. локальная граница Эйлера (Re<-0.02): h <= {he_min:.3f} "
          f"(при t={he_t:.2f})")
    print(f"Мин. локальная граница RK4 (Re<-0.02):    h <= {hr_min:.3f} "
          f"(при t={hr_t:.2f})")
    for tv in [0.0, 10.0, 20.0, 30.0, 38.34, 40.0, 60.0, 80.0, 100.0]:
        vals = np.linalg.eigvals(jacobian_sir(reference(np.array([tv]))[:, 0]))
        print(f"t={tv:6.2f}: eig = {vals}")

    print("\n--- Устойчивость при больших шагах: Эйлер ---")
    euler_stab = []
    for h in EULER_STABILITY_STEPS:
        t, y = euler(sir_rhs, Y0, T0, T_END, h)
        e_max = float(np.max(np.abs(y - reference(t).T)))
        row = {"h": h, "max_error": e_max,
               "minS": float(y[:, 0].min()), "minI": float(y[:, 1].min()),
               "minR": float(y[:, 2].min()),
               "final": y[-1].copy(), "positive": bool(np.min(y) >= -1e-9)}
        euler_stab.append(row)
        print(f"h={h:>5g}: err={e_max:>12.4g}, minS={row['minS']:>10.3f}, "
              f"minI={row['minI']:>10.3f}, positive={row['positive']}")

    print("\n--- Устойчивость при больших шагах: RK4 ---")
    rk4_stab = []
    for h in RK4_STABILITY_STEPS:
        t, y = rk4(sir_rhs, Y0, T0, T_END, h)
        e_max = float(np.max(np.abs(y - reference(t).T)))
        row = {"h": h, "max_error": e_max,
               "minS": float(y[:, 0].min()), "minI": float(y[:, 1].min()),
               "minR": float(y[:, 2].min()),
               "final": y[-1].copy(), "positive": bool(np.min(y) >= -1e-9)}
        rk4_stab.append(row)
        print(f"h={h:>5g}: err={e_max:>12.4g}, minS={row['minS']:>10.3f}, "
              f"minI={row['minI']:>10.3f}, positive={row['positive']}")

    euler_pos_fail = next((r["h"] for r in euler_stab if not r["positive"]), None)
    rk4_pos_fail = next((r["h"] for r in rk4_stab if not r["positive"]), None)
    print(f"\nПервая потеря положительности: Эйлер h={euler_pos_fail}, "
          f"RK4 h={rk4_pos_fail}")

    # -----------------------------------------------------------------------
    # 5. Визуализация
    # -----------------------------------------------------------------------
    t_plot = np.linspace(T0, T_END, 1200)
    y_plot = reference(t_plot)

    # --- Рис. 1. Динамика S, I, R: эталон, Эйлер, RK4 (h=1) ---
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    names = ["S(t) - восприимчивые", "I(t) - инфицированные",
             "R(t) - выбывшие"]
    colors = ["tab:blue", "tab:red", "tab:green"]
    for j, ax in enumerate(axes):
        ax.plot(t_plot, y_plot[j], color="black", lw=2.2,
                label="Эталон (DOP853)")
        ax.plot(t_e, y_e[:, j], "--", color=colors[j], lw=1.3,
                marker="o", markersize=3, markevery=6,
                label=f"Эйлер, h={H_BASE:g}")
        ax.plot(t_r, y_r[:, j], ":", color="tab:purple", lw=2.0,
                label=f"RK4, h={H_BASE:g}")
        ax.set_ylabel("Число людей")
        ax.set_title(names[j])
        ax.legend(loc="best", fontsize=9)
    axes[-1].set_xlabel("Время t")
    fig.suptitle("Модель SIR (вариант 13): численное и эталонное решения",
                 y=0.995)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "sir_dynamics.png", dpi=150)
    plt.close(fig)

    # --- Рис. 2. Погрешность во времени при h=1 ---
    err_e_t = np.abs(y_e - reference(t_e).T)
    err_r_t = np.abs(y_r - reference(t_r).T)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for j, name in enumerate(["S", "I", "R"]):
        axes[0].semilogy(t_e, np.maximum(err_e_t[:, j], 1e-16),
                         lw=1.5, label=f"|d{name}|")
        axes[1].semilogy(t_r, np.maximum(err_r_t[:, j], 1e-16),
                         lw=1.5, label=f"|d{name}|")
    axes[0].set_title(f"Погрешность метода Эйлера (h={H_BASE:g})")
    axes[1].set_title(f"Погрешность метода RK4 (h={H_BASE:g})")
    for ax in axes:
        ax.set_ylabel("Абсолютная ошибка, чел.")
        ax.legend(loc="best", ncol=3)
    axes[1].set_xlabel("Время t")
    fig.tight_layout()
    fig.savefig(IMG_DIR / "error_time.png", dpi=150)
    plt.close(fig)

    # --- Рис. 3. Сходимость: ошибка от шага (log-log) ---
    fig, ax = plt.subplots(figsize=(9, 6))
    h_e = np.array([r["h"] for r in euler_rows])
    e_e = np.array([r["max_error"] for r in euler_rows])
    h_r = np.array([r["h"] for r in rk4_rows])
    e_r = np.array([r["max_error"] for r in rk4_rows])
    ax.loglog(h_e, e_e, "o-", lw=2, label=f"Эйлер (наклон {slope_e:.2f})")
    ax.loglog(h_r, e_r, "s-", lw=2, label=f"RK4 (наклон {slope_r:.2f})")
    # Опорные линии порядков
    href_e = np.array([0.03125, 1.0])
    ax.loglog(href_e, e_e[np.argmin(h_e)] * (href_e / href_e[0]) ** 1 * 2.2,
              "k--", lw=1, alpha=0.6, label="Опорная линия p=1")
    href_r = np.array([0.125, 1.0])
    ax.loglog(href_r, e_r[np.argmin(h_r)] * (href_r / href_r[0]) ** 4 * 0.7,
              "k:", lw=1.2, alpha=0.8, label="Опорная линия p=4")
    ax.set_xlabel("Шаг интегрирования h")
    ax.set_ylabel("Максимальная абсолютная ошибка, чел.")
    ax.set_title("Зависимость погрешности от шага (лог-лог)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG_DIR / "step_convergence.png", dpi=150)
    plt.close(fig)

    # --- Рис. 4. Устойчивость: ошибка и положительность при больших h ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    hs_e_s = np.array([r["h"] for r in euler_stab])
    es_e_s = np.array([r["max_error"] for r in euler_stab])
    hs_r_s = np.array([r["h"] for r in rk4_stab])
    es_r_s = np.array([r["max_error"] for r in rk4_stab])
    axes[0].loglog(hs_e_s, es_e_s, "o-", label="Эйлер")
    axes[0].loglog(hs_r_s, es_r_s, "s-", label="RK4")
    if euler_pos_fail is not None:
        axes[0].axvline(euler_pos_fail, color="tab:red", ls="--",
                        label=f"Эйлер: отрицат. при h>={euler_pos_fail:g}")
    if rk4_pos_fail is not None:
        axes[0].axvline(rk4_pos_fail, color="tab:purple", ls=":",
                        label=f"RK4: отрицат. при h>={rk4_pos_fail:g}")
    axes[0].set_xlabel("Шаг h")
    axes[0].set_ylabel("Макс. ошибка, чел.")
    axes[0].set_title("Ошибка при больших шагах")
    axes[0].legend(fontsize=8)

    axes[1].plot(hs_e_s, [r["minS"] for r in euler_stab], "o-",
                 label="min S(t)")
    axes[1].plot(hs_e_s, [r["minI"] for r in euler_stab], "s-",
                 label="min I(t)")
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_xlabel("Шаг h")
    axes[1].set_ylabel("Минимальное значение (symlog)")
    axes[1].set_title("Эйлер: потеря положительности")
    axes[1].set_yscale("symlog", linthresh=1.0)
    axes[1].legend()

    axes[2].plot(hs_r_s, [r["minS"] for r in rk4_stab], "o-",
                 label="min S(t)")
    axes[2].plot(hs_r_s, [r["minI"] for r in rk4_stab], "s-",
                 label="min I(t)")
    axes[2].axhline(0, color="k", lw=1)
    axes[2].set_yscale("symlog", linthresh=1.0)
    axes[2].set_xlabel("Шаг h")
    axes[2].set_ylabel("Минимальное значение")
    axes[2].set_title("RK4: потеря положительности")
    axes[2].legend()
    fig.suptitle("Анализ устойчивости при больших шагах интегрирования")
    fig.tight_layout()
    fig.savefig(IMG_DIR / "stability_analysis.png", dpi=150)
    plt.close(fig)

    # --- Рис. 5. Собственные значения Якоби вдоль эталонной траектории ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(tt_eig, eigs[:, 0].real, label="Re(lambda_1)",
            color="tab:blue")
    ax.plot(tt_eig, eigs[:, 1].real, "--", label="Re(lambda_2)",
            color="tab:cyan")
    ax.plot(tt_eig, eigs[:, 0].imag, label="Im(lambda_1)",
            color="tab:red", alpha=0.8)
    ax.axhline(0, color="k", lw=1)
    ax.axvline(tt_dense[peak_idx], color="gray", ls="--",
               label=f"Пик I (t={tt_dense[peak_idx]:.1f})")
    ax.set_xlabel("Время t")
    ax.set_ylabel("Собственные значения")
    ax.set_title("Собственные значения матрицы Якоби вдоль решения SIR")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "eigenvalues.png", dpi=150)
    plt.close(fig)

    # --- Рис. 6. Фазовый портрет I(S) ---
    t_ph4, y_ph4 = euler(sir_rhs, Y0, T0, T_END, 4.0)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(y_plot[0], y_plot[1], "k-", lw=2.2, label="Эталон")
    ax.plot(y_e[:, 0], y_e[:, 1], "--", lw=1.5,
            label=f"Эйлер, h={H_BASE:g}")
    ax.plot(y_ph4[:, 0], y_ph4[:, 1], ":", lw=1.8,
            label="Эйлер, h=4")
    ax.plot(y_r[:, 0], y_r[:, 1], "-.", lw=1.5, alpha=0.8,
            label=f"RK4, h={H_BASE:g}")
    ax.plot(Y0[0], Y0[1], "ko", ms=5)
    ax.annotate("старт (999; 1)", xy=(Y0[0], Y0[1]), xytext=(830, 80),
                arrowprops=dict(arrowstyle="->"))
    ax.plot(ref_dense[0, peak_idx], ref_dense[1, peak_idx], "r*", ms=12,
            label=f"пик: S={ref_dense[0, peak_idx]:.1f}, "
                  f"I={ref_dense[1, peak_idx]:.1f}")
    ax.set_xlabel("S - восприимчивые")
    ax.set_ylabel("I - инфицированные")
    ax.set_title("Фазовый портрет SIR: I(S)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "phase_portrait.png", dpi=150)
    plt.close(fig)

    print("\nГрафики сохранены в папку:", IMG_DIR)
    for name in ["sir_dynamics.png", "error_time.png", "step_convergence.png",
                 "stability_analysis.png", "eigenvalues.png",
                 "phase_portrait.png"]:
        print("  -", name)

    # Краткие автоматические выводы в консоль
    print("\n--- КРАТКИЕ ВЫВОДЫ ---")
    print(f"1. При h={H_BASE:g} метод Эйлера даёт макс. ошибку {err_e:.4f} чел. "
          f"({err_e / N * 100:.2f}% от N), RK4 - {err_r:.6f} чел.")
    print(f"2. Эмпирический порядок: Эйлер p={slope_e:.3f} (теория 1), "
          f"RK4 p={slope_r:.3f} (теория 4).")
    print(f"3. Потеря положительности: Эйлер при h>={euler_pos_fail}, "
          f"RK4 при h>={rk4_pos_fail}.")
    print(f"4. Локальная линейная граница (Re<-0.02): Эйлер h<={he_min:.3f}, "
          f"RK4 h<={hr_min:.3f}.")


if __name__ == "__main__":
    main()
