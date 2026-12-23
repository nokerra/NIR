"""Практическое занятие №8.

Тема: «Аппроксимация экспериментальных данных методом наименьших
квадратов (МНК)».

Вариант 13 (повышенный уровень): «Зависимость ошибки от шага
интегрирования» (x = шаг h, y = ошибка), дополнительное задание —
подобрать степень (порядок метода).

Данные генерируются из модели SIR лабораторной работы №7:
для явного метода Эйлера и метода Рунге-Кутты 4-го порядка (RK4)
вычисляется максимальная абсолютная ошибка относительно эталона DOP853
при различных шагах h и сохраняется в data/error_step_data.csv.

Реализованы:
  * линейная регрессия (np.polyfit, np.linalg.lstsq и scikit-learn);
  * полиномиальная регрессия степеней 1..6;
  * метрики MSE, RMSE, MAE, R^2, AIC, BIC;
  * LOOCV и 5-кратная кросс-валидация для выбора степени;
  * линеаризация степенной (log-log) и экспоненциальной (ln y от x)
    зависимостей;
  * анализ переобучения и прогноз для нового шага h = 0.02;
  * графики сохраняются в папку img/ рядом со скриптом.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # без открытия интерактивного окна
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# ---------------------------------------------------------------------------
# 0. Пути и настройки
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "img"
DATA_DIR = BASE_DIR / "data"
IMG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = DATA_DIR / "error_step_data.csv"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

# Параметры SIR из лабораторной работы №7 (вариант 13)
N = 1000.0
BETA = 0.3
GAMMA = 0.1
T0 = 0.0
T_END = 120.0
Y0 = np.array([999.0, 1.0, 0.0])

# Шаги, для которых считаются ошибки
EULER_STEPS = [
    1.0, 0.75, 0.5, 0.375, 0.25, 0.1875, 0.125,
    0.09375, 0.0625, 0.046875, 0.03125, 0.0234375,
    0.015625, 0.01,
]
# Для RK4 нижний предел 0.03125: при меньшем шаге ошибка RK4 становится
# сравнимой с погрешностью эталона DOP853, используемого для её оценки.
RK4_STEPS = [
    1.0, 0.75, 0.5, 0.375, 0.25, 0.1875, 0.125,
    0.09375, 0.0625, 0.046875, 0.03125,
]

H_NEW = 0.02       # новый шаг для прогноза (не входит в обучающую выборку)
MAX_DEGREE = 6     # степени полиномов 1..6
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1. Генерация данных (модель SIR из работы №7)
# ---------------------------------------------------------------------------

def sir_rhs(t, y):
    """Правая часть системы SIR: dy/dt = f(t, y)."""
    S, I, R = y
    infection = BETA * S * I / N
    return np.array([-infection, infection - GAMMA * I, GAMMA * I])


def euler(f, y0, t0, t_end, h):
    """Явный метод Эйлера для системы ОДУ."""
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


def build_reference():
    """Эталонное решение: DOP853, rtol=1e-13, atol=1e-15.

    Допуски немного строже, чем в работе №7, чтобы надёжно измерять
    малые ошибки RK4 (до ~10^-8 чел.) без влияния погрешности эталона.
    """
    sol = solve_ivp(
        sir_rhs, [T0, T_END], Y0,
        method="DOP853", rtol=1e-13, atol=1e-15,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Эталонное решение не получено: {sol.message}")
    return sol


def step_error(method_func, h, reference):
    """Максимальная по времени и компонентам абсолютная ошибка решения."""
    t, y = method_func(sir_rhs, Y0, T0, T_END, h)
    ref = reference.sol(t).T
    return float(np.max(np.abs(y - ref)))


def generate_dataset():
    """Сгенерировать данные «ошибка от шага» и сохранить их в CSV."""
    reference = build_reference()
    rows = []
    for h in EULER_STEPS:
        rows.append(("Euler", h, step_error(euler, h, reference)))
    for h in RK4_STEPS:
        rows.append(("RK4", h, step_error(rk4, h, reference)))

    with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "h", "error"])
        for method, h, err in rows:
            writer.writerow([method, f"{h:.10g}", f"{err:.12g}"])

    return rows


def load_dataset():
    """Загрузить данные из CSV в словарь {метод: (h, error)}."""
    data = {"Euler": ([], []), "RK4": ([], [])}
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            hs, errs = data[row["method"]]
            hs.append(float(row["h"]))
            errs.append(float(row["error"]))
    return {
        method: (np.asarray(hs, dtype=float), np.asarray(errs, dtype=float))
        for method, (hs, errs) in data.items()
    }


# ---------------------------------------------------------------------------
# 2. Регрессия и метрики
# ---------------------------------------------------------------------------

def fit_linear_numpy(x, y):
    """Линейная регрессия y = a*x + b двумя способами NumPy."""
    a_poly, b_poly = np.polyfit(x, y, 1)
    A = np.vstack([x, np.ones(len(x))]).T
    a_lstsq, b_lstsq = np.linalg.lstsq(A, y, rcond=None)[0]
    return (float(a_poly), float(b_poly)), (float(a_lstsq), float(b_lstsq))


def make_poly_model(degree):
    """Полиномиальная регрессия степени degree (sklearn)."""
    return make_pipeline(
        PolynomialFeatures(degree, include_bias=False),
        LinearRegression(),
    )


def regression_metrics(y_true, y_pred):
    """MSE, RMSE, MAE, R^2."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def information_criteria(y_true, y_pred, n_params):
    """AIC и BIC для гауссовой модели ошибки (с точностью до константы)."""
    n = len(y_true)
    rss = float(np.sum((y_true - y_pred) ** 2))
    aic = n * np.log(rss / n) + 2 * n_params
    bic = n * np.log(rss / n) + n_params * np.log(n)
    return float(aic), float(bic)


def analyze_degrees(x, y, max_degree=MAX_DEGREE):
    """Исследовать полиномы степеней 1..max_degree с CV и AIC/BIC."""
    rows = []
    loo = LeaveOneOut()
    kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for degree in range(1, max_degree + 1):
        model = make_poly_model(degree)
        model.fit(x.reshape(-1, 1), y)
        y_pred = model.predict(x.reshape(-1, 1))
        metrics = regression_metrics(y, y_pred)
        aic, bic = information_criteria(y, y_pred, degree + 1)

        loo_pred = cross_val_predict(
            model, x.reshape(-1, 1), y, cv=loo
        )
        loo_metrics = regression_metrics(y, loo_pred)

        cv5_pred = cross_val_predict(
            model, x.reshape(-1, 1), y, cv=kfold
        )
        cv5_metrics = regression_metrics(y, cv5_pred)

        coef = model.named_steps["linearregression"].coef_
        intercept = float(model.named_steps["linearregression"].intercept_)

        rows.append({
            "degree": degree,
            "model": model,
            "MSE": metrics["MSE"],
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "R2": metrics["R2"],
            "AIC": aic,
            "BIC": bic,
            "LOOCV_MSE": loo_metrics["MSE"],
            "LOOCV_RMSE": loo_metrics["RMSE"],
            "LOOCV_R2": loo_metrics["R2"],
            "CV5_MSE": cv5_metrics["MSE"],
            "CV5_RMSE": cv5_metrics["RMSE"],
            "CV5_R2": cv5_metrics["R2"],
            "coef_l1": float(np.sum(np.abs(coef))),
            "intercept": intercept,
            "coef": coef,
        })
    return rows


def analyze_linearization(x, y):
    """Линеаризация степенной и экспоненциальной зависимостей."""
    log_x = np.log(x)
    log_y = np.log(y)

    # Степенная зависимость: y = C * x^p  =>  ln y = ln C + p * ln x
    p_power, ln_c = np.polyfit(log_x, log_y, 1)
    log_pred_power = ln_c + p_power * log_x
    power_pred = np.exp(log_pred_power)

    # Экспоненциальная зависимость: y = A * exp(b*x) => ln y = ln A + b*x
    b_exp, ln_a = np.polyfit(x, log_y, 1)
    log_pred_exp = ln_a + b_exp * x
    exp_pred = np.exp(log_pred_exp)

    return {
        "p": float(p_power),
        "lnC": float(ln_c),
        "C": float(np.exp(ln_c)),
        "power_pred": power_pred,
        "power_metrics": regression_metrics(y, power_pred),
        "power_log_R2": float(r2_score(log_y, log_pred_power)),
        "power_log_MSE": float(mean_squared_error(log_y, log_pred_power)),
        "power_log_MAE": float(mean_absolute_error(log_y, log_pred_power)),
        "a_exp": float(np.exp(ln_a)),
        "b_exp": float(b_exp),
        "exp_pred": exp_pred,
        "exp_metrics": regression_metrics(y, exp_pred),
        "exp_log_R2": float(r2_score(log_y, log_pred_exp)),
        "exp_log_MSE": float(mean_squared_error(log_y, log_pred_exp)),
        "exp_log_MAE": float(mean_absolute_error(log_y, log_pred_exp)),
    }


# ---------------------------------------------------------------------------
# 3. Графики
# ---------------------------------------------------------------------------

def plot_linear_quadratic(x, y, lin_model, quad_model, lin_params, quad_params,
                          h_new, y_new_actual, lin_new, quad_new):
    """График исходных точек, линейной и квадратичной регрессии."""
    a, b = lin_params
    q2, q1, q0 = quad_params

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    h_full = np.linspace(x.min(), x.max(), 400)
    y_lin = a * h_full + b
    y_quad = q2 * h_full**2 + q1 * h_full + q0

    for ax in axes:
        ax.scatter(x, y, s=45, color="#1f77b4", zorder=4,
                   label="Данные (метод Эйлера)")
        ax.plot(h_full, y_lin, "-", lw=2.2, color="#d62728",
                label=f"Линейная: e = {a:.4f}·h + {b:.4f}")
        ax.plot(h_full, y_quad, "--", lw=2.2, color="#2ca02c",
                label=(f"Квадратичная: e = {q2:.4f}·h² "
                       f"+ {q1:.4f}·h + {q0:.5f}"))
        ax.scatter([h_new], [y_new_actual], marker="*", s=180,
                   color="gold", edgecolor="k", zorder=6,
                   label=f"Факт при h={h_new}: {y_new_actual:.4f}")
        ax.axvline(h_new, color="gray", ls=":", lw=1.2)

    axes[0].set_xlim(0.0, 1.03)
    axes[0].set_ylim(0.0, 102.0)
    axes[0].set_title("Весь диапазон h")
    axes[0].set_xlabel("Шаг h")
    axes[0].set_ylabel("Максимальная ошибка, чел.")

    axes[1].set_xlim(0.0, 0.13)
    axes[1].set_ylim(0.0, 13.0)
    axes[1].set_title("Увеличение: малые шаги")
    axes[1].set_xlabel("Шаг h")
    axes[1].set_ylabel("Максимальная ошибка, чел.")

    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].legend(fontsize=8, loc="upper left")

    fig.suptitle("Линейная и квадратичная аппроксимация ошибки метода Эйлера", y=0.99)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "linear_quadratic_euler.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_degrees(rows):
    """MSE и R^2 от степени полинома (обучение и кросс-валидация)."""
    deg = np.array([r["degree"] for r in rows])
    train_mse = np.array([r["MSE"] for r in rows])
    loo_mse = np.array([r["LOOCV_MSE"] for r in rows])
    cv5_mse = np.array([r["CV5_MSE"] for r in rows])
    train_r2 = np.array([r["R2"] for r in rows])
    loo_r2 = np.array([r["LOOCV_R2"] for r in rows])
    cv5_r2 = np.array([r["CV5_R2"] for r in rows])

    best_loo = int(deg[np.argmin(loo_mse)])
    best_cv5 = int(deg[np.argmin(cv5_mse)])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    axes[0].semilogy(deg, train_mse, "o-", lw=2, color="#1f77b4",
                     label="MSE обучения")
    axes[0].semilogy(deg, loo_mse, "s--", lw=2, color="#d62728",
                     label="LOOCV MSE")
    axes[0].semilogy(deg, cv5_mse, "^:", lw=2, color="#2ca02c",
                     label="5-fold CV MSE")
    axes[0].axvline(best_loo, color="gray", ls=":", lw=1.2)
    axes[0].set_xticks(deg)
    axes[0].set_xlabel("Степень полинома")
    axes[0].set_ylabel("MSE (логарифмическая шкала)")
    axes[0].set_title(f"MSE: оптимум CV — степень {best_loo}")
    axes[0].legend(fontsize=8)

    axes[1].plot(deg, train_r2, "o-", lw=2, color="#1f77b4",
                 label="R² обучения")
    axes[1].plot(deg, loo_r2, "s--", lw=2, color="#d62728",
                 label="LOOCV R²")
    axes[1].plot(deg, cv5_r2, "^:", lw=2, color="#2ca02c",
                 label="5-fold CV R²")
    axes[1].axvline(best_loo, color="gray", ls=":", lw=1.2)
    axes[1].set_xticks(deg)
    axes[1].set_xlabel("Степень полинома")
    axes[1].set_ylabel("Коэффициент детерминации R²")
    axes[1].set_title("R²: все модели > 0,99993")
    axes[1].ticklabel_format(useOffset=False, style="plain")
    axes[1].set_ylim(0.99992, 1.000003)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.suptitle("Зависимость качества аппроксимации от степени полинома (Эйлер)",
                 y=0.99)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "mse_r2_degrees.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_overfitting(x, y, models, data_bound=1.0):
    """Иллюстрация переобучения: степени 1, 2 и 6 в данных и вне диапазона."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    colors = {1: "#d62728", 2: "#2ca02c", 6: "#9467bd"}

    h_zoom = np.linspace(0.008, 0.13, 400)
    h_ext = np.linspace(0.0, 3.0, 800)

    axes[0].scatter(x, y, s=45, color="#1f77b4", zorder=5, label="Данные")
    for d, color in colors.items():
        y_zoom = models[d].predict(h_zoom.reshape(-1, 1))
        axes[0].plot(h_zoom, y_zoom, lw=2, color=color, label=f"Степень {d}")
    axes[0].set_xlim(0.008, 0.13)
    axes[0].set_ylim(0.0, 14.0)
    axes[0].set_xlabel("Шаг h")
    axes[0].set_ylabel("Ошибка, чел.")
    axes[0].set_title("Внутри диапазона данных (малые h)")
    axes[0].legend(fontsize=8)

    axes[1].scatter(x, y, s=45, color="#1f77b4", zorder=5, label="Данные")
    for d, color in colors.items():
        y_ext = models[d].predict(h_ext.reshape(-1, 1))
        axes[1].plot(h_ext, y_ext, lw=2, color=color, label=f"Степень {d}")
    axes[1].axvline(data_bound, color="k", ls=":", lw=1.3,
                    label="Граница данных h = 1")
    axes[1].set_xlim(0.0, 3.0)
    axes[1].set_ylim(0.0, 400.0)
    axes[1].set_xlabel("Шаг h (экстраполяция)")
    axes[1].set_ylabel("Ошибка, чел.")
    axes[1].set_title("Экстраполяция за пределы h > 1")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].text(
        1.55, 330,
        "При h = 3:\nстепень 2 → 279 чел.\nстепень 6 → 1351 чел.",
        fontsize=8, bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    fig.suptitle("Переобучение и опасность экстраполяции полиномов", y=0.99)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "overfitting.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_linearization(datasets):
    """Линеаризация: log-log для степенной и ln y от x для экспоненциальной."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    for row, method in enumerate(["Euler", "RK4"]):
        x, y = datasets[method]["x"], datasets[method]["y"]
        lin = datasets[method]["linearization"]

        ax = axes[row, 0]
        ax.loglog(x, y, "o", ms=6, color="#1f77b4", label="Данные")
        hd = np.logspace(np.log10(x.min()), np.log10(x.max()), 300)
        ax.loglog(hd, lin["C"] * hd ** lin["p"], "-", lw=2, color="#d62728",
                  label=f"e = {lin['C']:.4f}·h^{lin['p']:.4f}")
        ax.set_xlabel("Шаг h (log)")
        ax.set_ylabel("Ошибка, чел. (log)")
        ax.set_title(
            f"{method}: ln e от ln h; наклон p = {lin['p']:.4f}, "
            f"R²(log) = {lin['power_log_R2']:.6f}"
        )
        ax.legend(fontsize=8)

        ax = axes[row, 1]
        ax.plot(x, np.log(y), "o", ms=6, color="#1f77b4", label="ln(данные)")
        hd_lin = np.linspace(x.min(), x.max(), 300)
        ax.plot(hd_lin, np.log(lin["a_exp"]) + lin["b_exp"] * hd_lin,
                "-", lw=2, color="#ff7f0e",
                label=(f"ln e = {np.log(lin['a_exp']):.3f} "
                       f"+ {lin['b_exp']:.3f}·h"))
        ax.set_xlabel("Шаг h")
        ax.set_ylabel("ln(ошибка)")
        ax.set_title(
            f"{method}: экспоненциальная линеаризация; "
            f"R²(log) = {lin['exp_log_R2']:.4f}"
        )
        ax.legend(fontsize=8)

    fig.suptitle(
        "Линеаризация зависимостей: степенная (слева) и экспоненциальная (справа)",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(IMG_DIR / "linearization.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_rk4_fit(x, y, linearization):
    """RK4: данные и степенная модель в log-log координатах."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.loglog(x, y, "o", ms=7, color="#1f77b4", zorder=5,
              label="Данные (RK4)")
    hd = np.logspace(np.log10(x.min()), np.log10(x.max()), 300)
    ax.loglog(hd, linearization["C"] * hd ** linearization["p"], "-",
              lw=2.2, color="#d62728",
              label=(f"Степенная: e = {linearization['C']:.4f}·h^"
                     f"{linearization['p']:.4f}"))
    ax.set_xlabel("Шаг h (log)")
    ax.set_ylabel("Ошибка, чел. (log)")
    ax.set_title(
        "RK4: ошибка ~ C·h⁴; наклон log-log "
        f"p = {linearization['p']:.4f} ≈ 4"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG_DIR / "rk4_fit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(x, y, y_pred):
    """Остатки квадратичной модели для метода Эйлера."""
    residuals = y - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].scatter(x, residuals, s=45, color="#1f77b4")
    axes[0].axhline(0.0, color="k", lw=1.2)
    axes[0].set_xlabel("Шаг h")
    axes[0].set_ylabel("Остаток y − ŷ, чел.")
    axes[0].set_title("Остатки квадратичной модели от h")

    axes[1].hist(residuals, bins=7, color="#1f77b4", edgecolor="k", alpha=0.8)
    axes[1].axvline(0.0, color="k", lw=1.2)
    axes[1].set_xlabel("Остаток, чел.")
    axes[1].set_ylabel("Число точек")
    axes[1].set_title("Распределение остатков")

    fig.suptitle("Анализ остатков для лучшей модели (Эйлер, степень 2)", y=1.0)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "residuals_euler.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Основной расчёт и вывод результатов
# ---------------------------------------------------------------------------

def print_degree_table(name, rows):
    print(f"\nТаблица степеней для {name}:")
    header = (
        f"{'d':>2} {'MSE':>12} {'RMSE':>12} {'R2':>14} "
        f"{'AIC':>9} {'BIC':>9} {'LOOCV_MSE':>12} {'CV5_MSE':>12} "
        f"{'LOOCV_R2':>10} {'sum|coef|':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['degree']:>2} {r['MSE']:>12.6g} {r['RMSE']:>12.6g} "
            f"{r['R2']:>14.10f} {r['AIC']:>9.2f} {r['BIC']:>9.2f} "
            f"{r['LOOCV_MSE']:>12.6g} {r['CV5_MSE']:>12.6g} "
            f"{r['LOOCV_R2']:>10.6f} {r['coef_l1']:>10.4g}"
        )


def main():
    rows = generate_dataset()
    data = load_dataset()
    datasets = {}
    reference = build_reference()

    print("=" * 78)
    print("ПРАКТИЧЕСКОЕ ЗАНЯТИЕ №8. ВАРИАНТ 13 (ПОВЫШЕННЫЙ УРОВЕНЬ)")
    print("Зависимость ошибки от шага интегрирования (данные модели SIR, лаб. №7)")
    print("=" * 78)
    print(f"Сгенерировано строк данных: {len(rows)}; файл: {DATA_PATH.name}")
    print("\nИсходные данные (h, ошибка):")
    for method in ["Euler", "RK4"]:
        x, y = data[method]
        print(f"\n{method} ({len(x)} точек):")
        for h, err in zip(x, y):
            print(f"  h = {h:.8g}  ошибка = {err:.10g}")

    for method in ["Euler", "RK4"]:
        x, y = data[method]
        lin_params, lstsq_params = fit_linear_numpy(x, y)

        lin_model = make_poly_model(1).fit(x.reshape(-1, 1), y)
        quad_model = make_poly_model(2).fit(x.reshape(-1, 1), y)
        lin_pred = lin_model.predict(x.reshape(-1, 1))
        quad_pred = quad_model.predict(x.reshape(-1, 1))
        lin_metrics = regression_metrics(y, lin_pred)
        quad_metrics = regression_metrics(y, quad_pred)

        # Коэффициенты в порядке убывания степеней (как у np.polyfit)
        quad_coef = quad_model.named_steps["linearregression"].coef_
        quad_intercept = quad_model.named_steps["linearregression"].intercept_
        quad_poly_desc = np.array([
            quad_coef[1], quad_coef[0], quad_intercept,
        ])
        polyfit_deg2 = np.polyfit(x, y, 2)

        degree_rows = analyze_degrees(x, y)
        linearization = analyze_linearization(x, y)
        models = {r["degree"]: r["model"] for r in degree_rows}

        h_new_pred_lin = float(lin_model.predict([[H_NEW]])[0])
        h_new_pred_quad = float(quad_model.predict([[H_NEW]])[0])
        h_new_pred_power = float(
            np.exp(linearization["lnC"] + linearization["p"] * np.log(H_NEW))
        )

        datasets[method] = {
            "x": x, "y": y, "degree_rows": degree_rows,
            "linearization": linearization, "models": models,
            "lin_model": lin_model, "quad_model": quad_model,
            "quad_pred": quad_pred,
        }

        print("\n" + "-" * 78)
        print(f"МЕТОД: {method}")
        print("-" * 78)
        print(f"Линейная регрессия: a = {lin_params[0]:.8f}, b = {lin_params[1]:.8f}")
        print(f"  np.polyfit:      a = {lin_params[0]:.8f}, b = {lin_params[1]:.8f}")
        print(f"  np.linalg.lstsq: a = {lstsq_params[0]:.8f}, b = {lstsq_params[1]:.8f}")
        print(f"  MSE={lin_metrics['MSE']:.8g}, RMSE={lin_metrics['RMSE']:.8g}, "
              f"MAE={lin_metrics['MAE']:.8g}, R2={lin_metrics['R2']:.10f}")
        print(f"Квадратичная регрессия: a2={quad_poly_desc[0]:.8f}, "
              f"a1={quad_poly_desc[1]:.8f}, a0={quad_poly_desc[2]:.8f}")
        print(f"  np.polyfit(deg=2): {polyfit_deg2}")
        print(f"  MSE={quad_metrics['MSE']:.8g}, RMSE={quad_metrics['RMSE']:.8g}, "
              f"MAE={quad_metrics['MAE']:.8g}, R2={quad_metrics['R2']:.10f}")
        print("Сравнение с линейной:")
        print(f"  MSE уменьшился в {lin_metrics['MSE'] / quad_metrics['MSE']:.2f} раз")
        print(f"  RMSE уменьшился в {lin_metrics['RMSE'] / quad_metrics['RMSE']:.2f} раз")

        print_degree_table(method, degree_rows)

        best_loo = min(degree_rows, key=lambda r: r["LOOCV_MSE"])
        best_cv5 = min(degree_rows, key=lambda r: r["CV5_MSE"])
        best_aic = min(degree_rows, key=lambda r: r["AIC"])
        best_bic = min(degree_rows, key=lambda r: r["BIC"])
        print(f"Оптимум по LOOCV: d={best_loo['degree']} "
              f"(MSE={best_loo['LOOCV_MSE']:.6g})")
        print(f"Оптимум по 5-fold CV: d={best_cv5['degree']} "
              f"(MSE={best_cv5['CV5_MSE']:.6g})")
        print(f"Минимум AIC: d={best_aic['degree']} "
              f"(AIC={best_aic['AIC']:.2f}); минимум BIC: d={best_bic['degree']} "
              f"(BIC={best_bic['BIC']:.2f})")

        print("Линеаризация:")
        print(f"  Степенная:  e = {linearization['C']:.8f} * h^{linearization['p']:.8f}")
        print(f"    R2(log)= {linearization['power_log_R2']:.10f}, "
              f"MSE(log)={linearization['power_log_MSE']:.6g}")
        print(f"    В исходных единицах: MSE={linearization['power_metrics']['MSE']:.6g}, "
              f"RMSE={linearization['power_metrics']['RMSE']:.6g}, "
              f"R2={linearization['power_metrics']['R2']:.10f}")
        print(f"  Экспоненциальная: e = {linearization['a_exp']:.8g} * exp({linearization['b_exp']:.8f} * h)")
        print(f"    R2(log)= {linearization['exp_log_R2']:.10f}, "
              f"MSE(log)={linearization['exp_log_MSE']:.6g}")
        print(f"    В исходных единицах: MSE={linearization['exp_metrics']['MSE']:.6g}, "
              f"RMSE={linearization['exp_metrics']['RMSE']:.6g}, "
              f"R2={linearization['exp_metrics']['R2']:.10f}")

        print(f"Прогноз при h = {H_NEW}:")
        print(f"  линейная модель:  {h_new_pred_lin:.10g}")
        print(f"  квадратичная:     {h_new_pred_quad:.10g}")
        print(f"  степенная (log-log): {h_new_pred_power:.10g}")

    print("\n" + "-" * 78)
    print("ПРОВЕРКА ПРОГНОЗА ПО ФАКТИЧЕСКОМУ РАСЧЁТУ SIR ПРИ h = 0.02")
    print("-" * 78)
    h_new_errors = {
        "Euler": step_error(euler, H_NEW, reference),
        "RK4": step_error(rk4, H_NEW, reference),
    }
    for method in ["Euler", "RK4"]:
        x, y = data[method]
        lin_model = datasets[method]["lin_model"]
        quad_model = datasets[method]["quad_model"]
        lin = datasets[method]["linearization"]
        pred_lin = float(lin_model.predict([[H_NEW]])[0])
        pred_quad = float(quad_model.predict([[H_NEW]])[0])
        pred_power = float(np.exp(lin["lnC"] + lin["p"] * np.log(H_NEW)))
        actual = h_new_errors[method]
        print(f"{method}: факт={actual:.10g}; "
              f"лин={pred_lin:.10g} (отн. откл. "
              f"{100 * abs(pred_lin - actual) / actual:.2f}%), "
              f"квадр={pred_quad:.10g} (отн. откл. "
              f"{100 * abs(pred_quad - actual) / actual:.2f}%), "
              f"степ.={pred_power:.10g} (отн. откл. "
              f"{100 * abs(pred_power - actual) / actual:.2f}%)")

    # Графики
    xe, ye = data["Euler"]
    e_rows = datasets["Euler"]["degree_rows"]
    e_lin = datasets["Euler"]["linearization"]
    lin_params, _ = fit_linear_numpy(xe, ye)
    a1, b1 = lin_params
    quad_model = datasets["Euler"]["quad_model"]
    qc = quad_model.named_steps["linearregression"].coef_
    qi = quad_model.named_steps["linearregression"].intercept_
    quad_params = (qc[1], qc[0], qi)

    actual_euler_new = h_new_errors["Euler"]
    lin_new = a1 * H_NEW + b1
    quad_new = qc[1] * H_NEW**2 + qc[0] * H_NEW + qi
    plot_linear_quadratic(
        xe, ye, datasets["Euler"]["lin_model"], quad_model,
        (a1, b1), quad_params, H_NEW, actual_euler_new, lin_new, quad_new,
    )
    plot_degrees(e_rows)
    plot_overfitting(xe, ye, {r["degree"]: r["model"] for r in e_rows})
    plot_linearization(datasets)
    xr, yr = data["RK4"]
    plot_rk4_fit(xr, yr, datasets["RK4"]["linearization"])
    plot_residuals(xe, ye, datasets["Euler"]["quad_pred"])

    print("\nСохранённые графики:")
    for path in sorted(IMG_DIR.glob("*.png")):
        print(f"  {path.name} ({path.stat().st_size} байт)")

    print("\nГотово.")


if __name__ == "__main__":
    main()
