import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import medfilt
from scipy.fft import rfft, rfftfreq


np.random.seed(42)

# Параметры сигнала
t = np.linspace(0, 2, 2000)
signal_clean = 0.5 + 0.3 * np.sin(2 * np.pi * 5 * t) + 0.1 * np.sin(2 * np.pi * 15 * t)

# Добавление гауссовского шума (фоновый шум микрофона)
noise_gaussian = np.random.normal(0, 0.05, len(t))

# Добавление "взрывного" шума (редкие импульсные выбросы)
noise_impulse = np.zeros(len(t))
# Генерируем 20 случайных выбросов амплитудой от 0.5 до 1.2
impulse_indices = np.random.choice(len(t), 20, replace=False)
noise_impulse[impulse_indices] = np.random.uniform(0.5, 1.2, 20)

# Итоговый зашумлённый сигнал
data_raw = signal_clean + noise_gaussian + noise_impulse

print("ПРАКТИЧЕСКАЯ РАБОТА №6: ФИЛЬТРАЦИЯ ШУМОВ")
print("Вариант 13 (повышенный уровень)")
print(f"\nДлина сигнала: {len(data_raw)} отсчётов")
print(f"Частота дискретизации: {1000} Гц")
print(f"СКО исходного сигнала: {np.std(data_raw - signal_clean):.4f}")

def moving_average(data, window_size):
    """Скользящее среднее с окном window_size (нечётное)"""
    half = window_size // 2
    result = np.zeros_like(data)
    for i in range(half, len(data) - half):
        result[i] = np.mean(data[i - half: i + half + 1])
    result[:half] = data[:half]
    result[-half:] = data[-half:]
    return result

def exponential_smoothing(data, alpha):
    """Экспоненциальное сглаживание с параметром alpha"""
    result = np.zeros_like(data)
    result[0] = data[0]
    for i in range(1, len(data)):
        result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
    return result

def combined_filter(data, med_window, ma_window):
    """Комбинация: сначала Медианный фильтр (убирает выбросы),
    затем MA (сглаживает гауссовский шум)"""
    data_med = medfilt(data, kernel_size=med_window)
    data_combined = moving_average(data_med, ma_window)
    return data_combined


print("\n" + "=" * 70)
print("АВТОМАТИЧЕСКИЙ ПОДБОР ПАРАМЕТРОВ (GRIDSEARCH)")

best_rmse = float('inf')
best_params = {}

# Диапазоны поиска
med_windows = [3, 5, 7, 9, 11]
ma_windows = [3, 5, 7, 9, 11]
alphas = [0.1, 0.2, 0.3, 0.5, 0.7]

# Поиск для Комбинированного фильтра
for mw in med_windows:
    for maw in ma_windows:
        filtered = combined_filter(data_raw, mw, maw)
        rmse = np.sqrt(np.mean((filtered - signal_clean)**2))
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = {'type': 'Combined', 'med_window': mw, 'ma_window': maw}

# Поиск для Экспоненциального сглаживания
for a in alphas:
    filtered = exponential_smoothing(data_raw, a)
    rmse = np.sqrt(np.mean((filtered - signal_clean)**2))
    if rmse < best_rmse:
        best_rmse = rmse
        best_params = {'type': 'ES', 'alpha': a}

print("\nОптимальные параметры по GridSearch:")
if best_params['type'] == 'Combined':
    print("  Тип: Комбинированный фильтр")
    print(f"  Окно медианного фильтра: {best_params['med_window']}")
    print(f"  Окно скользящего среднего: {best_params['ma_window']}")
else:
    print("  Тип: Экспоненциальное сглаживание")
    print(f"  Параметр α: {best_params['alpha']}")
print(f"  RMSE: {best_rmse:.4f}")

# Применение фильтров с усреднёнными параметрами
data_ma = moving_average(data_raw, 5)
data_med = medfilt(data_raw, kernel_size=5)
data_es = exponential_smoothing(data_raw, alpha=0.3)

# Применение оптимального комбинированного фильтра из GridSearch
if best_params['type'] == 'Combined':
    data_opt = combined_filter(data_raw, best_params['med_window'], best_params['ma_window'])
    opt_label = f"Оптимум (Med:{best_params['med_window']}+MA:{best_params['ma_window']})"
else:
    data_opt = exponential_smoothing(data_raw, best_params['alpha'])
    opt_label = f"Оптимум (ES α={best_params['alpha']})"

def calculate_snr(signal, reference):
    """Расчёт SNR относительно эталонного сигнала"""
    noise_power = np.mean((signal - reference) ** 2)
    signal_power = np.mean(reference ** 2)
    if noise_power == 0:
        return 100.0
    return 10 * np.log10(signal_power / noise_power)

def get_metrics(data, reference, name):
    """Расчёт метрик для сигнала"""
    std = np.std(data - reference)
    snr = calculate_snr(data, reference)
    return {"Метод": name, "СКО ошибки": std, "SNR (дБ)": snr}

# Сбор метрик
metrics = [
    get_metrics(data_raw, signal_clean, "Исходный (шум)"),
    get_metrics(data_ma, signal_clean, "MA (окно 5)"),
    get_metrics(data_med, signal_clean, "Median (окно 5)"),
    get_metrics(data_es, signal_clean, "ES (α=0.3)"),
    get_metrics(data_opt, signal_clean, opt_label)
]

df_metrics = pd.DataFrame(metrics)

# Расчёт улучшения СКО
raw_std = df_metrics.loc[0, "СКО ошибки"]
df_metrics["Улучшение СКО, %"] = ((raw_std - df_metrics["СКО ошибки"]) / raw_std * 100).round(1)

print("\n" + "=" * 70)
print("СРАВНЕНИЕ МЕТОДОВ ФИЛЬТРАЦИИ")
print(df_metrics.to_string(index=False))


print("\n" + "=" * 70)
print("ГЕНЕРАЦИЯ ГРАФИКОВ")


# График 1: Временное представление и остатки
fig, axes = plt.subplots(3, 1, figsize=(12, 12))

# 1. Исходный и отфильтрованные сигналы
ax1 = axes[0]
ax1.plot(t, signal_clean, 'k--', lw=2, label='Эталон (Clean)', alpha=0.8)
ax1.plot(t, data_raw, 'gray', lw=1, alpha=0.5, label='Исходный с шумом')
ax1.plot(t, data_ma, 'b-', lw=1.5, label='MA (окно 5)', alpha=0.7)
ax1.plot(t, data_med, 'g-', lw=1.5, label='Median (окно 5)', alpha=0.7)
ax1.plot(t, data_es, 'm-', lw=1.5, label='ES (α=0.3)', alpha=0.7)
ax1.plot(t, data_opt, 'r-', lw=2.5, label=opt_label)
ax1.set_title('Сравнение методов фильтрации во временной области', fontsize=14, fontweight='bold')
ax1.set_ylabel('Амплитуда, В', fontsize=12)
ax1.legend(loc='upper right', fontsize=9)
ax1.grid(True, alpha=0.3)

# 2. Фрагмент с "взрывным" выбросом
ax2 = axes[1]
mask = (t > 0.8) & (t < 1.2)  # Зум на участок с выбросом
ax2.plot(t[mask], signal_clean[mask], 'k--', lw=2, label='Эталон')
ax2.plot(t[mask], data_raw[mask], 'gray', lw=1, label='Исходный')
ax2.plot(t[mask], data_med[mask], 'g-', lw=2, label='Median (убирает выброс)')
ax2.plot(t[mask], data_ma[mask], 'b-', lw=2, label='MA (размазывает выброс)')
ax2.set_title('Фрагмент сигнала: реакция на импульсный выброс', fontsize=14, fontweight='bold')
ax2.set_ylabel('Амплитуда, В', fontsize=12)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

# 3. Остатки
ax3 = axes[2]
resid_raw = data_raw - signal_clean
resid_opt = data_opt - signal_clean
ax3.plot(t, resid_raw, 'gray', alpha=0.4, label='Остатки (Исходный)')
ax3.plot(t, resid_opt, 'r-', alpha=0.8, label='Остатки (Оптимум)')
ax3.axhline(0, color='k', lw=1)
ax3.set_title('Остатки фильтрации (Разность с эталоном)', fontsize=14, fontweight='bold')
ax3.set_xlabel('Время, с', fontsize=12)
ax3.set_ylabel('Ошибка, В', fontsize=12)
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("time_domain_analysis.png", dpi=150, bbox_inches='tight')
print("Сохранён график: time_domain_analysis.png")
plt.show()


# График 2: Спектральный анализ (БПФ)
# Расчёт БПФ
N = len(t)
freqs = rfftfreq(N, d=t[1]-t[0])

fft_clean = np.abs(rfft(signal_clean))
fft_raw = np.abs(rfft(data_raw))
fft_opt = np.abs(rfft(data_opt))

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(freqs, fft_raw, 'gray', alpha=0.5, label='Спектр зашумлённого сигнала')
ax.plot(freqs, fft_clean, 'k--', lw=2, label='Спектр эталона')
ax.plot(freqs, fft_opt, 'r-', lw=2, label='Спектр после Комбинированного фильтра')

ax.set_xlim(0, 50)
ax.set_title('Спектральная плотность мощности (БПФ)', fontsize=14, fontweight='bold')
ax.set_xlabel('Частота, Гц', fontsize=12)
ax.set_ylabel('Амплитуда', fontsize=12)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fft_analysis.png", dpi=150, bbox_inches='tight')
print("Сохранён график: fft_analysis.png")
plt.show()


# График 3: Сравнительная гистограмма СКО
fig, ax = plt.subplots(figsize=(10, 6))
methods = df_metrics["Метод"]
std_values = df_metrics["СКО ошибки"]
colors = ['gray', 'blue', 'green', 'magenta', 'red']

bars = ax.bar(methods, std_values, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('СКО ошибки', fontsize=12)
ax.set_title('Сравнение СКО ошибок для различных методов фильтрации',
             fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars, std_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.4f}',
            ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig("std_comparison.png", dpi=150, bbox_inches='tight')
print("Сохранён график: std_comparison.png")
plt.show()


# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В CSV
df_metrics.to_csv("filtering_metrics.csv", index=False, encoding='utf-8-sig')
print("\n" + "=" * 70)
print("РЕЗУЛЬТАТЫ СОХРАНЕНЫ")
print("filtering_metrics.csv - таблица с метриками")
print("time_domain_analysis.png - графики временной области")
print("fft_analysis.png - спектральный анализ")
print("std_comparison.png - сравнение СКО")


print("\n" + "=" * 70)
print("ЗАКЛЮЧЕНИЕ")
print(f"\n1. Оптимальный метод: {opt_label}")
print(f"2. СКО ошибки снизилось на {df_metrics.iloc[-1]['Улучшение СКО, %']:.1f}%")
print(f"3. SNR улучшился с {df_metrics.iloc[0]['SNR (дБ)']:.2f} дБ")
print(f"   до {df_metrics.iloc[-1]['SNR (дБ)']:.2f} дБ")
print("""
  \nКомбинированный фильтр (Median + MA) показал наилучший результат
  для сигнала с комбинированным шумом (гауссовский + импульсный).
""")
