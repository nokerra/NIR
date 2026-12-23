import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv
import time
import sqlite3

np.random.seed(13)

N = 200                    # количество измерений
fs = 10.0                   # частота дискретизации, Гц
dt = 1.0 / fs               # шаг, с
g_true = 9.81               # истинное ускорение покоя, м/с²
outlier_frac = 0.05         # доля выбросов

# Генерация сигнала с адаптивным шумом и выбросами 
t = np.arange(N) * dt

# Адаптивный шум: СКО меняется во времени (0.05 ... 0.25 м/с²)
sigma_t = 0.15 + 0.10 * np.sin(2 * np.pi * t / 20.0)
noise = np.random.normal(0.0, sigma_t)

# Импульсные выбросы 
n_outliers = int(N * outlier_frac)
outlier_idx = np.random.choice(N, size=n_outliers, replace=False)
outliers = np.zeros(N)
outliers[outlier_idx] = np.random.choice([-1, 1], size=n_outliers) * \
                        np.random.uniform(3.0, 8.0, size=n_outliers)

# Итоговый сигнал
a_z = g_true + noise + outliers
is_outlier = np.zeros(N, dtype=bool)
is_outlier[outlier_idx] = True

# Логгирование в CSV с временными метками 
with open('mpu6050_data.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['timestamp', 'value', 'is_outlier'])
    for i in range(N):
        writer.writerow([f"{t[i]:.2f}", f"{a_z[i]:.4f}", int(is_outlier[i])])
print("CSV сохранён: mpu6050_data.csv")

# Логгирование в SQLite 
conn = sqlite3.connect('mpu6050_data.db')
cur = conn.cursor()
cur.execute("""CREATE TABLE IF NOT EXISTS measurements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL, value REAL, is_outlier INTEGER)""")
cur.executemany("INSERT INTO measurements (timestamp, value, is_outlier) VALUES (?,?,?)",
                [(float(t[i]), float(a_z[i]), int(is_outlier[i])) for i in range(N)])
conn.commit()
conn.close()
print("SQLite сохранён: mpu6050_data.db")

# Первичная статистика
df = pd.read_csv('mpu6050_data.csv')
mean_all = df['value'].mean()
std_all = df['value'].std()
min_all = df['value'].min()
max_all = df['value'].max()

# Статистика без выбросов 
df_clean = df[df['is_outlier'] == 0]
mean_c = df_clean['value'].mean()
std_c = df_clean['value'].std()

print(f"\n=== Первичная статистика (все {N} точек) ===")
print(f"Среднее:  {mean_all:.4f} м/с²")
print(f"СКО:      {std_all:.4f} м/с²")
print(f"Минимум:  {min_all:.4f} м/с²")
print(f"Максимум: {max_all:.4f} м/с²")
print(f"\n=== Без выбросов ({len(df_clean)} точек) ===")
print(f"Среднее:  {mean_c:.4f} м/с²")
print(f"СКО:      {std_c:.4f} м/с²")

# Анализ стационарности: скользящее среднее 
win = 20
rolling_mean = df['value'].rolling(win).mean()
rolling_std = df['value'].rolling(win).std()

# Визуализация
fig, axes = plt.subplots(3, 1, figsize=(11, 10))

ax = axes[0]
ax.plot(t, a_z, 'b-', lw=0.8, label='Сигнал MPU-6050 (Z)')
ax.scatter(t[is_outlier], a_z[is_outlier], color='red', s=25,
           zorder=5, label='Выбросы (5%)')
ax.axhline(g_true, color='g', ls='--', lw=1, label='Истинное g = 9.81')
ax.set_xlabel('Время, с'); ax.set_ylabel('a_z, м/с²')
ax.set_title('Сигнал акселерометра MPU-6050 (симуляция)')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

ax = axes[1]
ax.plot(t, rolling_mean, 'm-', lw=1.5, label='Скользящее среднее (окно 20)')
ax.plot(t, g_true + 0*rolling_mean, 'g--', lw=1, label='Истинное g')
ax.fill_between(t, rolling_mean - rolling_std, rolling_mean + rolling_std,
                color='m', alpha=0.2, label='±1 СКО')
ax.set_xlabel('Время, с'); ax.set_ylabel('a_z, м/с²')
ax.set_title('Анализ стационарности: скользящее среднее')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

ax = axes[2]
ax.hist(df_clean['value'], bins=25, edgecolor='k', alpha=0.7,
        label='Без выбросов')
ax.hist(df['value'], bins=25, edgecolor='k', alpha=0.35,
        label='Все точки')
ax.axvline(g_true, color='g', ls='--', lw=1.5, label='Истинное g')
ax.set_xlabel('a_z, м/с²'); ax.set_ylabel('Частота')
ax.set_title('Распределение измерений')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('mpu6050_results.png', dpi=150)
print("График сохранён: mpu6050_results.png")
plt.show()