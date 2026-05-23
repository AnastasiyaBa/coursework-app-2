"""
Модуль для нечёткого прогнозирования временных рядов
Сравнение статического и адаптивного методов построения функций принадлежности

Автор: Баринова А.В.
Курсовая работа: Сравнительный анализ методов нечёткого прогнозирования
временных рядов на основе адаптивных функций принадлежности
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Any, Optional

# Настройка русских шрифтов для графиков
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


class TemperatureDataGenerator:
    """Генератор синтетических временных рядов суточных температур"""

    @staticmethod
    def generate(
        days: int = 365,
        start_temp: float = 10,
        amplitude: float = 15,
        noise_std: float = 3,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Генерация временного ряда температур

        Параметры:
        ----------
        days : int
            Количество дней
        start_temp : float
            Средняя температура в начале года
        amplitude : float
            Амплитуда сезонных колебаний
        noise_std : float
            Стандартное отклонение шума
        seed : int
            Зерно для воспроизводимости

        Возвращает:
        -----------
        t : np.ndarray
            Массив дней
        temperature : np.ndarray
            Массив температур
        """
        np.random.seed(seed)
        t = np.arange(days)
        seasonal = amplitude * np.sin(2 * np.pi * t / days - np.pi / 2)
        noise = np.random.normal(0, noise_std, days)
        temperature = start_temp + seasonal + noise
        return t, temperature


class GaussianMembershipFunction:
    """Гауссова функция принадлежности"""

    @staticmethod
    def value(x: float, c: float, sigma: float) -> float:
        """
        Вычисление степени принадлежности

        Параметры:
        ----------
        x : float
            Входное значение
        c : float
            Центр функции
        sigma : float
            Ширина функции

        Возвращает:
        -----------
        float
            Степень принадлежности от 0 до 1
        """
        return np.exp(-((x - c) ** 2) / (2 * sigma**2))

    @staticmethod
    def vectorized(x: np.ndarray, c: float, sigma: float) -> np.ndarray:
        """Векторизованное вычисление для массива значений"""
        return np.exp(-((x - c) ** 2) / (2 * sigma**2))


class StaticMFBuilder:
    """Построитель функций принадлежности статическим методом (на основе квантилей)"""

    @staticmethod
    def build(data: np.ndarray, n_terms: int = 3) -> List[Tuple[float, float]]:
        """
        Построение гауссовых функций принадлежности

        Параметры:
        ----------
        data : np.ndarray
            Обучающие данные
        n_terms : int
            Количество лингвистических термов

        Возвращает:
        -----------
        List[Tuple[float, float]]
            Список пар (центр, ширина) для каждого терма
        """
        data_sorted = np.sort(data)
        n = len(data_sorted)

        # Квантильное разбиение на кластеры
        boundaries = []
        for i in range(1, n_terms):
            idx = int(i * n / n_terms)
            boundaries.append(data_sorted[idx])

        clusters = []
        start = 0
        for bound in boundaries:
            clusters.append(data_sorted[start : np.searchsorted(data_sorted, bound)])
            start = np.searchsorted(data_sorted, bound)
        clusters.append(data_sorted[start:])

        # Вычисление параметров для каждого кластера
        mf_list = []
        for cluster in clusters:
            if len(cluster) > 0:
                c = np.median(cluster)
                q1 = np.percentile(cluster, 25)
                q3 = np.percentile(cluster, 75)
                iqr = q3 - q1
                sigma = iqr / 1.349 if iqr > 0 else 1.0
                mf_list.append((c, sigma))
            else:
                mf_list.append((0, 1))

        return mf_list


class SugenoFuzzySystem:
    """Нечёткая система прогнозирования на основе модели Сугено"""

    def __init__(
        self, mf_params: List[Tuple[float, float]], rule_consequents: np.ndarray
    ):
        """
        Инициализация системы

        Параметры:
        ----------
        mf_params : List[Tuple[float, float]]
            Параметры ФП для каждого терма (центр, ширина)
        rule_consequents : np.ndarray
            Константы заключений правил
        """
        self.mf_params = mf_params
        self.rule_consequents = rule_consequents
        self.n_terms = len(mf_params)

    @staticmethod
    def compute_rule_consequents(
        x_train: np.ndarray, y_train: np.ndarray, mf_params: List[Tuple[float, float]]
    ) -> np.ndarray:
        """
        Вычисление констант правил на основе обучающих данных

        Параметры:
        ----------
        x_train : np.ndarray
            Входные обучающие данные
        y_train : np.ndarray
            Выходные обучающие данные
        mf_params : List[Tuple[float, float]]
            Параметры ФП

        Возвращает:
        -----------
        np.ndarray
            Константы правил
        """
        n_terms = len(mf_params)
        consequent_sum = np.zeros(n_terms)
        weight_sum = np.zeros(n_terms)

        for x, y in zip(x_train, y_train):
            memberships = np.array(
                [
                    GaussianMembershipFunction.value(x, c, sigma)
                    for c, sigma in mf_params
                ]
            )
            for j in range(n_terms):
                consequent_sum[j] += memberships[j] * y
                weight_sum[j] += memberships[j]

        consequents = np.array(
            [
                consequent_sum[j] / weight_sum[j] if weight_sum[j] > 0 else 0
                for j in range(n_terms)
            ]
        )
        return consequents

    def predict(self, x: float) -> float:
        """
        Прогноз для одного входного значения

        Параметры:
        ----------
        x : float
            Входное значение

        Возвращает:
        -----------
        float
            Прогнозируемое значение
        """
        memberships = np.array(
            [
                GaussianMembershipFunction.value(x, c, sigma)
                for c, sigma in self.mf_params
            ]
        )
        weights = memberships
        if np.sum(weights) > 0:
            return np.sum(weights * self.rule_consequents) / np.sum(weights)
        return np.mean(self.rule_consequents)

    def predict_vectorized(self, x_values: np.ndarray) -> np.ndarray:
        """Прогноз для массива входных значений"""
        return np.array([self.predict(x) for x in x_values])


class AdaptiveMFTrainer:
    """Адаптивная настройка параметров функций принадлежности (градиентный спуск)"""

    def __init__(self, learning_rate: float = 0.01, epochs: int = 100):
        """
        Инициализация тренера

        Параметры:
        ----------
        learning_rate : float
            Скорость обучения
        epochs : int
            Количество эпох обучения
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.history = []

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        mf_params_init: List[Tuple[float, float]],
        rule_consequents: np.ndarray,
    ) -> List[Tuple[float, float]]:
        """
        Обучение параметров ФП градиентным спуском

        Параметры:
        ----------
        x_train : np.ndarray
            Входные обучающие данные
        y_train : np.ndarray
            Выходные обучающие данные
        mf_params_init : List[Tuple[float, float]]
            Начальные параметры ФП
        rule_consequents : np.ndarray
            Фиксированные константы правил

        Возвращает:
        -----------
        List[Tuple[float, float]]
            Оптимизированные параметры ФП
        """
        c = np.array([p[0] for p in mf_params_init], dtype=float)
        sigma = np.array([p[1] for p in mf_params_init], dtype=float)
        n_terms = len(c)

        self.history = []

        for epoch in range(self.epochs):
            total_loss = 0
            dc = np.zeros(n_terms)
            dsigma = np.zeros(n_terms)

            for x, y_true in zip(x_train, y_train):
                # Вычисление принадлежностей
                mu = np.array(
                    [
                        GaussianMembershipFunction.value(x, c[j], sigma[j])
                        for j in range(n_terms)
                    ]
                )
                sum_mu = np.sum(mu)

                if sum_mu == 0:
                    continue

                # Прогноз
                y_pred = np.sum(mu * rule_consequents) / sum_mu

                # Ошибка
                error = y_true - y_pred
                loss = 0.5 * error**2
                total_loss += loss

                # Производные
                d_mu = (rule_consequents * sum_mu - np.sum(mu * rule_consequents)) / (
                    sum_mu**2
                )

                for j in range(n_terms):
                    if mu[j] > 0:
                        d_mu_dc = mu[j] * (x - c[j]) / (sigma[j] ** 2)
                        d_mu_dsigma = mu[j] * (x - c[j]) ** 2 / (sigma[j] ** 3)
                    else:
                        d_mu_dc = 0
                        d_mu_dsigma = 0

                    dc[j] += error * d_mu[j] * d_mu_dc
                    dsigma[j] += error * d_mu[j] * d_mu_dsigma

            # Обновление параметров
            c -= self.learning_rate * dc / len(x_train)
            sigma -= self.learning_rate * dsigma / len(x_train)
            sigma = np.maximum(sigma, 0.5)  # Защита от отрицательной ширины

            self.history.append(total_loss / len(x_train))

        return [(c[j], sigma[j]) for j in range(n_terms)]


class ModelEvaluator:
    """Оценка качества моделей прогнозирования"""

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Среднеквадратичная ошибка"""
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    @staticmethod
    def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 0.01) -> float:
        """Средняя абсолютная процентная ошибка (с защитой от деления на ноль)"""
        return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100

    @staticmethod
    def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Коэффициент детерминации"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0

    @staticmethod
    def evaluate_all(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Вычисление всех метрик"""
        return {
            "RMSE": ModelEvaluator.rmse(y_true, y_pred),
            "MAPE": ModelEvaluator.mape(y_true, y_pred),
            "R2": ModelEvaluator.r2(y_true, y_pred),
        }


class Visualizer:
    """Визуализация результатов"""

    @staticmethod
    def plot_time_series(
        days: np.ndarray,
        temperatures: np.ndarray,
        split_idx: int,
        save_path: Optional[str] = None,
    ):
        """Рисунок 3.4 – Временной ряд температур"""
        plt.figure(figsize=(14, 6))
        plt.plot(
            days,
            temperatures,
            "b-",
            linewidth=1,
            alpha=0.7,
            label="Суточная температура",
        )
        plt.axvline(
            x=split_idx,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label="Граница обучение/тест",
        )
        plt.xlabel("День года")
        plt.ylabel("Температура, °C")
        plt.title("Временной ряд суточных температур (годовой цикл + шум)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    @staticmethod
    def plot_mf_comparison(
        x_range: np.ndarray,
        mf_static: List[Tuple[float, float]],
        mf_adapted: List[Tuple[float, float]],
        term_names: List[str],
        save_path: Optional[str] = None,
    ):
        """Рисунок 3.5 – Сравнение статических и адаптированных ФП"""
        colors = ["blue", "green", "red"]

        plt.figure(figsize=(10, 6))
        for i in range(3):
            c_static, sigma_static = mf_static[i]
            y_static = GaussianMembershipFunction.vectorized(
                x_range, c_static, sigma_static
            )
            plt.plot(
                x_range,
                y_static,
                "--",
                color=colors[i],
                linewidth=2,
                label=f"{term_names[i]} (статич.)",
            )

            c_adapt, sigma_adapt = mf_adapted[i]
            y_adapt = GaussianMembershipFunction.vectorized(
                x_range, c_adapt, sigma_adapt
            )
            plt.plot(
                x_range,
                y_adapt,
                "-",
                color=colors[i],
                linewidth=2,
                label=f"{term_names[i]} (адапт.)",
            )

        plt.xlabel("Температура, °C")
        plt.ylabel("Степень принадлежности")
        plt.title("Сравнение статических (пунктир) и адаптированных (сплошная) ФП")
        plt.legend(loc="upper left", fontsize=9)
        plt.grid(True, alpha=0.3)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    @staticmethod
    def plot_predictions(
        days: np.ndarray,
        y_true: np.ndarray,
        y_pred_static: np.ndarray,
        y_pred_adaptive: np.ndarray,
        save_path: Optional[str] = None,
    ):
        """Рисунок 3.6 – Сравнение прогнозов"""
        plt.figure(figsize=(12, 6))
        plt.plot(
            days,
            y_true,
            "k-",
            linewidth=1.5,
            label="Истинные значения",
            marker="o",
            markersize=2,
        )
        plt.plot(
            days, y_pred_static, "b--", linewidth=1.5, label="Прогноз (статический)"
        )
        plt.plot(
            days, y_pred_adaptive, "r-", linewidth=1.5, label="Прогноз (адаптивный)"
        )
        plt.xlabel("День года")
        plt.ylabel("Температура, °C")
        plt.title("Сравнение прогнозов на тестовой выборке")
        plt.legend()
        plt.grid(True, alpha=0.3)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    @staticmethod
    def plot_error_histogram(
        errors_static: np.ndarray,
        errors_adaptive: np.ndarray,
        rmse_static: float,
        rmse_adaptive: float,
        save_path: Optional[str] = None,
    ):
        """Рисунок 3.7 – Гистограмма ошибок прогнозирования"""
        plt.figure(figsize=(10, 6))
        plt.hist(
            errors_static,
            bins=20,
            alpha=0.6,
            color="blue",
            label=f"Статический метод (RMSE={rmse_static:.2f}°C)",
            edgecolor="black",
            linewidth=0.5,
        )
        plt.hist(
            errors_adaptive,
            bins=20,
            alpha=0.6,
            color="orange",
            label=f"Адаптивный метод (RMSE={rmse_adaptive:.2f}°C)",
            edgecolor="black",
            linewidth=0.5,
        )
        plt.axvline(
            x=0, color="red", linestyle="--", linewidth=2, label="Идеальный прогноз"
        )
        plt.xlabel("Ошибка прогноза (прогноз - факт), °C")
        plt.ylabel("Частота")
        plt.title("Гистограмма ошибок прогнозирования")
        plt.legend()
        plt.grid(True, alpha=0.3)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()


def run_full_experiment(save_figures: bool = True) -> Dict[str, Any]:
    """
    Запуск полного эксперимента по сравнению статического и адаптивного методов

    Параметры:
    ----------
    save_figures : bool
        Сохранять ли рисунки в файлы

    Возвращает:
    -----------
    Dict[str, Any]
        Словарь с результатами эксперимента
    """
    print("=" * 70)
    print("ЭКСПЕРИМЕНТ: Сравнение статического и адаптивного методов")
    print("=" * 70)

    # 1. Генерация данных
    days, temps = TemperatureDataGenerator.generate(days=365)

    # 2. Формирование пар (вход = T_t, выход = T_{t+1})
    # Для прогноза по температуре сегодня предсказываем температуру завтра
    x_data = temps[:-1]  # сегодня
    y_data = temps[1:]  # завтра

    # Дни для x_data (сегодня) и y_data (завтра) смещены
    # Для визуализации используем дни y_data (дни, на которые делаем прогноз)
    days_for_forecast = days[1:]  # со 2-го по 365-й день

    # 3. Разделение на обучающую (75%) и тестовую (25%)
    n_samples = len(x_data)
    split_idx = int(0.75 * n_samples)

    x_train = x_data[:split_idx]
    y_train = y_data[:split_idx]
    x_test = x_data[split_idx:]
    y_test = y_data[split_idx:]

    # Дни для тестовой выборки (дни, на которые делаем прогноз)
    test_days = days_for_forecast[split_idx:]

    print(f"\nОбъём данных: {len(temps)} дней")
    print(f"Всего пар (сегодня -> завтра): {n_samples}")
    print(f"Обучающая выборка: {len(x_train)} пар (дни 1-{split_idx+1})")
    print(f"Тестовая выборка: {len(x_test)} пар (дни {split_idx+2}-{len(temps)})")

    # 4. Визуализация временного ряда (Рисунок 3.4)
    Visualizer.plot_time_series(
        days,
        temps,
        split_idx + 1,
        save_path="figure_3.4_temperature_series.png" if save_figures else None,
    )

    # 5. Статический метод
    print("\n" + "-" * 50)
    print("Статический метод")
    print("-" * 50)

    mf_static = StaticMFBuilder.build(x_train, n_terms=3)
    print("Параметры ФП (Таблица 3.1):")
    print(
        f"  Терм 1 (Низкий):   c = {mf_static[0][0]:.2f}°C, sigma = {mf_static[0][1]:.2f}°C"
    )
    print(
        f"  Терм 2 (Средний):  c = {mf_static[1][0]:.2f}°C, sigma = {mf_static[1][1]:.2f}°C"
    )
    print(
        f"  Терм 3 (Высокий):  c = {mf_static[2][0]:.2f}°C, sigma = {mf_static[2][1]:.2f}°C"
    )

    rule_consequents = SugenoFuzzySystem.compute_rule_consequents(
        x_train, y_train, mf_static
    )
    print(f"Константы правил: {[f'{w:.2f}' for w in rule_consequents]}")

    # Прогноз статическим методом
    static_system = SugenoFuzzySystem(mf_static, rule_consequents)
    y_pred_static = static_system.predict_vectorized(x_test)
    errors_static = y_test - y_pred_static

    # 6. Адаптивный метод
    print("\n" + "-" * 50)
    print("Адаптивный метод (градиентный спуск)")
    print("-" * 50)

    trainer = AdaptiveMFTrainer(learning_rate=0.01, epochs=100)
    mf_adapted = trainer.train(x_train, y_train, mf_static, rule_consequents)

    print("Параметры ФП после адаптации (Таблица 3.2):")
    print(
        f"  Терм 1 (Низкий):   c = {mf_adapted[0][0]:.2f}°C, sigma = {mf_adapted[0][1]:.2f}°C"
    )
    print(
        f"  Терм 2 (Средний):  c = {mf_adapted[1][0]:.2f}°C, sigma = {mf_adapted[1][1]:.2f}°C"
    )
    print(
        f"  Терм 3 (Высокий):  c = {mf_adapted[2][0]:.2f}°C, sigma = {mf_adapted[2][1]:.2f}°C"
    )

    # Прогноз адаптивным методом
    adaptive_system = SugenoFuzzySystem(mf_adapted, rule_consequents)
    y_pred_adaptive = adaptive_system.predict_vectorized(x_test)
    errors_adaptive = y_test - y_pred_adaptive

    print(f"\nПроверка размерностей для графика:")
    print(f"  test_days: {len(test_days)}")
    print(f"  y_test: {len(y_test)}")
    print(f"  y_pred_static: {len(y_pred_static)}")
    print(f"  y_pred_adaptive: {len(y_pred_adaptive)}")

    # 7. Сравнение ФП (Рисунок 3.5)
    x_range = np.linspace(min(x_train) - 5, max(x_train) + 5, 200)
    term_names = ["Низкий", "Средний", "Высокий"]
    Visualizer.plot_mf_comparison(
        x_range,
        mf_static,
        mf_adapted,
        term_names,
        save_path="figure_3.5_mf_comparison.png" if save_figures else None,
    )

    # 8. Сравнение прогнозов (Рисунок 3.6)
    Visualizer.plot_predictions(
        test_days,
        y_test,
        y_pred_static,
        y_pred_adaptive,
        save_path="figure_3.6_predictions.png" if save_figures else None,
    )

    # 9. Вычисление метрик
    metrics_static = ModelEvaluator.evaluate_all(y_test, y_pred_static)
    metrics_adaptive = ModelEvaluator.evaluate_all(y_test, y_pred_adaptive)

    improvement_rmse = (1 - metrics_adaptive["RMSE"] / metrics_static["RMSE"]) * 100
    improvement_mape = (1 - metrics_adaptive["MAPE"] / metrics_static["MAPE"]) * 100

    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТЫ (Таблица 3.3)")
    print("=" * 70)
    print(f"{'Метрика':<20} {'Статический':<20} {'Адаптивный':<20} {'Улучшение':<15}")
    print("-" * 75)
    print(
        f"{'RMSE (°C)':<20} {metrics_static['RMSE']:<20.2f} {metrics_adaptive['RMSE']:<20.2f} {improvement_rmse:<15.1f}%"
    )
    print(
        f"{'MAPE (%)':<20} {metrics_static['MAPE']:<20.1f} {metrics_adaptive['MAPE']:<20.1f} {improvement_mape:<15.1f}%"
    )
    print(
        f"{'R²':<20} {metrics_static['R2']:<20.3f} {metrics_adaptive['R2']:<20.3f} {(metrics_adaptive['R2'] - metrics_static['R2'])*100:<15.1f}%"
    )

    # 10. Гистограмма ошибок (Рисунок 3.7)
    Visualizer.plot_error_histogram(
        errors_static,
        errors_adaptive,
        metrics_static["RMSE"],
        metrics_adaptive["RMSE"],
        save_path="figure_3.7_errors_histogram.png" if save_figures else None,
    )

    # 11. Дополнительная статистика
    print("\n" + "-" * 50)
    print("Дополнительная статистика по ошибкам")
    print("-" * 50)
    print(f"Средняя ошибка (смещение):")
    print(f"  Статический: {np.mean(errors_static):.2f}°C")
    print(f"  Адаптивный:  {np.mean(errors_adaptive):.2f}°C")
    print(f"\nСтандартное отклонение ошибок:")
    print(f"  Статический: {np.std(errors_static):.2f}°C")
    print(f"  Адаптивный:  {np.std(errors_adaptive):.2f}°C")
    print(f"\nДоля ошибок в пределах ±2°C:")
    print(f"  Статический: {np.mean(np.abs(errors_static) <= 2) * 100:.1f}%")
    print(f"  Адаптивный:  {np.mean(np.abs(errors_adaptive) <= 2) * 100:.1f}%")

    print("\n" + "=" * 70)
    print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
    print("=" * 70)

    return {
        "mf_static": mf_static,
        "mf_adapted": mf_adapted,
        "metrics_static": metrics_static,
        "metrics_adaptive": metrics_adaptive,
        "errors_static": errors_static,
        "errors_adaptive": errors_adaptive,
        "training_history": trainer.history,
    }


def quick_forecast(
    mf_params: List[Tuple[float, float]], rule_consequents: np.ndarray, x_value: float
) -> float:
    """
    Быстрый прогноз для одного значения с использованием готовой модели

    Параметры:
    ----------
    mf_params : List[Tuple[float, float]]
        Параметры ФП
    rule_consequents : np.ndarray
        Константы правил
    x_value : float
        Входное значение

    Возвращает:
    -----------
    float
        Прогнозируемое значение
    """
    system = SugenoFuzzySystem(mf_params, rule_consequents)
    return system.predict(x_value)


if __name__ == "__main__":
    results = run_full_experiment(save_figures=True)
