"""ЛР №6: частотная фильтрация временного ряда.

Используются бинарные ряды из ЛР №3 (RR-интервалы сердечного ритма).
Реализация фильтра — через scipy.signal (Butterworth + filtfilt).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

BASE = Path(__file__).parent
FIG_DIR = BASE / "figures"
LAB3_DATA = BASE.parent / "3lab_ADTR" / "data" / "lab3_data2.txt"

CONDITIONS = [
    ("nothing", "Ничего"),
    ("aggressive", "Агрессивная"),
    ("white_noise", "Белый шум"),
    ("classical", "Классическая"),
    ("rhythmic", "Ритмичная"),
]

FILTER_VARIANTS: dict[int, tuple[str, str]] = {
    1: ("band", "Полосовой фильтр (ПФ)"),
    2: ("low", "Фильтр нижних частот (ФНЧ)"),
    3: ("high", "Фильтр верхних частот (ФВЧ)"),
    4: ("bandstop", "Режекторный фильтр (РЖ)"),
}


@dataclass(frozen=True)
class FilterConfig:
    variant: int
    order: int
    fs: float
    cutoff_hz: float | None = None
    band_hz: tuple[float, float] | None = None


def read_rr_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Файл данных не найден: {path}\n"
            "Положите файл ЛР №3 в 3lab_ADTR/data/lab3_data2.txt "
            "или укажите путь через --input."
        )

    raw = pd.read_csv(path, sep=None, engine="python", header=None)
    numeric = raw.apply(
        lambda column: pd.to_numeric(
            column.astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
    )
    numeric = numeric.dropna(axis=0, how="all").dropna(axis=1, how="all")
    numeric = numeric.iloc[:, : len(CONDITIONS)].copy()
    numeric.columns = [label for _, label in CONDITIONS]
    return numeric


def rr_to_binary_series(rr_ms: pd.Series, dt: float) -> tuple[np.ndarray, np.ndarray]:
    intervals = rr_ms.dropna().to_numpy(dtype=float)
    intervals = intervals[intervals > 0]
    beat_times = np.cumsum(intervals) / 1000.0

    if len(beat_times) == 0:
        return np.array([]), np.array([])

    time_grid = np.arange(0, beat_times[-1] + dt, dt)
    binary = np.zeros_like(time_grid, dtype=float)
    beat_indices = np.clip(np.rint(beat_times / dt).astype(int), 0, len(binary) - 1)
    binary[beat_indices] = 1.0
    return time_grid, binary


def design_filter(config: FilterConfig) -> tuple[np.ndarray, np.ndarray]:
    """Создаёт коэффициенты IIR-фильтра Баттерворта.

    scipy.signal.butter:
      N      — порядок фильтра (крутизна спада АЧХ);
      Wn     — граничная частота (Гц) или полоса [f1, f2];
      btype  — тип: low / high / band / bandstop;
      analog — False для цифрового фильтра;
      fs     — частота дискретизации, Гц;
      output — 'ba': числитель b и знаменатель a передаточной функции.
    """
    variant = config.variant
    if variant == 2:
        if config.cutoff_hz is None:
            raise ValueError("Для ФНЧ нужен параметр --cutoff.")
        b, a = signal.butter(
            config.order,
            config.cutoff_hz,
            btype="low",
            analog=False,
            fs=config.fs,
            output="ba",
        )
        return b, a

    if variant == 3:
        if config.cutoff_hz is None:
            raise ValueError("Для ФВЧ нужен параметр --cutoff.")
        b, a = signal.butter(
            config.order,
            config.cutoff_hz,
            btype="high",
            analog=False,
            fs=config.fs,
            output="ba",
        )
        return b, a

    if variant in (1, 4):
        if config.band_hz is None:
            raise ValueError("Для полосового/режекторного фильтра нужен --band f1 f2.")
        low, high = config.band_hz
        btype = "band" if variant == 1 else "bandstop"
        b, a = signal.butter(
            config.order,
            [low, high],
            btype=btype,
            analog=False,
            fs=config.fs,
            output="ba",
        )
        return b, a

    raise ValueError(f"Неизвестный вариант фильтра: {variant}")


def apply_filter(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Нулефазовая фильтрация: filtfilt прогоняет сигнал вперёд и назад."""
    if len(x) < 3 * max(len(a), len(b)):
        pad = 3 * max(len(a), len(b)) - len(x) + 1
        x = np.pad(x, (0, pad), mode="edge")
        filtered = signal.filtfilt(b, a, x)
        return filtered[: len(x) - pad]
    return signal.filtfilt(b, a, x)


def compute_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amplitude = np.abs(np.fft.rfft(x - np.mean(x))) / n
    return freqs, amplitude


def plot_filter_response(
    b: np.ndarray,
    a: np.ndarray,
    fs: float,
    title: str,
    output_path: Path,
) -> None:
    """АЧХ и ФЧХ фильтра через scipy.signal.freqz."""
    w, h = signal.freqz(b, a, worN=2048, fs=fs)
    magnitude_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    phase_deg = np.unwrap(np.angle(h)) * 180 / np.pi

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(w, magnitude_db, color="tab:blue", linewidth=1.8)
    axes[0].set_ylabel("Амплитуда, дБ")
    axes[0].set_title(f"АЧХ: {title}")
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(-3, color="red", linestyle="--", linewidth=1, label="-3 дБ")
    axes[0].legend(loc="best")

    axes[1].plot(w, phase_deg, color="tab:orange", linewidth=1.8)
    axes[1].set_xlabel("Частота, Гц")
    axes[1].set_ylabel("Фаза, град")
    axes[1].set_title("ФЧХ")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_time_domain(
    time_grid: np.ndarray,
    original: np.ndarray,
    filtered: np.ndarray,
    condition: str,
    filter_title: str,
    output_path: Path,
    max_seconds: float = 60.0,
) -> None:
    mask = time_grid <= max_seconds
    t = time_grid[mask]
    y0 = original[mask]
    y1 = filtered[mask]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(t, y0, color="gray", alpha=0.55, linewidth=1.0, label="Исходный сигнал")
    ax.plot(t, y1, color="tab:red", linewidth=1.6, label="После фильтрации")
    ax.set_title(f"{filter_title}: {condition}")
    ax.set_xlabel("Время, сек")
    ax.set_ylabel("Амплитуда")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_spectrum_comparison(
    freqs_orig: np.ndarray,
    amp_orig: np.ndarray,
    freqs_filt: np.ndarray,
    amp_filt: np.ndarray,
    condition: str,
    filter_title: str,
    output_path: Path,
    max_freq: float = 5.0,
) -> None:
    mask_orig = freqs_orig <= max_freq
    mask_filt = freqs_filt <= max_freq

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(
        freqs_orig[mask_orig],
        amp_orig[mask_orig],
        color="gray",
        alpha=0.7,
        linewidth=1.2,
        label="Исходный спектр",
    )
    ax.plot(
        freqs_filt[mask_filt],
        amp_filt[mask_filt],
        color="tab:green",
        linewidth=1.6,
        label="Спектр после фильтра",
    )
    ax.set_title(f"Спектр амплитуд: {condition}")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("|X(f)|")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def build_summary(
    condition: str,
    fs: float,
    original: np.ndarray,
    filtered: np.ndarray,
) -> dict[str, float | str]:
    residual = original - filtered
    return {
        "condition": condition,
        "fs_hz": fs,
        "samples": len(original),
        "duration_sec": round(len(original) / fs, 2),
        "mean_original": round(float(np.mean(original)), 6),
        "mean_filtered": round(float(np.mean(filtered)), 6),
        "std_original": round(float(np.std(original)), 6),
        "std_filtered": round(float(np.std(filtered)), 6),
        "rmse": round(float(np.sqrt(np.mean(residual**2))), 6),
    }


def describe_filter(config: FilterConfig) -> str:
    btype, title = FILTER_VARIANTS[config.variant]
    parts = [
        title,
        f"порядок N={config.order}",
        f"fs={config.fs:.2f} Гц",
    ]
    if config.cutoff_hz is not None:
        parts.append(f"граница Wn={config.cutoff_hz:.3f} Гц")
    if config.band_hz is not None:
        low, high = config.band_hz
        parts.append(f"полоса [{low:.3f}, {high:.3f}] Гц")
    return ", ".join(parts)


def default_config_for_variant(variant: int, fs: float) -> FilterConfig:
    """Параметры по умолчанию для демонстрации на сердечном ритме (~1.2 Гц)."""
    if variant == 1:
        return FilterConfig(variant=1, order=4, fs=fs, band_hz=(0.8, 1.6))
    if variant == 2:
        return FilterConfig(variant=2, order=4, fs=fs, cutoff_hz=1.0)
    if variant == 3:
        return FilterConfig(variant=3, order=4, fs=fs, cutoff_hz=0.5)
    if variant == 4:
        return FilterConfig(variant=4, order=4, fs=fs, band_hz=(0.9, 1.3))
    raise ValueError(f"Вариант должен быть 1-4, получено: {variant}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ЛР №6: фильтрация временного ряда")
    parser.add_argument(
        "--variant",
        type=int,
        default=2,
        help="Вариант фильтра по ТЗ: 1-ПФ, 2-ФНЧ, 3-ФВЧ, 4-РЖ. По умолчанию 2.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=LAB3_DATA,
        help="Путь к файлу RR-интервалов из ЛР №3.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.1,
        help="Шаг дискретизации бинарного ряда, сек (как в ЛР №3).",
    )
    parser.add_argument(
        "--order",
        type=int,
        default=4,
        help="Порядок фильтра Баттерворта (аргумент N в butter).",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=None,
        help="Граничная частота для ФНЧ/ФВЧ, Гц.",
    )
    parser.add_argument(
        "--band",
        type=float,
        nargs=2,
        metavar=("F1", "F2"),
        default=None,
        help="Полоса частот [f1, f2] для ПФ/РЖ, Гц.",
    )
    parser.add_argument(
        "--condition",
        type=str,
        default="Ничего",
        help="Колонка для детальных графиков (по умолчанию 'Ничего').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.variant not in FILTER_VARIANTS:
        raise ValueError(f"Вариант {args.variant} не поддерживается. Доступны: 1-4.")

    fs = 1.0 / args.dt
    config = default_config_for_variant(args.variant, fs)
    config = FilterConfig(
        variant=args.variant,
        order=args.order,
        fs=fs,
        cutoff_hz=args.cutoff if args.cutoff is not None else config.cutoff_hz,
        band_hz=tuple(args.band) if args.band is not None else config.band_hz,
    )

    DATA_DIR = BASE / "data"
    DATA_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    rr_data = read_rr_file(args.input)
    b, a = design_filter(config)
    filter_title = describe_filter(config)

    print(f"=== ЛР №6. {FILTER_VARIANTS[args.variant][1]} ===")
    print(filter_title)
    print("\nИспользуемые функции scipy.signal:")
    print("  butter(N, Wn, btype, analog=False, fs, output='ba') — расчёт коэффициентов")
    print("  filtfilt(b, a, x) — фильтрация без фазового сдвига")
    print("  freqz(b, a, worN, fs) — АЧХ и ФЧХ фильтра")
    print(f"\nКоэффициенты b (числитель): {np.array2string(b, precision=6)}")
    print(f"Коэффициенты a (знаменатель): {np.array2string(a, precision=6)}")

    plot_filter_response(b, a, fs, filter_title, FIG_DIR / "filter_response.png")

    summary_rows: list[dict[str, float | str]] = []
    detail_done = False

    for _, label in CONDITIONS:
        time_grid, binary = rr_to_binary_series(rr_data[label], args.dt)
        if len(binary) == 0:
            continue

        filtered = apply_filter(binary, b, a)
        summary_rows.append(build_summary(label, fs, binary, filtered))

        if label == args.condition:
            plot_time_domain(
                time_grid,
                binary,
                filtered,
                label,
                filter_title,
                FIG_DIR / "signal_time_domain.png",
            )
            freqs_o, amp_o = compute_spectrum(binary, fs)
            freqs_f, amp_f = compute_spectrum(filtered, fs)
            plot_spectrum_comparison(
                freqs_o,
                amp_o,
                freqs_f,
                amp_f,
                label,
                filter_title,
                FIG_DIR / "signal_spectrum.png",
            )
            detail_done = True

    if not detail_done:
        print(
            f"Предупреждение: колонка '{args.condition}' не найдена. "
            "Детальные графики построены для первой доступной колонке.",
            file=sys.stderr,
        )
        label = rr_data.columns[0]
        time_grid, binary = rr_to_binary_series(rr_data[label], args.dt)
        filtered = apply_filter(binary, b, a)
        plot_time_domain(
            time_grid,
            binary,
            filtered,
            label,
            filter_title,
            FIG_DIR / "signal_time_domain.png",
        )
        freqs_o, amp_o = compute_spectrum(binary, fs)
        freqs_f, amp_f = compute_spectrum(filtered, fs)
        plot_spectrum_comparison(
            freqs_o,
            amp_o,
            freqs_f,
            amp_f,
            label,
            filter_title,
            FIG_DIR / "signal_spectrum.png",
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = BASE / "summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"\nИсточник данных: {args.input}")
    print(f"Сводная таблица: {summary_path}")
    print("Графики:")
    print(f"  {FIG_DIR / 'filter_response.png'}")
    print(f"  {FIG_DIR / 'signal_time_domain.png'}")
    print(f"  {FIG_DIR / 'signal_spectrum.png'}")
    print("\nСводка по всем условиям:")
    print(summary_df.to_string(index=False))
    print("\nЛР №6 выполнена.")


if __name__ == "__main__":
    main()
