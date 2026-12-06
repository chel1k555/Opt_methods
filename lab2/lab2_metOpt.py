import argparse
import heapq
import time

import matplotlib.pyplot as plt
import sympy as sp


def parse_function(text):
    x = sp.Symbol("x", real=True)
    formula = text.split("=", 1)[-1].strip().replace(",", ".").replace("^", "**")
    expression = sp.sympify(formula, locals={"x": x, "e": sp.E})
    return sp.lambdify(x, expression, "math")


def interval(left, right, lipschitz):
    x_left, y_left = left
    x_right, y_right = right
    width = x_right - x_left
    crossing = x_left + (width + (y_left - y_right) / lipschitz) / 2
    candidate = max(x_left, min(x_right, crossing))
    lower = max(y_left - lipschitz * (candidate - x_left),
                y_right - lipschitz * (x_right - candidate))
    return lower, candidate, left, right


def piyavsky(f, left, right, eps, lipschitz, max_iterations=10_000):
    intervals = [interval(left, right, lipschitz)]
    samples = [left, right]
    best = min(samples, key=lambda point: point[1])

    while True:
        lower, candidate, left, right = intervals[0]
        if best[1] - lower <= eps:
            status = None
            break
        if len(samples) - 2 == max_iterations:
            status = "достигнут предел итераций"
            break
        if not left[0] < candidate < right[0]:
            candidate = left[0] + (right[0] - left[0]) / 2
        if not left[0] < candidate < right[0]:
            status = "достигнут предел численной точности"
            break

        point = candidate, f(candidate)
        samples.append(point)
        best = min(best, point, key=lambda sample: sample[1])

        slope = max(abs(p[1] - point[1]) / abs(p[0] - point[0]) for p in (left, right))
        if slope > lipschitz:
            lipschitz = 1.1 * slope
            ordered = sorted(samples)
            intervals = [interval(p, q, lipschitz) for p, q in zip(ordered, ordered[1:])]
            heapq.heapify(intervals)
        else:
            heapq.heappop(intervals)
            heapq.heappush(intervals, interval(left, point, lipschitz))
            heapq.heappush(intervals, interval(point, right, lipschitz))

    envelope = [min(samples)]
    for lower, candidate, left, right in sorted(intervals, key=lambda item: item[2][0]):
        if left[0] < candidate < right[0]:
            envelope.append((candidate, lower))
        envelope.append(right)
    return best, samples, envelope, status


def main():
    parser = argparse.ArgumentParser(description="Поиск минимума методом Пиявского")
    args = parser.parse_args()

    f = parse_function(input("Функция f(x): "))
    a, b, eps = map(float, input("a b eps через пробел: ").replace(",", ".").split())

    start = time.perf_counter()
    grid = sorted({a, b, *(a + (b - a) * (i / 1000) for i in range(1, 1000))})
    values = [f(t) for t in grid]
    slopes = (abs(v - u) / (right - left)
              for left, right, u, v in zip(grid, grid[1:], values, values[1:]))
    lipschitz = 1.1 * max(slopes) or 1.0
    left, right = (a, values[0]), (b, values[-1])
    best, samples, envelope, status = piyavsky(f, left, right, eps, lipschitz)
    elapsed = time.perf_counter() - start

    print(f"Аргумент минимума: x ≈ {best[0]:.10g}")
    print(f"Значение минимума: f(x) ≈ {best[1]:.10g}")
    print(f"Число итераций: {len(samples) - 2}")
    print(f"Время расчёта: {elapsed:.6f} с")
    if status:
        print(f"Критерий остановки не достигнут: {status}")

    initial_y, initial_x, _, _ = interval(left, right, lipschitz)
    plt.plot(grid, values, label="f(x)")
    plt.plot(*zip(left, (initial_x, initial_y), right), ":", color="gray",
             label="Первая ломаная")
    plt.plot(*zip(*envelope), "--", label="Итоговая ломаная")
    plt.scatter(*zip(*samples), s=12, label="Точки поиска")
    plt.scatter(*best, marker="o", s=40, color="crimson", label="Найденный минимум")
    plt.title("Метод Пиявского")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.close()
    return int(status is not None)


if __name__ == "__main__":
    raise SystemExit(main())
