import sympy as sp
from itertools import combinations

x, y = sp.symbols("x y", real=True)
lam = sp.symbols("lambda", real=True)

f = x + y
constraints = [x**2+y**2-2]
variables = [x, y]
multipliers = [lam]

#лагранжиан
L = f + sum(a * h for a, h in zip(multipliers, constraints))

#система уравнений
equations = [sp.diff(L, v) for v in variables] + constraints
unknowns = variables + multipliers
print("Система")
for eq in equations:
    print(" ", eq, "= 0")
print(" ")

#якобиан
J = sp.Matrix(constraints).jacobian(variables)
m, n = J.shape
print("Якобиан ограничений")
sp.pprint(J)

maximal_minors = [J[:, cols].det() for cols in combinations(range(n), m)]

#точки где ранг якобиана меньше 1
singular_equations = constraints + maximal_minors
singular_solutions = sp.solve(
    singular_equations,
    variables,
    dict=True
)

print("\nДопустимые особые точки, где ранг якобиана ниже", m)
print(singular_solutions, "\n")

solutions = sp.solve(equations, unknowns, dict=True)

min_solution = min(solutions, key=lambda s: f.subs(s))
max_solution = max(solutions, key=lambda s: f.subs(s))

for number, solution in enumerate(solutions, start=1):
    point_subs = {v: solution[v] for v in variables}
    residuals = [sp.simplify(h.subs(point_subs)) for h in constraints]
    value = sp.simplify(f.subs(point_subs))

    print(f"Кандидат {number}")
    print("Решение:", solution)
    print("Невязки:", residuals)
    if value == f.subs(min_solution):
        print("Значение функции:", value, "-> минимум")
    else:
        print("Значение функции:", value, "-> максимум")
    
