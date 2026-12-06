from fractions import Fraction


def pivot(table, basis, row, column):
    divisor = table[row][column]
    table[row] = [value / divisor for value in table[row]]
    for i, current in enumerate(table):
        if i != row and current[column] != 0:
            multiplier = current[column]
            table[i] = [a - multiplier * b for a, b in zip(current, table[row])]
    basis[row] = column


def maximize(table, basis, costs):
    table[-1] = [-cost for cost in costs] + [Fraction(0)]
    for i, basic in enumerate(basis):
        cost = costs[basic]
        if cost:
            table[-1] = [a + cost * b for a, b in zip(table[-1], table[i])]

    while True:
        entering = next((j for j, value in enumerate(table[-1][:-1]) if value < 0), None)
        if entering is None:
            return True

        candidates = [
            (table[i][-1] / table[i][entering], basic, i)
            for i, basic in enumerate(basis)
            if table[i][entering] > 0
        ]
        if not candidates:
            return False

        _, _, row = min(candidates)
        pivot(table, basis, row, entering)


def solve(objective, constraints, direction="max", signs=None):
    objective = [Fraction(value) for value in objective]
    if signs is None:
        signs = ["+"] * len(objective)

    columns = []
    for i, sign in enumerate(signs):
        if sign in ("+", "*"):
            columns.append((i, 1))
        if sign in ("-", "*"):
            columns.append((i, -1))

    table = []
    relations = []
    reverse = {"<=": ">=", ">=": "<=", "=": "="}
    for coefficients, relation, right_side in constraints:
        values = [Fraction(value) for value in coefficients]
        right_side = Fraction(right_side)
        if right_side < 0:
            values = [-value for value in values]
            right_side = -right_side
            relation = reverse[relation]
        table.append([values[i] * sign for i, sign in columns] + [right_side])
        relations.append(relation)

    basis = []
    artificial = set()
    column_count = len(columns)
    for i, relation in enumerate(relations):
        if relation in ("<=", ">="):
            coefficient = 1 if relation == "<=" else -1
            for j, row in enumerate(table):
                row.insert(-1, Fraction(coefficient if i == j else 0))
            column_count += 1
        if relation in (">=", "="):
            artificial.add(column_count)
            for j, row in enumerate(table):
                row.insert(-1, Fraction(int(i == j)))
            column_count += 1
        basis.append(column_count - 1)

    table.append([])

    if artificial:
        costs = [Fraction(-int(j in artificial)) for j in range(column_count)]
        maximize(table, basis, costs)
        if table[-1][-1] != 0:
            return "infeasible", None, None

        keep = [j for j in range(column_count) if j not in artificial]
        for i in range(len(basis) - 1, -1, -1):
            if basis[i] not in artificial:
                continue
            replacement = next((j for j in keep if table[i][j] != 0), None)
            if replacement is None:
                del table[i]
                del basis[i]
            else:
                pivot(table, basis, i, replacement)

        new_index = {old: new for new, old in enumerate(keep)}
        table = [[row[j] for j in keep] + [row[-1]] for row in table]
        basis = [new_index[j] for j in basis]
        column_count = len(keep)

    factor = 1 if direction == "max" else -1
    costs = [factor * sign * objective[i] for i, sign in columns]
    costs.extend([Fraction(0)] * (column_count - len(costs)))
    if not maximize(table, basis, costs):
        return "unbounded", None, None

    point = [Fraction(0)] * len(objective)
    for i, column in enumerate(basis):
        if column < len(columns):
            original, sign = columns[column]
            point[original] += sign * table[i][-1]
    return "optimal", point, sum(cost * value for cost, value in zip(objective, point))


if __name__ == "__main__":
    direction = "max"
    signs = None

    objective = [ 2,  3,  1,  4]
    data = [
        (  1,  1,  1,  1, "<=", 10),
        (  2,  1, -1,  1,  "=",  8),
        (  0,  1,  2,  1, ">=",  5),
    ]

    constraints = [(row[:-2], row[-2], row[-1]) for row in data]
    status, point, value = solve(objective, constraints, direction, signs)
    if status == "optimal":
        print("Оптимальная точка:", "(" + ", ".join(map(str, point)) + ")")
        print("Значение целевой функции:", value)
    elif status == "infeasible":
        print("Допустимых решений нет.")
    else:
        bound = "сверху" if direction == "max" else "снизу"
        print(f"Целевая функция не ограничена {bound}.")
