"""Independent direct-relation join and Boolean adjacency-square formulations."""

from .events import Event, Output


class SetJoin:
    def __init__(self, capacity: int):
        self.domain = range(capacity)
        self.direct: set[tuple[int, int]] = set()

    def step(self, item: Event) -> Output:
        op, s, t = item
        if s not in self.domain or t not in self.domain:
            return 0, 0, 0
        if op == "add":
            self.direct.add((s, t))
        elif op == "remove":
            self.direct.discard((s, t))
        elif op == "query":
            outgoing = {b for a, b in self.direct if a == s}
            incoming = {a for a, b in self.direct if b == t}
            return 1, 1, int(not outgoing.isdisjoint(incoming))
        else:
            return 0, 0, 0
        return 1, 0, 0

    def edges(self) -> set[tuple[int, int]]:
        return self.direct.copy()


class MatrixWalk:
    def __init__(self, capacity: int):
        self.matrix = [[False] * capacity for _ in range(capacity)]

    def step(self, item: Event) -> Output:
        operation, row, column = item
        n = len(self.matrix)
        if operation not in ("add", "remove", "query") or not (0 <= row < n and 0 <= column < n):
            return 0, 0, 0
        if operation == "query":
            return 1, 1, int(any(self.matrix[row][k] and self.matrix[k][column] for k in range(n)))
        self.matrix[row][column] = operation == "add"
        return 1, 0, 0

    def edges(self) -> set[tuple[int, int]]:
        return {(i, j) for i, row in enumerate(self.matrix) for j, present in enumerate(row) if present}
