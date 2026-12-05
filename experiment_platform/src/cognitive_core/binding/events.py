"""Wire framing only. Unknown string operations and out-of-domain integer IDs are scoreable."""

from ..errors import InvalidPayload

Event = tuple[str, int, int]
Output = tuple[int, int, int]


class FramingError(InvalidPayload):
    pass


def event(record: object) -> Event:
    if type(record) is not dict or set(record) != {"operation", "source", "target"}:
        raise FramingError("event requires exactly operation, source, target")
    op, s, t = record["operation"], record["source"], record["target"]
    if type(op) is not str or type(s) is not int or type(t) is not int:
        raise FramingError("event requires a string operation and two integer (not boolean) IDs")
    return op, s, t
