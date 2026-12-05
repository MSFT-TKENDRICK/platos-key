"""Exact rational examples, not sampled accuracy claims or a replacement for Vally."""

from fractions import Fraction


def _nat(value, name):
    if type(value) is not int or not 0 <= value <= 4096:
        raise ValueError(f"{name} must be an integer in 0..4096")
    return value


def capacity(*, bits, width, message_bits, bypass_bits):
    """Uniform full-message recovery; counts all bypass bits, not just latent width."""
    for name, value in locals().copy().items():
        _nat(value, name)
    available = bits * width + bypass_bits
    return Fraction(1, 2 ** max(0, message_bits - available))


def finite_error(lipschitz, local_error, initial, horizon):
    """Finite rational recurrence envelope, not an estimate of a model's premises."""
    _nat(horizon, "horizon")
    if any(type(x) not in (int, Fraction) or x < 0 for x in (lipschitz, local_error, initial)):
        raise ValueError("bounds require nonnegative exact integers or Fractions, not floats")
    result = Fraction(initial)
    for _ in range(horizon):
        result = lipschitz * result + local_error
    return result


def examples():
    # Four equiprobable points. Each retained x has one label of either sign.
    points = [(Fraction(x), Fraction(y), y) for x in (-1000, 1000) for y in (-1, 1)]
    total = sum(x*x + y*y for x, y, _ in points)
    retained = sum(x*x for x, _, _ in points)
    groups = {x: [label for a, _, label in points if a == x] for x, _, _ in points}
    correct = sum(max(labels.count(-1), labels.count(1)) for labels in groups.values())
    h, v, scale = (2, 3), (5, 7), Fraction(3, 2)
    rh, rv = (-h[1], h[0]), (-v[1], v[0])
    dot = lambda a, b: sum(x*y for x, y in zip(a, b, strict=True))
    return {
        "pca": {"points": [[str(x), str(y), label] for x, y, label in points],
                "retained_energy": str(retained / total),
                "best_projected_accuracy": str(Fraction(correct, len(points))),
                "scope": "four uniform points; top-1 PCA, any deterministic decoder of x only"},
        "dual": {"pairing": str(dot(h, v)),
                 "correct_pairing": str(dot([scale*x for x in rh], [x/scale for x in rv])),
                 "wrong_pairing": str(dot([scale*x for x in rh], [scale*x for x in rv])),
                 "activation_scale": str(scale), "covector_scale": str(1/scale)},
        "bypass": {"without_bypass": str(capacity(bits=1, width=0, message_bits=2, bypass_bits=0)),
                   "with_bypass": str(capacity(bits=1, width=0, message_bits=2, bypass_bits=2)),
                   "witness": "encode hidden memory as the original two-bit message; decoder reads it"},
        "finite_domain_rank": {"domain": "256 one-hot byte vectors",
                               "encoder": "row B=[0,1,...,255]",
                               "distinct_scalar_codes": len(set(range(256))),
                               "required_code_bits": 8,
                               "scope": "rank one is injective on this finite domain; not on all R^256"},
        "jacobian_cancellation": {"contexts": [-1, 1], "mean": 0,
                                  "square_of_mean": 0, "second_moment": 1},
        "wrong_transition_constant": {
            "teacher": "F(h)=0", "student": "Fhat(z)=2*z+1", "initial": 0, "steps": 3,
            "uniform_defect_on_teacher_states": 1,
            "incorrect_teacher_based_bound": str(finite_error(1, 1, 0, 3)),
            "student_based_bound_and_actual_error": str(finite_error(2, 1, 0, 3)),
            "scope": "L must bound the student over the whole error tube, not teacher-forced samples"},
        "valid_kernel_collision": {"encoder": [1, 0], "domain": [[0, -1], [0, 1]],
                                   "codes": [0, 0], "required_outputs": [-1, 1]},
        "unidentified_completion": {"anchors": [[1, 0]], "test": [0, 1],
                                    "maps": [[[1, 0], [0, 1]], [[1, 0], [0, -1]]],
                                    "test_images": [[0, 1], [0, -1]],
                                    "scope": "square orthogonal maps agreeing on calibration only"},
    }
