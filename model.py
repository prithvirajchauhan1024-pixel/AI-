"""Small statevector simulator and illustrative classical prediction head."""

import math
from numbers import Real


FEATURE_LIMITS = {
    "pregnancies": (0, 20),
    "glucose": (40, 300),
    "bloodPressure": (30, 200),
    "insulin": (0, 900),
    "bmi": (10, 80),
    "pedigree": (0, 3),
    "age": (18, 100),
}

QUBIT_COUNT = 4
PAIR_INDICES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def validate_features(features):
    if not isinstance(features, dict):
        raise TypeError("Provide the seven numeric feature values.")

    validated = {}
    for name, (minimum, maximum) in FEATURE_LIMITS.items():
        value = features.get(name)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a number from {minimum} to {maximum}.")
        try:
            numeric_value = float(value)
        except OverflowError:
            numeric_value = math.inf
        if not math.isfinite(numeric_value) or numeric_value < minimum or numeric_value > maximum:
            raise ValueError(f"{name} must be a number from {minimum} to {maximum}.")
        validated[name] = numeric_value
    return validated


def _scale(value, minimum, maximum):
    return max(-1.0, min(1.0, ((value - minimum) / (maximum - minimum)) * 2 - 1))


def _simulate_quantum_map(encoded_inputs):
    state = [0j] * (1 << QUBIT_COUNT)
    state[0] = 1 + 0j

    for qubit, theta in enumerate(encoded_inputs):
        cosine = math.cos(theta / 2)
        sine = math.sin(theta / 2)
        bit_mask = 1 << qubit
        for basis in range(len(state)):
            if basis & bit_mask:
                continue
            zero = state[basis]
            one = state[basis | bit_mask]
            state[basis] = cosine * zero - sine * one
            state[basis | bit_mask] = sine * zero + cosine * one

    for first, second in PAIR_INDICES:
        angle = encoded_inputs[first] * encoded_inputs[second]
        for basis in range(len(state)):
            parity = 1 if ((basis >> first) & 1) == ((basis >> second) & 1) else -1
            state[basis] *= complex(math.cos(angle * parity / 2), -math.sin(angle * parity / 2))

    inverse_sqrt_two = 1 / math.sqrt(2)
    for qubit in range(QUBIT_COUNT):
        bit_mask = 1 << qubit
        for basis in range(len(state)):
            if basis & bit_mask:
                continue
            zero = state[basis]
            one = state[basis | bit_mask]
            state[basis] = (zero + one) * inverse_sqrt_two
            state[basis | bit_mask] = (zero - one) * inverse_sqrt_two

    z = [0.0] * QUBIT_COUNT
    zz = [0.0] * len(PAIR_INDICES)
    for basis, amplitude in enumerate(state):
        probability = amplitude.real**2 + amplitude.imag**2
        for qubit in range(QUBIT_COUNT):
            z[qubit] += (-1 if (basis >> qubit) & 1 else 1) * probability
        for pair_index, (first, second) in enumerate(PAIR_INDICES):
            parity = 1 if ((basis >> first) & 1) == ((basis >> second) & 1) else -1
            zz[pair_index] += parity * probability

    return {"z": z, "zz": zz}


def _js_round(value, digits):
    factor = 10**digits
    return math.floor(value * factor + 0.5) / factor


def _sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)


def predict(features):
    input_features = validate_features(features)
    scaled = {
        "pregnancies": _scale(input_features["pregnancies"], 0, 20),
        "glucose": _scale(input_features["glucose"], 40, 300),
        "bloodPressure": _scale(input_features["bloodPressure"], 30, 200),
        "insulin": _scale(input_features["insulin"], 0, 900),
        "bmi": _scale(input_features["bmi"], 10, 80),
        "pedigree": _scale(input_features["pedigree"], 0, 3),
        "age": _scale(input_features["age"], 18, 100),
    }
    encoded = [
        scaled["glucose"],
        scaled["bmi"],
        scaled["age"],
        scaled["pregnancies"],
    ]
    encoded = [value * math.pi / 2 for value in encoded]
    quantum_features = _simulate_quantum_map(encoded)

    # Illustrative fixed weights only; this head has not been trained or validated.
    classical_weights = {
        "bias": -0.75,
        "pregnancies": 0.4,
        "glucose": 2.4,
        "bloodPressure": 0.2,
        "insulin": 0.15,
        "bmi": 1.15,
        "pedigree": 0.25,
        "age": 0.55,
    }
    quantum_weights = {
        "z": [0.2, 0.16, 0.12, 0.08],
        "zz": [0.08, -0.05, 0.04, 0.06, -0.03, 0.05],
    }
    classical_logit = classical_weights["bias"] + sum(
        scaled[name] * weight
        for name, weight in classical_weights.items()
        if name != "bias"
    )
    quantum_logit = sum(
        value * quantum_weights["z"][index]
        for index, value in enumerate(quantum_features["z"])
    ) + sum(
        value * quantum_weights["zz"][index]
        for index, value in enumerate(quantum_features["zz"])
    )
    score = _sigmoid(classical_logit + quantum_logit)

    return {
        "score": _js_round(score, 3),
        "output": "Higher demo score" if score >= 0.5 else "Lower demo score",
        "quantumFeatures": {
            "z": [_js_round(value, 4) for value in quantum_features["z"]],
            "zz": [_js_round(value, 4) for value in quantum_features["zz"]],
        },
        "model": {
            "qubits": QUBIT_COUNT,
            "statevectorAmplitudes": 1 << QUBIT_COUNT,
            "classicalFeatures": len(FEATURE_LIMITS),
            "status": "illustrative-untrained",
        },
    }
