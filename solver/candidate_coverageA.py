"""Same blind search as hybridA with a wider danger gate and one more try."""

import candidate_hybridA as H


def recipe():
    spec = H.recipe()
    spec.name = "coverageA"
    spec.threshold = 0.045
    spec.tries = 3

    return spec


Policy = H.Policy
