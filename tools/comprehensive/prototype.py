"""Standalone B1/B2 score maps using only frozen features and normal prototypes."""
from vicad_refinement.model import normalize, weighted_lights
from vicad_syn.uncertainty.signals import squared_distance


def score_prototype(features, prototypes, *, last_layer=False):
    per_layer = squared_distance(normalize(features), prototypes)
    score = per_layer[:, :, -1] if last_layer else per_layer.mean(2)
    return weighted_lights(score, None, None, "equal", 0.25)
