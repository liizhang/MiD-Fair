"""Public registries for the MidFair release."""

DATASETS = ("adult", "acs", "acsincome", "enem", "celeba")

MODELS = ("logistic", "1nn", "2nn", "resnet", "resnet50")
DOWNSTREAM_MODELS = ("same", *MODELS, "random_forest")

ALGORITHMS_MAPPING = {
    "erm": "ERM",
    "midfair": "midfair",
}

ALGORITHMS = tuple(ALGORITHMS_MAPPING)
