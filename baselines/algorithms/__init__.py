"""Shared short-run overrides for learner tests and experiment manifests."""


def smoke_options(name):
    return {
        "ippo": {"batch_size": 4, "update_interval": 8, "epochs": 1},
        "idqn": {"batch_size": 4},
        "presslight": {"batch_size": 4, "learning_start": 3},
        "frap": {"batch_size": 4, "learning_start": 3},
        "coordlight": {"epochs": 1},
        "coslight": {"epochs": 1, "minibatches": 1},
        "sociallight": {},
    }.get(name, {"epochs": 1, "batch_size": 4, "sample_size": 8})
