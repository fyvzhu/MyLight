"""Grid adapters. Keep the two tensor backends lazy and independent."""

DEFAULTS = {
    "sociallight": {
        "budget": 22500,  # 45,000 worker episodes at the upstream parallelism
        "unit": "episodes",
        "workers": 2,
        "validation_interval": 250,
        "gamma": 0.95,
        "beta": 0.8,
        "lr": 1e-5,
        "grad_clip": 100.0,
        "entropy_weight": 0.0005,
        "q_weight": 0.04,
        "neighbor_factor": 1.0,
    },
    "coordlight": {
        "budget": 20000,
        "unit": "episodes",
        "workers": 4,
        "validation_interval": 100,
        "gamma": 0.98,
        "gae_lambda": 0.95,
        "actor_lr": 1e-4,
        "critic_lr": 3e-4,
        "grad_clip": 15.0,
        "epochs": 5,
        "clip": 0.2,
        "entropy_weight": 0.3,
        "value_weight": 0.5,
        "prediction_weight": 0.003,
    },
    "coslight": {
        "budget": 1000000,
        "unit": "steps",
        "workers": 2,
        "validation_interval": 10000,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "actor_lr": 5e-4,
        "critic_lr": 5e-5,
        "grad_clip": 10.0,
        "epochs": 10,
        "minibatches": 4,
        "chunk_length": 10,
        "clip": 0.2,
        "entropy_weight": 0.01,
        "collaborators": 1,
        "kl_weight": 0.1,
        "huber_delta": 10.0,
    },
}


def Agent(algorithm: str, config: dict, seed: int):
    if algorithm == "sociallight":
        from .sociallight import SocialLight

        return SocialLight(config, seed)
    if algorithm == "coordlight":
        from .coordlight import CoordLight

        return CoordLight(config, seed)
    from .coslight import CoSLight

    return CoSLight(config, seed)
