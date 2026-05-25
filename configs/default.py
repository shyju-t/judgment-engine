"""Default configuration for the Universal Judgment Engine."""

config = {
    "encoder": {
        "model_name": "paraphrase-MiniLM-L3-v2",
        "fp_dim": 384,
    },
    "judgment_engine": {
        "fp_dim": 384,
        "hidden_dim": 128,
        "max_classes": 256,
    },
    "retriever": {
        "top_k": 16,
    },
    "codebook": {
        "orthogonal_threshold": 0.25,
    },
    "training": {
        "num_episodes": 10000,
        "queries_per_episode": 32,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "log_interval": 100,
        "eval_interval": 1000,
        "checkpoint_interval": 2000,
    },
}
