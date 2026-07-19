from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://repomate:repomate@localhost:15432/repomate"
    redis_url: str = "redis://localhost:6379/0"

    openai_model: str = "gpt-4o-mini"
    openai_api_key: str=""

    # Latency tuning — see comments in agent/graph.py
    grade_skip_distance_threshold: float = 0.25  # below this cosine distance, skip the LLM grading call
    grade_max_tokens: int = 100
    answer_max_tokens: int = 500

    github_pat: str = ""


    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384  # matches all-MiniLM-L6-v2 output size

    hf_hub_offline: bool = False  # set true once the model is cached, to skip HF's network check entirely

    repo_clone_dir: str = "./data/repos"

    log_level: str = "INFO"  # set to "DEBUG" in .env to see per-chunk detail

    class Config:
        env_file = ".env"


settings = Settings()
