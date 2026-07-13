from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://repomate:repomate@localhost:15432/repomate"
    redis_url: str = "redis://localhost:6379/0"

    anthropic_api_key: str = ""
    github_pat: str = ""

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384  # matches all-MiniLM-L6-v2 output size

    repo_clone_dir: str = "./data/repos"

    log_level: str = "INFO"  # set to "DEBUG" in .env to see per-chunk detail

    class Config:
        env_file = ".env"


settings = Settings()
