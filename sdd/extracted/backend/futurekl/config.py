from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FUTUREKL_")
    db_path: str = "futurekl.sqlite3"
    dtype: str = "bfloat16"
    max_queue: int = 20
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    code_version: str = "0.1.0"
