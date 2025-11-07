from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Twilio
    TWILIO_ACCOUNT_SID: str
    TWILIO_AUTH_TOKEN: str
    TWILIO_PHONE_NUMBER: str 
    
    # ElevenLabs
    ELEVEN_LABS_API: str
    VOICE_ID: str
    MODEL_ID: str
    OUTPUT_FORMAT: str
    TTS_PROVIDER: str
    
    # Gemini
    GEMINI_API_KEY: str
    GEMINI_MODEL_NAME: str 

    # Embedding model
    EMBEDDING_MODEL_NAME: str

    # Vector Store
    VS_DB_NAME: str
    VS_DB_USER: str
    VS_DB_PASSWORD: str
    VS_DB_HOST: str
    VS_DB_PORT: str

    # App 
    HOST: str 
    PORT: str 
    
    model_config = SettingsConfigDict(
        env_file="config.env",
        env_file_encoding="utf-8"
    )


settings = Settings()
