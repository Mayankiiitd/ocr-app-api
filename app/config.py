import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY")
MODEL_PATH = os.getenv("MODEL_PATH", "model/best.pt")
GPU_ENABLED = os.getenv("GPU_ENABLED", "False").lower() == "true"