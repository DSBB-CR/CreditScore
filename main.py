from models.training import training_all_models
from API.main import app
import uvicorn


if __name__ == "__main__":
    training_all_models()
    uvicorn.run(app, host="127.0.0.1", port=8080)
