import os
import dotenv

import torch


dotenv.load_dotenv(".env")

class Config:
    DETECTION_MODEL_PATH = os.path.abspath("./models/yolov8m.pt")
    CLASSIFICATION_MODEL_PATH = os.path.abspath("./models/tf_efficientnet_b0_state_1.pt")
    CLASSES_PATH = os.path.abspath("./variables/classes.pkl")

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    TOKEN = os.environ.get("BOT_TOKEN")