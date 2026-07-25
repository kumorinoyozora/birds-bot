import io
import logging

from telegram import Update
from telegram.ext import ApplicationBuilder, Application, ContextTypes
from telegram.ext import CommandHandler, MessageHandler, filters
from torch import nn
from ultralytics import YOLO

from bot.photo_pipeline import bird_identify, init_model
from config import Config
from utils.dataset import BirdsDataset


DETECTION_MODEL_PATH = Config.DETECTION_MODEL_PATH
DEVICE = Config.DEVICE
TOKEN = Config.TOKEN

logging.basicConfig(
    level=logging.INFO,
    datefmt="%H:%M:%S %d.%m.%Y",
    format="{asctime} - {name} - {levelname} - {message}",
    style="{"
)
logger = logging.getLogger(__name__)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_message(
        chat_id=update.effective_chat.id,
        text=f"Привет, {update.effective_user.first_name}!" +
        " Пришли мне фотографию птицы, и я попробую её распознать."
    )


async def startup(application: Application):
    classes = BirdsDataset.load_classes()

    classification_model: nn.Module = init_model(len(classes), DEVICE)
    detection_model = YOLO(DETECTION_MODEL_PATH).to(DEVICE)

    application.bot_data["detection_model"] = detection_model
    application.bot_data["classification_model"] = classification_model
    application.bot_data["classes"] = classes


async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    fileID = update.message.photo[-1].file_id
    file_info = await context.bot.get_file(fileID)

    buffer = io.BytesIO()

    # запись файла в буфер (оперативную память) 
    try:
        await file_info.download_to_memory(out=buffer) 
        buffer.seek(0) # возрат коретки для последующего чтения

        response = bird_identify(
            buffer,
            d_model=context.application.bot_data.get("detection_model"),
            c_model=context.application.bot_data.get("classification_model"),
            classes=context.application.bot_data.get("classes"),
        )
        # оформить ответ от пайплана и вернуть пользователю
        await context.bot.send_message(
            chat_id=update.effective_chat.id,
            text=response
        )

    except Exception as e: # надо подумать как лучше ограничение в 20 мб обработать и тд
        logger.error(e)


def main():
    application = ApplicationBuilder().token(TOKEN).post_init(startup).build()

    start_handler = CommandHandler("start", start)
    application.add_handler(start_handler)

    photo_handler = MessageHandler(filters.PHOTO, photo)
    application.add_handler(photo_handler)

    application.run_polling()


if __name__ == "__main__":
    main()