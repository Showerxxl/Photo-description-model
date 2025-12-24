import os
import io
import logging
import sys
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes
from telegram.error import Conflict, TimedOut, NetworkError
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image, ImageOps
import torch

# Настройка логирования
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Токен бота
BOT_TOKEN = "8558716730:AAFupF89Iz3WyoNCgn6stuTxfewCR5DbeO8"

# Загрузка модели
logger.info("Загрузка модели Qwen2-VL...")
model_name = "Qwen/Qwen2-VL-2B-Instruct"
processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_name, 
    dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
logger.info("Модель Qwen2-VL загружена успешно!")
model.eval()


def ensure_complete_text(text: str) -> str:
    """
    Проверяет, что текст не обрывается на полуслове или полуслове.
    Если обрывается, обрезает до последнего полного предложения.
    """
    if not text or len(text.strip()) == 0:
        return text
    
    text = text.strip()
    
    # Проверяем, заканчивается ли текст на знак завершения предложения
    sentence_endings = ['.', '!', '?', '…']
    
    # Если текст уже заканчивается на знак завершения предложения, возвращаем как есть
    if text[-1] in sentence_endings:
        return text
    
    # Ищем последнее полное предложение (заканчивающееся на . ! ? …)
    # Ищем с конца текста
    last_sentence_end = -1
    for i in range(len(text) - 1, -1, -1):
        if text[i] in sentence_endings:
            last_sentence_end = i
            break
    
    # Если нашли полное предложение, обрезаем до него
    if last_sentence_end >= 0:
        # Берем текст до конца предложения включительно
        complete_text = text[:last_sentence_end + 1].strip()
        
        # Проверяем, что это не слишком короткий обрезок (минимум 10 символов)
        if len(complete_text) >= 10:
            logger.info(f"Текст обрезан до полного предложения: {len(complete_text)} символов")
            return complete_text
    
    # Если не нашли полное предложение, ищем последнее полное слово
    # Удаляем последнее слово, если оно выглядит незавершенным
    words = text.split()
    if len(words) > 1:
        # Проверяем последнее слово - если оно слишком короткое или выглядит незавершенным
        last_word = words[-1]
        
        # Если последнее слово очень короткое (меньше 2 символов) или содержит дефис в конце,
        # это может быть незавершенное слово
        if len(last_word) < 2 or last_word.endswith('-'):
            # Убираем последнее слово
            complete_text = ' '.join(words[:-1]).strip()
            if len(complete_text) >= 10:
                logger.info(f"Текст обрезан до последнего полного слова: {len(complete_text)} символов")
                return complete_text
    
    # Если ничего не помогло, возвращаем исходный текст
    # (лучше показать незавершенный текст, чем пустой)
    return text


def preprocess_image(image: Image.Image, max_side: int = 1024) -> Image.Image:
    """
    Приводит изображение к RGB, выравнивает EXIF-ориентацию и уменьшает длинную сторону до max_side,
    чтобы снизить нагрузку на память и ускорить инференс.
    """
    image = ImageOps.exif_transpose(image)
    if image.mode != 'RGB':
        image = image.convert('RGB')

    if max(image.size) > max_side:
        resized = image.copy()
        resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        logger.info(f"Изображение уменьшено: было {image.size}, стало {resized.size}")
        return resized

    return image


async def analyze_profile(images: list) -> str:
    """
    Анализирует ТОЛЬКО первое фото, генерируя короткую оценочную рецензию от лица мопса Монти.
    Если передано несколько фото, анализируется только первое.
    """
    try:
        # Проверяем наличие изображений
        if not images or len(images) == 0:
            logger.warning("Нет изображений для анализа")
            return "Гав! 🐶 Монти не видит фото в анкете. Пришли фото, чтобы Монти мог оценить!"
        
        # Явно берем ТОЛЬКО первое фото, даже если передано несколько
        if len(images) > 1:
            logger.info(f"Получено {len(images)} фото, анализируется только первое")
        
        # Берем первое фото и уменьшаем его, чтобы сэкономить память/время
        image = preprocess_image(images[0])
        
        logger.info(f"Изображение: размер={image.size}, режим={image.mode}")
        
        # Qwen2-VL использует специальный формат сообщений
        # Анализируем ТОЛЬКО первое фото без описания
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                    },
                    {
                        "type": "text", 
                        "text": """Нужно обращаться к тому кто смотрит на это фото. Ты мопс Монти - острый на язык критик моды и стиля. Посмотри на фото и дай короткую саркастичную рецензию с острым юмором. Используй едкие шутки, иронию и остроумные замечания. Будь дерзким, но забавным. 1-2 коротких предложения."""
                    },
                ],
            }
        ]
        
        # Применяем chat template и подготавливаем inputs
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=[text],
            images=[image],
            return_tensors="pt"
        )
        
        # Перемещаем inputs на нужное устройство (автоматически определяем устройство модели)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        
        # Генерируем короткую оценочную рецензию
        # Получаем eos_token_id для правильного завершения генерации
        eos_token_id = processor.tokenizer.eos_token_id
        pad_token_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else eos_token_id
        
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=60,    # короче ответ → меньше токенов и памяти
                min_new_tokens=12,    # минимум 12 токенов
                temperature=0.95,     # выше температура → более креативные и острые шутки
                do_sample=True,
                top_p=0.92,          # чуть больше разнообразия
                repetition_penalty=1.15,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                length_penalty=1.05,  # мягкий штраф за длину
            )
        
        logger.info(f"Generated IDs shape: {generated_ids.shape}, input shape: {inputs['input_ids'].shape}")
        
        # Получаем длину входного промпта
        input_length = inputs['input_ids'].shape[1]
        
        # Берём только новые токены (всё что после входа)
        new_tokens = generated_ids[0, input_length:]
        
        # Декодируем только новые токены
        generated_text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
        # Логирование для отладки
        logger.info(f"Новых токенов: {len(new_tokens)}, длина текста: {len(generated_text)}")
        logger.info(f"Первые 150 символов: {generated_text[:150]}")
        
        # Если текст пустой или слишком короткий, пробуем другой способ
        if len(generated_text) < 10:
            logger.warning("Слишком короткая генерация, пробуем альтернативный метод")
            # Декодируем весь вывод
            full_text = processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            # Убираем промпт (всё до последней строки "Output in Russian.")
            if "Output in Russian." in full_text:
                parts = full_text.split("Output in Russian.", 1)
                if len(parts) > 1:
                    generated_text = parts[1].strip()
                else:
                    generated_text = full_text
            else:
                generated_text = full_text
        
        # Проверяем и исправляем незавершенный текст (обрыв на полуслове)
        generated_text = ensure_complete_text(generated_text)
        
        return generated_text if generated_text else "Гав! 🐶 Монти немного запутался, но анкета выглядит интересно! 7/10 лапок 🐾"
        
    except Exception as e:
        logger.error(f"Ошибка при анализе профиля: {e}", exc_info=True)
        return f"Гав-гав! 🐶 Монти споткнулся: {str(e)[:100]}"


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Обработчик сообщений с фото и текстом.
    Для медиа-групп анализируется только первое фото, остальные игнорируются.
    """
    message = update.message
    
    # Проверяем наличие фото
    if not message.photo:
        if not message.caption:
            await message.reply_text(
                "Гав! 🐶 Мопс Монти ждет анкету с фото и описанием!"
            )
        return
    
    # Обработка медиа-групп: анализируем только первое фото
    if message.media_group_id:
        # Инициализируем set для отслеживания обработанных медиа-групп
        if 'processed_media_groups' not in context.bot_data:
            context.bot_data['processed_media_groups'] = set()
        
        processed_groups = context.bot_data['processed_media_groups']
        
        # Если эта медиа-группа уже обработана, игнорируем сообщение
        if message.media_group_id in processed_groups:
            logger.info(f"Медиа-группа {message.media_group_id} уже обработана, игнорируем это фото")
            return
        
        # Ограничиваем размер set для предотвращения накопления памяти (максимум 1000 записей)
        if len(processed_groups) >= 1000:
            # Очищаем половину старых записей (удаляем первые 500)
            items_to_remove = list(processed_groups)[:500]
            processed_groups.difference_update(items_to_remove)
            logger.info(f"Очищено {len(items_to_remove)} старых записей медиа-групп")
        
        # Помечаем медиа-группу как обработанную
        processed_groups.add(message.media_group_id)
        logger.info(f"Обрабатывается первое фото из медиа-группы {message.media_group_id}")
    
    try:
        # Отправляем сообщение о начале обработки
        processing_msg = await message.reply_text("Гав-гав! 🐾 Монти анализирует анкету...")
        
        # Получаем ТОЛЬКО одно фото (лучшего качества из доступных размеров)
        images = []
        if message.photo:
            # message.photo содержит несколько размеров одного фото
            # Берем самый большой размер (последний в списке)
            photo = message.photo[-1]
            logger.info(f"Обрабатывается одно фото (размер файла: {photo.file_size} байт)")
            photo_file = await photo.get_file()
            photo_bytes = await photo_file.download_as_bytearray()
            image = Image.open(io.BytesIO(photo_bytes))
            images.append(image)
            logger.info("Фото загружено и готово к анализу")
        
        # Анализируем ТОЛЬКО первое фото
        review = await analyze_profile(images)
        
        # Отправляем результат
        await processing_msg.edit_text(f"🐶 *Рецензия мопса Монти:*\n\n{review}", parse_mode='Markdown')
        
    except Exception as e:
        logger.error(f"Ошибка при обработке сообщения: {e}", exc_info=True)
        await message.reply_text(
            f"Гав-гав! 😅 Монти споткнулся: {str(e)[:100]}"
        )


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Обработчик ошибок
    """
    logger.error(f"Exception while handling an update: {context.error}", exc_info=context.error)
    
    if isinstance(context.error, Conflict):
        logger.error("❌ Конфликт: другой экземпляр бота уже запущен. Завершаем работу.")
        logger.error("💡 Используйте './stop.sh' или 'pkill -f python.*bot.py' для остановки всех процессов бота.")
        # Используем os._exit для немедленного завершения даже в async функции
        os._exit(1)
    
    if isinstance(context.error, (TimedOut, NetworkError)):
        logger.warning(f"⚠️  Проблема с сетью: {context.error}. Продолжаем работу...")
        return


def main():
    """
    Запуск бота
    """
    # Проверяем, не запущен ли уже бот
    import subprocess
    result = subprocess.run(['pgrep', '-f', 'python.*bot.py'], 
                          capture_output=True, text=True)
    if result.returncode == 0:
        pids = result.stdout.strip().split('\n')
        current_pid = str(os.getpid())
        other_pids = [pid for pid in pids if pid != current_pid and pid]
        if other_pids:
            logger.warning(f"⚠️  Найдены другие процессы бота (PIDs: {', '.join(other_pids)})")
            logger.warning("⚠️  Это может вызвать конфликт. Остановите их: ./stop.sh или pkill -f 'python.*bot.py'")
            logger.info("Продолжаем запуск... Если возникнет конфликт, бот автоматически остановится.")
    
    # Создаем приложение
    application = Application.builder().token(BOT_TOKEN).build()
    
    # Добавляем обработчик ошибок
    application.add_error_handler(error_handler)
    
    # Обработчик для всех фото (одиночных и в группах)
    application.add_handler(
        MessageHandler(
            filters.PHOTO,
            handle_message
        )
    )
    
    # Запускаем бота
    logger.info("Бот запущен!")
    try:
        application.run_polling(
            allowed_updates=Update.ALL_TYPES,
            drop_pending_updates=True  # Пропускаем старые обновления при перезапуске
        )
    except Conflict as e:
        logger.error(f"Конфликт с другим экземпляром бота: {e}")
        logger.error("Остановите другие процессы бота: pkill -f 'python.*bot.py'")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Бот остановлен пользователем.")
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()

