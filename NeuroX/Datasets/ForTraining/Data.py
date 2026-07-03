import os
import pandas as pd
from mutagen.mp3 import MP3

# Полный путь к CSV-файлу
csv_file_path = 'Allabels.csv'

# Путь к папке с аудиофайлами
audio_files_path = 'train'

# Читаем CSV-файл
df = pd.read_csv(csv_file_path, header=None, names=['filename', 'label'])

# Функция для получения продолжительности аудиофайла
def get_audio_duration(file_path):
    audio = MP3(file_path)
    return audio.info.length  # продолжительность в секундах

# Добавляем продолжительность аудиофайлов в DataFrame
df['duration'] = df['filename'].apply(lambda x: get_audio_duration(os.path.join(audio_files_path, x)))

# Подсчитываем общий вес (длительность) каждого класса
class_weights = df.groupby('label')['duration'].sum()

# Сохраняем результаты в CSV
class_weights.to_csv('class.csv', header=['total_duration'])

print(f"Вес классов сохранен в 'class.csv'.")