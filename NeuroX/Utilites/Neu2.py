import pandas as pd
import os
import shutil
from mutagen.mp3 import MP3

# Путь к CSV-файлу
csv_file_path = 'Allabels.csv'

# Путь к папке с аудиофайлами
audio_files_path = 'train'

# Путь к новой папке для перемещенных аудиофайлов
removed_audio_path = 'removed_train'
os.makedirs(removed_audio_path, exist_ok=True)

# Читаем CSV-файл
df = pd.read_csv(csv_file_path, header=None, names=['filename', 'label'])

# Функция для получения продолжительности аудиофайла
def get_audio_duration(file_path):
    audio = MP3(file_path)
    return audio.info.length  # продолжительность в секундах

# Добавляем продолжительность аудиофайлов в DataFrame
df['duration'] = df['filename'].apply(lambda x: get_audio_duration(os.path.join(audio_files_path, x)))

# Определяем количество файлов каждого класса
class_counts = df['label'].value_counts()
majority_class = class_counts.idxmax()  # класс с наибольшим количеством файлов
minority_class = class_counts.idxmin()  # класс с наименьшим количеством файлов

# Разница в количестве файлов
diff = class_counts[majority_class] - class_counts[minority_class]

# Сортируем файлы класса большинства по продолжительности (по возрастанию)
majority_class_files = df[df['label'] == majority_class].sort_values(by='duration')

# Выбираем файлы с наименьшей продолжительностью для удаления
files_to_remove = majority_class_files.head(diff)

# Создаем DataFrame для удаленных файлов
removed_files_df = pd.DataFrame(columns=['filename', 'label'])

# Перемещаем файлы и обновляем DataFrame
for index, row in files_to_remove.iterrows():
    src_file_path = os.path.join(audio_files_path, row['filename'])
    dest_file_path = os.path.join(removed_audio_path, row['filename'])
    if os.path.exists(src_file_path):
        shutil.move(src_file_path, dest_file_path)
        removed_files_df = pd.concat([removed_files_df, pd.DataFrame([row])])
    df = df.drop(index)

# Удаляем колонку с продолжительностью для обновленного CSV
df = df.drop(columns=['duration'])

# Сохраняем обновленный CSV-файл
df.to_csv(csv_file_path, index=False, header=False)

# Сохраняем CSV-файл для перемещенных файлов
removed_csv_file_path = os.path.join(removed_audio_path, 'RemovedLabels.csv')
removed_files_df = removed_files_df.drop(columns=['duration'])
removed_files_df.to_csv(removed_csv_file_path, index=False, header=False)

print(f"Перемещено {diff} файлов класса {majority_class}. CSV-файл обновлен. Создана новая папка для удаленных файлов с отдельным CSV-файлом.")