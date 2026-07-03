import pandas as pd
import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

# ÐŸÑƒÑ‚ÑŒ Ðº CSV-Ñ„Ð°Ð¹Ð»Ñƒ
csv_file_path = BASE_DIR / 'Datasets' / 'ForTraining' / 'Allabels.csv'

# ÐŸÑƒÑ‚ÑŒ Ðº Ð¿Ð°Ð¿ÐºÐµ Ñ Ð°ÑƒÐ´Ð¸Ð¾Ñ„Ð°Ð¹Ð»Ð°Ð¼Ð¸
audio_files_path = BASE_DIR / 'Datasets' / 'ForTraining' / 'train'

# ÐŸÑƒÑ‚ÑŒ Ðº Ð½Ð¾Ð²Ð¾Ð¹ Ð¿Ð°Ð¿ÐºÐµ Ð´Ð»Ñ Ð¿ÐµÑ€ÐµÐ¼ÐµÑ‰ÐµÐ½Ð½Ñ‹Ñ… Ð°ÑƒÐ´Ð¸Ð¾Ñ„Ð°Ð¹Ð»Ð¾Ð²
removed_audio_path = BASE_DIR / 'Datasets' / 'ForTraining' / 'removed_audio'
os.makedirs(removed_audio_path, exist_ok=True)

# Ð§Ð¸Ñ‚Ð°ÐµÐ¼ CSV-Ñ„Ð°Ð¹Ð»
df = pd.read_csv(csv_file_path, header=None, names=['filename', 'label'])

# ÐžÐ¿Ñ€ÐµÐ´ÐµÐ»ÑÐµÐ¼ ÐºÐ¾Ð»Ð¸Ñ‡ÐµÑÑ‚Ð²Ð¾ Ñ„Ð°Ð¹Ð»Ð¾Ð² ÐºÐ°Ð¶Ð´Ð¾Ð³Ð¾ ÐºÐ»Ð°ÑÑÐ°
class_counts = df['label'].value_counts()
majority_class = class_counts.idxmax()  # ÐºÐ»Ð°ÑÑ Ñ Ð½Ð°Ð¸Ð±Ð¾Ð»ÑŒÑˆÐ¸Ð¼ ÐºÐ¾Ð»Ð¸Ñ‡ÐµÑÑ‚Ð²Ð¾Ð¼ Ñ„Ð°Ð¹Ð»Ð¾Ð²
minority_class = class_counts.idxmin()  # ÐºÐ»Ð°ÑÑ Ñ Ð½Ð°Ð¸Ð¼ÐµÐ½ÑŒÑˆÐ¸Ð¼ ÐºÐ¾Ð»Ð¸Ñ‡ÐµÑÑ‚Ð²Ð¾Ð¼ Ñ„Ð°Ð¹Ð»Ð¾Ð²

# Ð Ð°Ð·Ð½Ð¸Ñ†Ð° Ð² ÐºÐ¾Ð»Ð¸Ñ‡ÐµÑÑ‚Ð²Ðµ Ñ„Ð°Ð¹Ð»Ð¾Ð²
diff = class_counts[majority_class] - class_counts[minority_class]

# Ð’Ñ‹Ð±Ð¸Ñ€Ð°ÐµÐ¼ ÑÐ»ÑƒÑ‡Ð°Ð¹Ð½Ñ‹Ðµ Ñ„Ð°Ð¹Ð»Ñ‹ Ð´Ð»Ñ ÑƒÐ´Ð°Ð»ÐµÐ½Ð¸Ñ
files_to_remove = df[df['label'] == majority_class].sample(diff, random_state=42)

# Ð¡Ð¾Ð·Ð´Ð°ÐµÐ¼ DataFrame Ð´Ð»Ñ ÑƒÐ´Ð°Ð»ÐµÐ½Ð½Ñ‹Ñ… Ñ„Ð°Ð¹Ð»Ð¾Ð²
removed_files_df = pd.DataFrame(columns=['filename', 'label'])

# ÐŸÐµÑ€ÐµÐ¼ÐµÑ‰Ð°ÐµÐ¼ Ñ„Ð°Ð¹Ð»Ñ‹ Ð¸ Ð¾Ð±Ð½Ð¾Ð²Ð»ÑÐµÐ¼ DataFrame
for index, row in files_to_remove.iterrows():
    src_file_path = os.path.join(audio_files_path, row['filename'])
    dest_file_path = os.path.join(removed_audio_path, row['filename'])
    if os.path.exists(src_file_path):
        shutil.move(src_file_path, dest_file_path)
        removed_files_df = pd.concat([removed_files_df, pd.DataFrame([row])])
    df = df.drop(index)

# Ð¡Ð¾Ñ…Ñ€Ð°Ð½ÑÐµÐ¼ Ð¾Ð±Ð½Ð¾Ð²Ð»ÐµÐ½Ð½Ñ‹Ð¹ CSV-Ñ„Ð°Ð¹Ð»
df.to_csv(csv_file_path, index=False, header=False)

# Ð¡Ð¾Ñ…Ñ€Ð°Ð½ÑÐµÐ¼ CSV-Ñ„Ð°Ð¹Ð» Ð´Ð»Ñ Ð¿ÐµÑ€ÐµÐ¼ÐµÑ‰ÐµÐ½Ð½Ñ‹Ñ… Ñ„Ð°Ð¹Ð»Ð¾Ð²
removed_csv_file_path = os.path.join(removed_audio_path, 'RemovedLabels.csv')
removed_files_df.to_csv(removed_csv_file_path, index=False, header=False)

print(f"ÐŸÐµÑ€ÐµÐ¼ÐµÑ‰ÐµÐ½Ð¾ {diff} Ñ„Ð°Ð¹Ð»Ð¾Ð² ÐºÐ»Ð°ÑÑÐ° {majority_class}. CSV-Ñ„Ð°Ð¹Ð» Ð¾Ð±Ð½Ð¾Ð²Ð»ÐµÐ½. Ð¡Ð¾Ð·Ð´Ð°Ð½Ð° Ð½Ð¾Ð²Ð°Ñ Ð¿Ð°Ð¿ÐºÐ° Ð´Ð»Ñ ÑƒÐ´Ð°Ð»ÐµÐ½Ð½Ñ‹Ñ… Ñ„Ð°Ð¹Ð»Ð¾Ð² Ñ Ð¾Ñ‚Ð´ÐµÐ»ÑŒÐ½Ñ‹Ð¼ CSV-Ñ„Ð°Ð¹Ð»Ð¾Ð¼.")