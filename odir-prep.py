import pandas as pd
import os
import argparse
from pathlib import Path
import shutil

import time

start = time.time()

OUTPUT_DIR = "./data"
IMAGES_OUTPUT = "./data/images"

parser = argparse.ArgumentParser(description='Prepare & collate ODIR dataset')
parser.add_argument('--data-dir', type=str, default='./OIA-ODIR', help='ODIR data directory')
args = parser.parse_args()
data_dir = args.data_dir

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(IMAGES_OUTPUT, exist_ok=True)

sources = [{
    'annotation_path': os.path.join(data_dir, 'Training Set/Annotation/training annotation (English).xlsx'),
    'images_dir': os.path.join(data_dir, 'Training Set/Images'),
}, {
    'annotation_path': os.path.join(data_dir, 'Off-site Test Set/Annotation/off-site test annotation (English).xlsx'),
    'images_dir': os.path.join(data_dir, 'Off-site Test Set/Images'),
}, {
    'annotation_path': os.path.join(data_dir, 'On-site Test Set/Annotation/on-site test annotation (English).xlsx'),
    'images_dir': os.path.join(data_dir, 'On-site Test Set/Images'),
}]

training_df = pd.read_excel(sources[0]['annotation_path'])
off_site_test_df = pd.read_excel(sources[1]['annotation_path'])
on_site_test_df = pd.read_excel(sources[2]['annotation_path'])

combined_df = pd.concat([training_df, off_site_test_df, on_site_test_df], ignore_index=True)

combined_df.to_csv(os.path.join(OUTPUT_DIR, 'annotations.csv'), index=False)

for source in sources:
    print('Copying files from {}...'.format(source['images_dir']))
    source_dir = Path(source['images_dir'])
    dest_dir = Path(IMAGES_OUTPUT)
    shutil.copytree(source_dir, dest_dir, dirs_exist_ok=True)

end = time.time()
print(f'Done in {end-start}s')