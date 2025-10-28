import json
import os
import random

# Paths
taco = 'sample_data/taco/annotations.json'
epi = 'sample_data/epi/annotations_epi.json'
out_prefix = 'sample_data/binary_mixed'

# Read datasets
with open(taco, 'r') as f:
    taco_data = json.load(f)
with open(epi, 'r') as f:
    epi_data = json.load(f)

# Concatenate images and annotations
images = taco_data.get('images', []) + epi_data.get('images', [])
annotations = taco_data.get('annotations', []) + epi_data.get('annotations', [])
categories = taco_data.get('categories', [])
info = taco_data.get('info', {'description': 'combined'})
licenses = taco_data.get('licenses', [])

# Remap ids to be unique
for i, img in enumerate(images):
    img['id'] = i + 1

# Simpler: use file_name to map annotations to new image ids
file_name_to_id = {img['file_name']: img['id'] for img in images}
for ann in annotations:
    fn = None
    for im in taco_data.get('images', []) + epi_data.get('images', []):
        if im['id'] == ann['image_id']:
            fn = im['file_name']
            break
    if fn and fn in file_name_to_id:
        ann['image_id'] = file_name_to_id[fn]

# Shuffle images and split
random.seed(2020)
random.shuffle(images)
split = int(len(images) * 0.8)
train_images = images[:split]
test_images = images[split:]

# Filter annotations
def filter_annotations(images_list):
    ids = set(im['id'] for im in images_list)
    return [ann for ann in annotations if ann['image_id'] in ids]

train_annotations = filter_annotations(train_images)
test_annotations = filter_annotations(test_images)

train_dict = {'info': info, 'licenses': licenses, 'images': train_images, 'annotations': train_annotations, 'categories': categories}
test_dict = {'info': info, 'licenses': licenses, 'images': test_images, 'annotations': test_annotations, 'categories': categories}

os.makedirs(os.path.dirname(out_prefix + '_train.json'), exist_ok=True)
with open(out_prefix + '_train.json', 'w') as f:
    json.dump(train_dict, f, indent=2)
with open(out_prefix + '_test.json', 'w') as f:
    json.dump(test_dict, f, indent=2)

# Create binary versions (convert category ids to 1)
def to_binary(src, dest):
    with open(src, 'r') as f:
        d = json.load(f)
    d['categories'] = [{'id': 1, 'name': 'litter', 'category': 'litter'}]
    for ann in d['annotations']:
        ann['category_id'] = 1
    with open(dest, 'w') as f:
        json.dump(d, f, indent=2)

to_binary(out_prefix + '_train.json', out_prefix + '_binary_train.json')
to_binary(out_prefix + '_test.json', out_prefix + '_binary_test.json')

print('Created binary train/test sets:')
print(out_prefix + '_binary_train.json')
print(out_prefix + '_binary_test.json')
