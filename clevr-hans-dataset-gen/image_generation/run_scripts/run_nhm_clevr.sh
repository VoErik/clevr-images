#!/bin/bash
set -euo pipefail

blender=/usr/bin/blender-2.78c-linux-glibc219-x86_64/blender
OUT_DIR=../output/clevr_nhm

#----------------------------------------------------------#
NUM_TRAIN_CONF=10       # 90% confounded per class
NUM_TRAIN_UNCONF=10     # 10% unconfounded per class (1,000/class total)
NUM_VAL_SAMPLES=10      # 100% unconfounded per class (retrieval pool + val)
NUM_TEST_SAMPLES=10     # 100% inverted confounder per class

NUM_PARALLEL_THREADS=5
NUM_THREADS=4
MIN_OBJECTS=3
MAX_OBJECTS=5
MAX_RETRIES=30

GT_JSON=data/NHM_GTClasses_3.json
CONF_JSON=data/NHM_ConfClasses_3.json
INV_JSON=data/NHM_InvClasses_3.json
#----------------------------------------------------------#

# 1. TRAIN (90% confounded + 10% unconfounded per class)
for CLASS_ID in 0 1 2
do
  time $blender --threads $NUM_THREADS --background -noaudio --python render_images_clevr_hans.py -- \
    --output_image_dir $OUT_DIR/train/images/ \
    --output_scene_dir $OUT_DIR/train/scenes/ \
    --output_scene_file $OUT_DIR/train/CLEVR_HANS_scenes_train.json \
    --filename_prefix CLEVR_Hans \
    --start_idx 0 \
    --max_retries $MAX_RETRIES --num_images $NUM_TRAIN_CONF \
    --min_objects $MIN_OBJECTS --max_objects $MAX_OBJECTS \
    --num_parallel_threads $NUM_PARALLEL_THREADS \
    --width 480 --height 320 \
    --properties_json data/properties.json \
    --conf_class_combos_json $CONF_JSON \
    --gt_class_combos_json $GT_JSON \
    --img_class_id $CLASS_ID

  time $blender --threads $NUM_THREADS --background -noaudio --python render_images_clevr_hans.py -- \
    --output_image_dir $OUT_DIR/train/images/ \
    --output_scene_dir $OUT_DIR/train/scenes/ \
    --output_scene_file $OUT_DIR/train/CLEVR_HANS_scenes_train.json \
    --filename_prefix CLEVR_Hans \
    --start_idx $NUM_TRAIN_CONF \
    --max_retries $MAX_RETRIES --num_images $NUM_TRAIN_UNCONF \
    --min_objects $MIN_OBJECTS --max_objects $MAX_OBJECTS \
    --num_parallel_threads $NUM_PARALLEL_THREADS \
    --width 480 --height 320 \
    --properties_json data/properties.json \
    --conf_class_combos_json $GT_JSON \
    --gt_class_combos_json $GT_JSON \
    --img_class_id $CLASS_ID
done

python merge_json_files.py --json_dir $OUT_DIR/train/

#----------------------------------------------------------#

# 2. VAL (100% unconfounded: retrieval pool + validation)
for CLASS_ID in 0 1 2
do
  time $blender --threads $NUM_THREADS --background -noaudio --python render_images_clevr_hans.py -- \
    --output_image_dir $OUT_DIR/val/images/ \
    --output_scene_dir $OUT_DIR/val/scenes/ \
    --output_scene_file $OUT_DIR/val/CLEVR_HANS_scenes_val.json \
    --filename_prefix CLEVR_Hans \
    --max_retries $MAX_RETRIES --num_images $NUM_VAL_SAMPLES \
    --min_objects $MIN_OBJECTS --max_objects $MAX_OBJECTS \
    --num_parallel_threads $NUM_PARALLEL_THREADS \
    --width 480 --height 320 \
    --properties_json data/properties.json \
    --conf_class_combos_json $GT_JSON \
    --gt_class_combos_json $GT_JSON \
    --img_class_id $CLASS_ID
done

python merge_json_files.py --json_dir $OUT_DIR/val/

#----------------------------------------------------------#

# 3. TEST (100% inverted confounder: red <-> blue swapped)
for CLASS_ID in 0 1 2
do
  time $blender --threads $NUM_THREADS --background -noaudio --python render_images_clevr_hans.py -- \
    --output_image_dir $OUT_DIR/test/images/ \
    --output_scene_dir $OUT_DIR/test/scenes/ \
    --output_scene_file $OUT_DIR/test/CLEVR_HANS_scenes_test.json \
    --filename_prefix CLEVR_Hans \
    --max_retries $MAX_RETRIES --num_images $NUM_TEST_SAMPLES \
    --min_objects $MIN_OBJECTS --max_objects $MAX_OBJECTS \
    --num_parallel_threads $NUM_PARALLEL_THREADS \
    --width 480 --height 320 \
    --properties_json data/properties.json \
    --conf_class_combos_json $INV_JSON \
    --gt_class_combos_json $GT_JSON \
    --img_class_id $CLASS_ID
done

python merge_json_files.py --json_dir $OUT_DIR/test/
