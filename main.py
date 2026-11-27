import time
import threading
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

stylize_model = hub.load('https://tfhub.dev')
segmenter = hub.load('https://tfhub.dev')

def prepare_photo(image_path):
    bgr = cv2.imread(image_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    batched = np.expand_dims(normalized, axis=0)
    return batched

content_image = prepare_photo('student_photo.jpg')

style_files = ['dream_style.jpg', 'mosaic_style.jpg', 'wave_style.jpg']
posters = []

for style_file in style_files:
    style_image = prepare_photo(style_file)
    stylized_output = stylize_model(tf.constant(content_image), tf.constant(style_image))[0]
    posters.append(stylized_output.numpy()[0])

dream_poster = posters[0]
original_rgb = content_image[0]

seg_input = tf.image.resize(content_image, (513, 513))
seg_input = tf.cast(seg_input * 255.0, tf.uint8)
seg_output = segmenter.signatures['default'](seg_input)['SemanticPredictions']
mask = tf.cast(tf.equal(seg_output, 15), tf.float32)
mask = tf.image.resize(tf.expand_dims(mask, -1), (original_rgb.shape[0], original_rgb.shape[1]))[0].numpy()

final_dream_poster = (original_rgb * mask) + (dream_poster * (1.0 - mask))
cv2.imwrite('final_dream_poster.jpg', cv2.cvtColor((final_dream_poster * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

dream_style = prepare_photo('dream_style.jpg')

start_single = time.time()
for _ in range(10):
    _ = stylize_model(tf.constant(content_image), tf.constant(dream_style))
    _ = segmenter.signatures['default'](seg_input)
fps_without_threads = 10.0 / (time.time() - start_single)

def run_style():
    stylize_model(tf.constant(content_image), tf.constant(dream_style))

def run_segment():
    segmenter.signatures['default'](seg_input)

start_threaded = time.time()
for _ in range(10):
    t1 = threading.Thread(target=run_style)
    t2 = threading.Thread(target=run_segment)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
fps_with_threads = 10.0 / (time.time() - start_threaded)

print(f"FPS without threads: {fps_without_threads:.2f}")
print(f"FPS with threads: {fps_with_threads:.2f}")
