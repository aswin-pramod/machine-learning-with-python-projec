import streamlit as tf_app
import tensorflow as tf
from PIL import Image
import numpy as np

tf_app.set_page_config(page_title="CNN Image Classifier", layout="centered")
tf_app.title("🚀 CNN Image Classification App")
tf_app.write("Upload an image, and our trained Convolutional Neural Network will classify it!")

@tf_app.cache_resource
def load_my_model():
    return tf.keras.models.load_model('my_cifar10_model.keras')

try:
    model = load_my_model()
    tf_app.success("Model loaded successfully!")
except Exception as e:
    tf_app.error(f"Could not find 'my_cifar10_model.keras'. Make sure it's in the same folder! Error: {e}")

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

uploaded_file = tf_app.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    tf_app.image(img, caption='Your Uploaded Image', use_column_width=True)
    tf_app.write("🧠 Model is analyzing...")
    
    img_resized = img.resize((32, 32))
    img_array = np.array(img_resized) / 255.0
    
    if len(img_array.shape) == 2:
        img_array = np.stack((img_array,)*3, axis=-1)
    elif img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]
        
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])
    predicted_class = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)
    
    tf_app.markdown(f"### 🤖 Prediction: **{predicted_class.upper()}**")
    tf_app.progress(int(confidence))
    tf_app.write(f"📊 Confidence Score: **{confidence:.2f}%**")