import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# 1. Configuration de la page (Thème Médical)
st.set_page_config(page_title="NeuroDiag - Alzheimer", page_icon="🩺", layout="wide")

# 2. Injection de CSS (Adaptable Dark/Light Mode)
st.markdown("""
<style>
    /* Titre principal avec des couleurs forcées pour être toujours lisibles */
    .titre-clinique {
        color: #004d40 !important;
        font-family: 'Arial', sans-serif;
        font-weight: bold;
        text-align: center;
        padding: 20px;
        background-color: #e0f2f1 !important;
        border-radius: 10px;
        box-shadow: 0px 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 30px;
    }
    /* Style du bouton */
    .stButton>button {
        background-color: #17a2b8;
        color: white !important;
        font-weight: bold;
        border-radius: 5px;
        width: 100%;
        padding: 10px;
    }
    .stButton>button:hover {
        background-color: #138496;
    }
</style>
""", unsafe_allow_html=True)

# 3. En-tête de la plateforme
st.markdown('<div class="titre-clinique"><h1>🩺 NeuroDiag : Analyse d\'IRM Cérébrale</h1><p style="color:#004d40;">Système d\'Aide au Diagnostic Médical (IA Explicable)</p></div>', unsafe_allow_html=True)

# 4. Sidebar (Dossier Patient)
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3003/3003035.png", width=100)
st.sidebar.title("📁 Dossier Patient")
st.sidebar.text_input("ID Patient", value="PT-2026-8891")
st.sidebar.text_input("Nom & Prénom", value="Patient Anonyme")
st.sidebar.date_input("Date de consultation")
st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Informations Système")
st.sidebar.info("Modèle : VGG16 (Transfer Learning)\n\nPrécision (Accuracy) : **89.46%**\n\nMéthode : Grad-CAM")

# 5. Chargement du modèle
@st.cache_resource
def load_alzheimer_model():
    return tf.keras.models.load_model('meilleur_modele_vgg16.keras')

model = load_alzheimer_model()
classes = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']

# 6. Préparation Grad-CAM
base_vgg16 = model.get_layer('vgg16')
last_conv_layer = base_vgg16.get_layer('block5_conv3')
grad_model_base = tf.keras.models.Model(base_vgg16.inputs, [last_conv_layer.output, base_vgg16.output])

classifier_input = tf.keras.Input(shape=base_vgg16.output.shape[1:])
x = classifier_input
for layer in model.layers[1:]:
    x = layer(x)
classifier_model = tf.keras.models.Model(classifier_input, x)

def get_gradcam_heatmap(img_array):
    with tf.GradientTape() as tape:
        last_conv_layer_output, base_output = grad_model_base(img_array)
        tape.watch(last_conv_layer_output)
        preds = classifier_model(base_output)
        top_pred_index = tf.argmax(preds[0])
        top_class_channel = preds[:, top_pred_index]

    grads = tape.gradient(top_class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy(), top_pred_index.numpy()

# 7. Zone d'upload centrée
col_upload1, col_upload2, col_upload3 = st.columns([1, 2, 1])
with col_upload2:
    uploaded_file = st.file_uploader("📥 Importer l'IRM du patient (JPG/PNG)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    img_resized = img.resize((128, 128))
    img_array = np.array(img_resized) / 255.0
    img_array_batch = np.expand_dims(img_array, axis=0)

    st.markdown("---")

    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    with col_btn2:
        lancer = st.button('🧠 Lancer l\'Analyse IA')

    if lancer:
        with st.spinner('Analyse des tissus cérébraux en cours...'):
            # Prédiction
            prediction = model.predict(img_array_batch)
            classe_predite = classes[np.argmax(prediction)]
            confiance = np.max(prediction) * 100

            # Grad-CAM
            heatmap, _ = get_gradcam_heatmap(img_array_batch)
            heatmap_resized = cv2.resize(heatmap, (128, 128))
            heatmap_resized = np.uint8(255 * heatmap_resized)
            heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
            heatmap_color = np.float32(heatmap_color) / 255.0

            superimposed_img = heatmap_color * 0.4 + img_array
            superimposed_img = np.clip(superimposed_img, 0, 1)
            brain_mask = np.mean(img_array, axis=-1) > 0.05
            superimposed_img = np.where(brain_mask[..., None], superimposed_img, img_array)

            # Affichage des résultats
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.success(f"Diagnostic Recommandé : **{classe_predite}**")
            with col_res2:
                st.info(f"Indice de Confiance de l'IA : **{confiance:.2f}%**")

            st.write("<br>", unsafe_allow_html=True)

            # Affichage des images (Correction du paramètre use_container_width)
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("<h4 style='text-align: center;'>IRM Originale</h4>", unsafe_allow_html=True)
                st.image(img_resized, use_container_width=True)
            with col2:
                st.markdown("<h4 style='text-align: center;'>Analyse Grad-CAM</h4>", unsafe_allow_html=True)
                st.image(superimposed_img, use_container_width=True)

            st.warning("⚠️ Note Médicale : Les zones en surbrillance (rouge/jaune) correspondent aux biomarqueurs visuels ayant le plus influencé le réseau de neurones. Ce résultat doit être validé par un neurologue.")