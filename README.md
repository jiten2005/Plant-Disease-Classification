\# 🌿 Plant Disease Classification Using Deep Learning



\## 1. Project Overview

Plant Disease Classification is a deep learning application that identifies possible plant diseases using images of plant leaves.



The project uses MobileNetV2 and transfer learning to classify images into 38 plant health and disease categories.



\## 2. Objectives

\- Identify plant diseases using leaf images.

\- Apply deep learning and transfer learning.

\- Develop an interactive web application.

\- Display predicted disease and confidence score.



\## 3. Technologies Used

\- Python 3.12

\- TensorFlow and Keras

\- MobileNetV2

\- Streamlit

\- NumPy

\- Pillow

\- Google Colab

\- Roboflow



\## 4. Model Information

\- Architecture: MobileNetV2

\- Learning approach: Transfer Learning

\- Input image size: 224 × 224

\- Number of classes: 38

\- Preliminary test accuracy: 91.72%



Note: The reported accuracy is preliminary because the dataset was re-split from available images. Augmented copies may occur across splits, so this result is not an independent real-world performance estimate.



\## 5. Application Features

\- Upload JPG, JPEG and PNG leaf images.

\- Predict the possible plant disease.

\- Display confidence percentage.

\- Display top three predictions.

\- Interactive Streamlit interface.



\## 6. Project Structure

```text

Plant-Disease-Classification/

├── app.py

├── plant\_disease\_model.keras

├── class\_names.json

├── requirements.txt

└── README.md

```



\## 7. Installation and Execution



Install Python 3.12 and create a virtual environment.



Install dependencies:



```bash

pip install -r requirements.txt

```



Run the application:



```bash

python -m streamlit run app.py

```



\## 8. How to Use

1\. Start the Streamlit application.

2\. Upload a plant leaf image.

3\. Click Predict Disease.

4\. View the predicted disease and confidence.

5\. Check the top three predictions.



\## 9. Disclaimer

Predictions are model estimates and should not replace professional agricultural diagnosis.

