# 🧠 LiverScan AI  
### AI-Assisted Liver Ultrasound Analysis System

LiverScan AI is a personal research and development project built to explore how Artificial Intelligence can assist in liver ultrasound analysis and fibrosis detection.

The idea behind this project started with a simple question:

> *Can AI help improve ultrasound diagnosis while also understanding image quality and scan reliability?*

Instead of building just another image classification model, this project focuses on the complete workflow of medical image analysis — from image preprocessing and quality evaluation to prediction visualization and future segmentation research.

Currently, LiverScan AI is a working prototype that combines:
- Deep Learning
- Medical Image Processing
- Physics-based ultrasound feature analysis
- Real-time web integration

The system uses a CNN model trained on liver ultrasound images to predict fibrosis stages from:
- F0 → No Fibrosis
- F1 → Portal Fibrosis
- F2 → Periportal Fibrosis
- F3 → Septal Fibrosis
- F4 → Cirrhosis

The model is integrated into a Flask-based web application where users can upload ultrasound scans and receive:
- AI predictions
- confidence scores
- class probabilities
- scan quality insights
- image-based feature analysis

---

# ✨ What Makes This Project Different?

Most beginner AI medical projects stop at prediction.

LiverScan AI goes a step further by exploring:
- how ultrasound image quality affects AI reliability
- how physics-inspired features can improve interpretability
- how scan acquisition conditions impact diagnosis

The system extracts features such as:
- Mean Intensity
- Entropy
- Standard Deviation
- Signal Attenuation
- Scan Quality Index (SQI)

These metrics help analyze image texture, noise levels, and scan consistency before AI prediction.

---

# 🚧 Current Research Direction

The project is actively evolving and currently includes research into:

### 🔹 U-Net Liver Segmentation
Working with medical `.nii` datasets to explore:
- liver masking
- organ segmentation
- region-of-interest extraction

### 🔹 Ultrasound Probe Simulation
Exploring simulation-based ultrasound acquisition by modeling:
- probe angle
- pressure variation
- motion instability
- blur and noise generation

The goal is to better understand the relationship between:
> image acquisition → image quality → AI prediction reliability

---

# 🛠 Technologies Used

### AI & Machine Learning
- TensorFlow
- Keras
- CNN
- U-Net (experimental)

### Medical Image Processing
- OpenCV
- NumPy
- scikit-image

### Backend
- Flask
- Python

### Frontend
- HTML
- CSS
- JavaScript

---

# 💡 Skills Demonstrated

This project helped me gain hands-on experience in:
- Deep Learning
- Computer Vision
- Medical Imaging
- AI Pipeline Design
- Feature Engineering
- Flask Backend Development
- Frontend Integration
- Data Preprocessing
- Research-Oriented Problem Solving
- Real-Time Prediction Systems

---

# ⚠️ Project Status

✅ End-to-end AI pipeline working  
✅ Real-time medical dashboard completed  
✅ Physics-based feature extraction integrated  
🚧 Segmentation pipeline under development  
🚧 Simulation-based ultrasound guidance research ongoing

---

# 👨‍💻 Developer

**Aditya Bhardwaj**  
B.Tech CSE (AI & ML)  
Manipal University Jaipur

---

# ⚠️ Disclaimer

This project is developed for educational and research purposes only and is not intended for clinical use.
