# Sistem Klasifikasi Sampah dengan Deep Learning

> Proyek Final Deep Learning: Klasifikasi sampah menjadi **Organik**, **Anorganik**, dan **B3** menggunakan CNN, MobileNetV2, dan ResNet50.

## 🎯 Dataset

**Sumber:** [Kaggle — mostafaabla/garbage-classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

**Pemetaan Kelas (12 → 3):**

| Kelas Asli | Kategori Target |
|------------|-----------------|
| `biological` | 🌱 **Organik** |
| `battery` | ⚠️ **B3** |
| `brown-glass`, `cardboard`, `clothes`, `green-glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`, `white-glass` | ♻️ **Anorganik** |

**Pembagian Data (Stratified):**
- Training: **70%**
- Validation: **15%**
- Testing: **15%**

---

## 🧠 Model & Arsitektur

### 1. Custom CNN (Baseline)
### 2. MobileNetV2 (Transfer Learning)
### 3. ResNet50 (Transfer Learning)

**Model:** https://drive.google.com/drive/u/1/folders/1lTYqCldT9icjkozRU7a9r8lPg4EKbypZ

**Histories:** https://drive.google.com/drive/u/1/folders/1kX63UqOrGoctk7CUAg6En5I9H6HtfhD4

---

## 🔬 Desain Eksperimental

| Kode | Model | Learning Rate | Epoch | Optimizer | Batch |
|------|-------|---------------|-------|-----------|-------|
| **E1** *(Baseline)* | CNN | 0.001 | 15 | Adam | 32 |
| **E2** | MobileNetV2 | 0.001 | 15 | Adam | 32 |
| **E3** | ResNet50 | 0.001 | 15 | Adam | 32 |
| **F1** | CNN | 0.0001 | 15 | Adam | 32 |
| **F2** | MobileNetV2 | 0.0001 | 15 | Adam | 32 |
| **F3** | ResNet50 | 0.0001 | 15 | Adam | 32 |

**Metrik Evaluasi:** Accuracy · Precision (macro) · Recall (macro) · F1-Score (macro) · Confusion Matrix

---


```

## 📱 Fitur Aplikasi

| Fitur | Deskripsi |
|-------|-----------|
| 📷 **Kamera Live** | Ambil foto sampah langsung dari webcam |
| 📁 **Upload Foto** | Upload gambar JPG/PNG/WEBP |
| 🎯 **Klasifikasi AI** | Prediksi kategori: Organik / Anorganik / B3 |
| 📊 **Confidence Score** | Progress bar + bar chart distribusi keyakinan model |
| 📋 **Panduan Pembuangan** | Tips penanganan spesifik per kategori |
| 🤖 **Info Model** | Sidebar: arsitektur, skenario terbaik, Macro F1 |
| 📊 **Semua Skenario** | Tabel perbandingan semua 6 eksperimen di sidebar |

---


