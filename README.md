# Sistem Klasifikasi Sampah dengan Deep Learning

Proyek Final Deep Learning untuk mengklasifikasikan sampah ke dalam tiga kategori, yaitu **Organik, Anorganik, dan B3**, menggunakan pendekatan Deep Learning dengan model CNN, MobileNetV2, dan ResNet50.

## 🎯 Dataset

**Sumber Dataset:** [Kaggle - Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

Dataset terdiri dari 12 kelas asli yang dipetakan menjadi 3 kategori target:

| Kelas Asli | Kategori Target |
|---|---|
| `biological` | 🌱 **Organik** |
| `battery` | ⚠️ **B3** |
| `brown-glass`, `cardboard`, `clothes`, `green-glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`, `white-glass` | ♻️ **Anorganik** |

### Pembagian Dataset

Dataset dibagi menggunakan metode **Stratified Split** dengan proporsi:

- Training: **70%**
- Validation: **15%**
- Testing: **15%**

## 🧠 Model dan Arsitektur

Tiga model Deep Learning digunakan dalam eksperimen:

1. **Custom CNN** - Baseline model yang dibangun dari awal.
2. **MobileNetV2** - Menggunakan pendekatan Transfer Learning.
3. **ResNet50** - Menggunakan pendekatan Transfer Learning.

### Model dan Hasil Training

- [Model Checkpoints](https://drive.google.com/drive/u/1/folders/1lTYqCldT9icjkozRU7a9r8lPg4EKbypZ)
- [Training Histories](https://drive.google.com/drive/u/1/folders/1kX63UqOrGoctk7CUAg6En5I9H6HtfhD4)
- [Best Model](https://drive.google.com/file/d/1YhKKqkSLvK2LOiyB6B1En4yfy1GaFIJp/view?usp=drive_link)

## 🔬 Desain Eksperimental

Eksperimen dilakukan dengan membandingkan tiga arsitektur model menggunakan dua variasi Learning Rate.

| Kode | Model | Learning Rate | Epoch | Optimizer | Batch Size |
|---|---|---:|---:|---|---:|
| **E1 (Baseline)** | CNN | 0.001 | 15 | Adam | 32 |
| **E2** | MobileNetV2 | 0.001 | 15 | Adam | 32 |
| **E3** | ResNet50 | 0.001 | 15 | Adam | 32 |
| **F1** | CNN | 0.0001 | 15 | Adam | 32 |
| **F2** | MobileNetV2 | 0.0001 | 15 | Adam | 32 |
| **F3** | ResNet50 | 0.0001 | 15 | Adam | 32 |

### Metrik Evaluasi

Performa setiap model dievaluasi menggunakan:

- Accuracy
- Precision (Macro)
- Recall (Macro)
- F1-Score (Macro)
- Confusion Matrix

## 📱 Fitur Aplikasi

Aplikasi menyediakan fitur klasifikasi sampah berbasis Deep Learning dengan antarmuka interaktif.

| Fitur | Deskripsi |
|---|---|
| 📷 **Kamera Live** | Mengambil foto sampah secara langsung melalui webcam. |
| 📁 **Upload Foto** | Mengunggah gambar dalam format JPG, PNG, atau WEBP. |
| 🎯 **Klasifikasi AI** | Memprediksi kategori sampah: Organik, Anorganik, atau B3. |
| 📊 **Confidence Score** | Menampilkan tingkat keyakinan prediksi melalui progress bar dan bar chart. |
| 📋 **Panduan Pembuangan** | Memberikan tips penanganan dan pembuangan sesuai kategori sampah. |
| 🤖 **Informasi Model** | Menampilkan arsitektur model, skenario terbaik, dan Macro F1 pada sidebar. |
| 📊 **Perbandingan Eksperimen** | Menampilkan tabel perbandingan hasil dari keenam skenario eksperimen pada sidebar. |

---
