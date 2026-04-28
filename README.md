# JuanPaSan BlockCraft — LoRA Training Pipeline

Pipeline reproducible para entrenar modelos LoRA personalizados sobre Stable
Diffusion 1.5, orientado a la generación de personajes consistentes para el
canal de YouTube **JuanPaSan BlockCraft**.

> **Autor:** Jaime Sánchez · Universidad EIA
> **Stack:** Python 3.10 · PyTorch · 🤗 diffusers · PEFT · Google Colab

---

## 🎯 Objetivo

Entrenar un adaptador LoRA (Low-Rank Adaptation) que aprenda la apariencia del
personaje JuanPa en estilo Minecraft, para usarlo después en la generación de
miniaturas y assets del canal con consistencia visual.

## 🧱 Arquitectura del proyecto

```
juanpasan-blockcraft-lora/
├── config/
│   └── training_config.toml      # Hiperparámetros centralizados
├── src/
│   ├── prepare_dataset.py        # Procesa imágenes (resize, validación)
│   ├── train_lora.py             # Lanza el entrenamiento
│   └── inference.py              # Genera imágenes con el LoRA entrenado
├── notebooks/
│   └── train_on_colab.ipynb      # Notebook que orquesta todo en Colab
├── data/
│   ├── raw/                      # Imágenes originales (NO se versiona)
│   └── processed/                # Imágenes 512x512 listas (NO se versiona)
├── docs/
│   └── workflow.md               # Guía paso a paso
├── .gitignore
├── requirements.txt
└── README.md
```

## 🚀 Flujo de trabajo (resumen)

1. **Preparar dataset** localmente: 10–20 fotos de JuanPa, mismo personaje,
   distintos ángulos y expresiones.
2. **Subir** la carpeta `data/raw/` a Google Drive.
3. **Abrir** `notebooks/train_on_colab.ipynb` en Google Colab Free.
4. **Ejecutar** las celdas en orden — el notebook clona este repo, prepara los
   datos, entrena el LoRA y guarda el `.safetensors` resultante en Drive.
5. **Descargar** el LoRA entrenado y usarlo en local (Automatic1111, ComfyUI o
   Diffusers) para generar contenido del canal.

Detalles completos en `docs/workflow.md`.

## ⚙️ Configuración

Toda la configuración de entrenamiento vive en `config/training_config.toml`.
Cambiar hiperparámetros **no requiere tocar el código**, solo ese archivo.

## 📦 Requisitos

Reproducibilidad garantizada por `requirements.txt` con versiones fijas. Probado
en Google Colab Free (GPU T4) con Python 3.10.

## 📝 Licencia

Proyecto educativo. El LoRA resultante es propiedad de Jaime Sánchez. El modelo
base (Stable Diffusion 1.5) usa licencia CreativeML Open RAIL-M.
