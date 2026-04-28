# 📘 Workflow paso a paso

Esta guía describe el flujo completo desde cero hasta tener un LoRA funcional
del personaje JuanPa, usando **Colab Free** como motor de entrenamiento y
**GitHub** como repositorio de código.

---

## 🗺️ Vista general

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Tu PC + VSCode │───▶│  GitHub (código) │───▶│  Colab Free     │
│  - Editas código│    │                  │    │  - Clona repo   │
│  - Preparas data│    │  Versionado +    │    │  - Entrena LoRA │
│  - Hace commits │    │  reproducible    │    │  - Guarda en    │
│                 │    │                  │    │    Drive        │
└─────────────────┘    └──────────────────┘    └─────────────────┘
        ▲                                               │
        │                                               │
        └───────────────────────────────────────────────┘
                  Descargas el .safetensors
              y lo usas para producir contenido
```

---

## 1. Preparación local (una vez)

### 1.1 Crear repositorio en GitHub

Crea un repositorio nuevo en GitHub llamado `juanpasan-blockcraft-lora`. Puede
ser público (recomendado, así puedes compartirlo con estudiantes) o privado.

### 1.2 Clonar este proyecto en tu PC

Abre PowerShell y ejecuta:

```powershell
cd C:\Users\labind\Documents
git clone https://github.com/TU_USUARIO/juanpasan-blockcraft-lora.git
cd juanpasan-blockcraft-lora
code .
```

(El último comando abre VS Code en la carpeta del proyecto.)

### 1.3 Copiar los archivos del proyecto

Copia todos los archivos que te entregué a esa carpeta y haz commit:

```powershell
git add .
git commit -m "feat: estructura inicial del proyecto"
git push origin main
```

---

## 2. Preparar el dataset

### 2.1 Recopilar imágenes

Necesitas **10–20 fotos** de JuanPa con estas características:

- ✅ Mismo personaje, claramente identificable
- ✅ Distintos ángulos: frente, perfil, 3/4
- ✅ Distintas expresiones y poses
- ✅ Fondo variado (no siempre el mismo)
- ✅ Buena iluminación, sin sombras duras
- ✅ Resolución mínima 512×512 (idealmente 1024+)
- ❌ Evita: fotos borrosas, muy oscuras, con texto sobreimpuesto

### 2.2 Subir a Google Drive

Crea esta estructura en tu Drive:

```
MyDrive/
└── juanpasan-blockcraft-lora/
    └── data/
        └── raw/
            ├── img_001.jpg
            ├── img_002.jpg
            └── ...
```

---

## 3. Entrenamiento en Colab

### 3.1 Abrir el notebook

1. Ve a https://colab.research.google.com/
2. `Archivo → Abrir notebook → GitHub`
3. Pega la URL de tu repo y abre `notebooks/train_on_colab.ipynb`

### 3.2 Activar GPU

`Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4`

### 3.3 Ejecutar las celdas en orden

Sigue las celdas numeradas 1️⃣ a 🔟. La celda 8️⃣ (entrenamiento) toma 30–45
minutos — déjala correr sin cerrar la pestaña.

### 3.4 Resultado

Al finalizar, tendrás en tu Drive:

```
MyDrive/juanpasan-blockcraft-lora/output/run_20260427_1830/
├── pytorch_lora_weights.safetensors    ← Tu LoRA
└── checkpoint-1000/                    ← Estado completo (opcional)
```

---

## 4. Usar el LoRA para producir contenido

Descarga el `pytorch_lora_weights.safetensors` y úsalo según tu herramienta:

### Para Automatic1111 (Stable Diffusion WebUI)

Cópialo a `stable-diffusion-webui/models/Lora/` y úsalo en prompts como:

```
juanpa style minecraft character, exploring a cave <lora:pytorch_lora_weights:0.8>
```

### Para ComfyUI

Cópialo a `ComfyUI/models/loras/` y conéctalo con un nodo `LoraLoader`.

### Para `diffusers` (Python)

Usa el script `src/inference.py` del proyecto, ajustando `--lora-path` a la
ruta donde guardaste el archivo.

---

## 5. Iterar y mejorar

Si los resultados no te convencen:

| Síntoma                              | Ajuste recomendado                          |
| ------------------------------------ | ------------------------------------------- |
| El personaje no se parece            | Más pasos (1500–2000) o `rank` 16–32        |
| Imágenes "rígidas" / sobreajustadas  | Menos pasos (600–800)                       |
| Falla la diversidad de poses         | Añadir más imágenes con poses distintas     |
| Color del personaje raro             | Verificar dataset, evitar filtros raros     |

Edita `config/training_config.toml`, haz commit + push, y re-ejecuta el
notebook desde la celda 3.

---

## 6. Versionado de experimentos

Cada run se guarda en Drive con timestamp (`run_YYYYMMDD_HHMM/`), así que
puedes comparar resultados entre experimentos sin sobrescribir.

Recomendado: mantén un archivo `experiments.md` donde anotes qué cambiaste
en cada run y qué calidad obtuviste.
