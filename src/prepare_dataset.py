"""
prepare_dataset.py
==================
Procesa las imágenes crudas de `data/raw/` y las prepara para entrenamiento:
  - Convierte todas a RGB (descarta canal alfa)
  - Redimensiona al tamaño objetivo (default 512x512) con center-crop
  - Valida que cada imagen sea legible y tenga tamaño mínimo
  - Guarda el resultado en `data/processed/` con nombres normalizados

Uso:
    python src/prepare_dataset.py
    python src/prepare_dataset.py --config config/training_config.toml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tomli
from PIL import Image, ImageOps, UnidentifiedImageError

# Extensiones de imagen aceptadas
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Tamaño mínimo aceptable (lado más corto). Imágenes menores se descartan.
MIN_SIDE = 512


def load_config(config_path: Path) -> dict:
    """Carga el archivo TOML de configuración."""
    with config_path.open("rb") as f:
        return tomli.load(f)


def process_image(src: Path, dst: Path, target_size: int) -> bool:
    """
    Procesa una sola imagen: la convierte a RGB, hace center-crop al
    cuadrado y redimensiona a `target_size`.

    Devuelve True si se procesó correctamente, False si se descartó.
    """
    try:
        with Image.open(src) as img:
            # Corrige orientación según metadatos EXIF (críticos en fotos
            # de teléfono que vienen rotadas)
            img = ImageOps.exif_transpose(img)

            # Convierte a RGB (descarta alfa, modo P, escala de grises, etc.)
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Valida tamaño mínimo
            shortest = min(img.size)
            if shortest < MIN_SIDE:
                print(f"  ⚠️  Descartada (muy pequeña: {img.size}): {src.name}")
                return False

            # Center-crop a cuadrado y resize
            img = ImageOps.fit(
                img,
                (target_size, target_size),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )

            img.save(dst, format="JPEG", quality=95)
            return True

    except (UnidentifiedImageError, OSError) as e:
        print(f"  ❌ Error con {src.name}: {e}")
        return False


def prepare_dataset(raw_dir: Path, processed_dir: Path, target_size: int) -> int:
    """
    Procesa todas las imágenes válidas en `raw_dir` y las guarda en
    `processed_dir`. Devuelve el número de imágenes procesadas.
    """
    if not raw_dir.exists():
        sys.exit(f"❌ No existe el directorio de imágenes crudas: {raw_dir}")

    processed_dir.mkdir(parents=True, exist_ok=True)

    # Limpia procesadas anteriores para evitar mezclar versiones
    for old in processed_dir.glob("*.jpg"):
        old.unlink()

    raw_files = sorted(
        f for f in raw_dir.iterdir() if f.suffix.lower() in VALID_EXTS
    )

    if not raw_files:
        sys.exit(f"❌ No se encontraron imágenes válidas en {raw_dir}")

    print(f"📂 Encontradas {len(raw_files)} imágenes crudas en {raw_dir}")
    print(f"🎯 Tamaño objetivo: {target_size}x{target_size}")
    print(f"💾 Guardando en: {processed_dir}\n")

    count = 0
    for idx, src in enumerate(raw_files, start=1):
        dst = processed_dir / f"juanpa_{idx:03d}.jpg"
        print(f"[{idx:03d}/{len(raw_files)}] {src.name}")
        if process_image(src, dst, target_size):
            count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara dataset para LoRA")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/training_config.toml"),
        help="Ruta al archivo de configuración TOML",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    raw_dir = Path("data/raw")
    processed_dir = Path(cfg["dataset"]["instance_data_dir"])
    target_size = int(cfg["dataset"]["resolution"])

    count = prepare_dataset(raw_dir, processed_dir, target_size)

    print(f"\n✅ Listo: {count} imágenes procesadas correctamente.")
    if count < 8:
        print("⚠️  Recomendación: usar al menos 10–20 imágenes para mejor calidad.")


if __name__ == "__main__":
    main()
