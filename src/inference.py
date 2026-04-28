"""
inference.py
============
Carga el modelo base + el LoRA entrenado y genera imágenes a partir de un
prompt. Útil tanto en Colab (para validar resultados) como en local con
GPU modesta (la inferencia es mucho más liviana que el entrenamiento).

Uso:
    # Genera 4 imágenes con el prompt por defecto del config
    python src/inference.py

    # Prompt personalizado
    python src/inference.py --prompt "juanpa style minecraft, fighting an ender dragon"

    # Más imágenes
    python src/inference.py --num-images 8

    # Especificar checkpoint distinto
    python src/inference.py --lora-path output/checkpoint-1000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tomli
import torch
from diffusers import StableDiffusionPipeline


def load_config(config_path: Path) -> dict:
    with config_path.open("rb") as f:
        return tomli.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inferencia con LoRA entrenado")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/training_config.toml"),
    )
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--negative-prompt", type=str, default=None)
    parser.add_argument("--lora-path", type=Path, default=Path("output"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/samples"))
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    inf_cfg = cfg["inference"]

    prompt = args.prompt or inf_cfg["default_prompt"]
    negative = args.negative_prompt or inf_cfg["negative_prompt"]
    width = inf_cfg["default_width"]
    height = inf_cfg["default_height"]
    steps = inf_cfg["num_inference_steps"]
    guidance = inf_cfg["guidance_scale"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"🖼️  Cargando pipeline en {device} ({dtype})...")
    pipe = StableDiffusionPipeline.from_pretrained(
        cfg["model"]["pretrained_model"],
        torch_dtype=dtype,
        safety_checker=None,  # Desactivado para evitar falsos positivos
    ).to(device)

    print(f"🧩 Cargando LoRA desde {args.lora_path}...")
    pipe.load_lora_weights(str(args.lora_path))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n📝 Prompt: {prompt}")
    print(f"🚫 Negative: {negative}")
    print(f"⚙️  Steps: {steps} · CFG: {guidance} · {width}x{height}\n")

    generator = (
        torch.Generator(device=device).manual_seed(args.seed)
        if args.seed is not None
        else None
    )

    for i in range(args.num_images):
        print(f"  Generando imagen {i + 1}/{args.num_images}...")
        image = pipe(
            prompt=prompt,
            negative_prompt=negative,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
        ).images[0]

        out_path = args.output_dir / f"sample_{i + 1:02d}.png"
        image.save(out_path)
        print(f"    ✓ Guardada: {out_path}")

    print(f"\n✅ Listo. {args.num_images} imágenes en {args.output_dir}")


if __name__ == "__main__":
    main()
