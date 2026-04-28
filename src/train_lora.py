"""
train_lora.py
=============
Wrapper limpio que lee la configuración desde `config/training_config.toml`
y lanza el entrenamiento usando el script oficial `train_dreambooth_lora.py`
del repositorio `huggingface/diffusers`.

Filosofía:
  - El script oficial de diffusers es el "motor" (no lo reescribimos).
  - Este wrapper construye los argumentos desde el TOML y lanza accelerate.
  - Cambiar hiperparámetros = editar el TOML, no este archivo.

Uso:
    python src/train_lora.py
    python src/train_lora.py --config config/training_config.toml
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import tomli


def load_config(config_path: Path) -> dict:
    with config_path.open("rb") as f:
        return tomli.load(f)


def build_command(cfg: dict, diffusers_script: Path) -> list[str]:
    """Construye el comando `accelerate launch ...` desde la config."""

    model_cfg = cfg["model"]
    dataset_cfg = cfg["dataset"]
    train_cfg = cfg["training"]
    lora_cfg = cfg["lora"]
    val_cfg = cfg.get("validation", {})

    cmd = [
        "accelerate", "launch",
        str(diffusers_script),
        # --- Modelo base ---
        "--pretrained_model_name_or_path", model_cfg["pretrained_model"],
        # --- Dataset ---
        "--instance_data_dir", dataset_cfg["instance_data_dir"],
        "--instance_prompt", dataset_cfg["instance_prompt"],
        "--resolution", str(dataset_cfg["resolution"]),
        # --- Salida ---
        "--output_dir", train_cfg["output_dir"],
        # --- Hiperparámetros core ---
        "--seed", str(train_cfg["seed"]),
        "--train_batch_size", str(train_cfg["train_batch_size"]),
        "--gradient_accumulation_steps", str(train_cfg["gradient_accumulation_steps"]),
        "--max_train_steps", str(train_cfg["max_train_steps"]),
        "--checkpointing_steps", str(train_cfg["checkpointing_steps"]),
        "--learning_rate", str(train_cfg["learning_rate"]),
        "--lr_scheduler", train_cfg["lr_scheduler"],
        "--lr_warmup_steps", str(train_cfg["lr_warmup_steps"]),
        "--mixed_precision", train_cfg["mixed_precision"],
        # --- LoRA ---
        "--rank", str(lora_cfg["rank"]),
    ]

    # Flags booleanas: solo se agregan si están en True
    if dataset_cfg.get("center_crop"):
        cmd.append("--center_crop")

    if train_cfg.get("gradient_checkpointing"):
        cmd.append("--gradient_checkpointing")

    if train_cfg.get("use_8bit_adam"):
        cmd.append("--use_8bit_adam")

    if train_cfg.get("enable_xformers"):
        cmd.append("--enable_xformers_memory_efficient_attention")

    if train_cfg.get("train_text_encoder"):
        cmd.append("--train_text_encoder")

    # Validación durante entrenamiento (opcional)
    if val_cfg.get("validation_prompt"):
        cmd += [
            "--validation_prompt", val_cfg["validation_prompt"],
            "--num_validation_images", str(val_cfg["num_validation_images"]),
            "--validation_epochs", str(val_cfg.get("validation_steps", 250)),
        ]

    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Lanza entrenamiento LoRA")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/training_config.toml"),
    )
    parser.add_argument(
        "--diffusers-script",
        type=Path,
        default=Path("diffusers/examples/dreambooth/train_dreambooth_lora.py"),
        help="Ruta al script oficial de diffusers (clonado del repo)",
    )
    args = parser.parse_args()

    if not args.diffusers_script.exists():
        sys.exit(
            f"❌ No se encontró el script de diffusers en {args.diffusers_script}\n"
            f"   Cloná el repo primero:\n"
            f"   git clone --depth 1 https://github.com/huggingface/diffusers.git"
        )

    cfg = load_config(args.config)
    cmd = build_command(cfg, args.diffusers_script)

    print("🚀 Lanzando entrenamiento con el siguiente comando:\n")
    print("  " + " \\\n    ".join(cmd))
    print()

    # Ejecuta y propaga el return code
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
