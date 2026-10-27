#!/usr/bin/env python3
"""Analiza la estructura de un directorio recursivamente.

Genera archivos JSON y CSV con información sobre archivos y carpetas,
incluyendo conteos y tamaños totales.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def format_size(bytes_size: int) -> str:
    """Convierte bytes a un formato legible para humanos."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"


def analyze_directory(dir_path: str) -> dict:
    """Recorre de forma recursiva un directorio y genera su estructura estructurada."""
    path = Path(dir_path)

    if not path.exists() or not path.is_dir():
        raise ValueError(f"La ruta '{dir_path}' no existe o no es un directorio.")

    archivos_directos = []
    carpetas_directas = []

    try:
        # Escaneo ordenado sin distinción de mayúsculas/minúsculas
        entries = sorted(os.scandir(path), key=lambda e: e.name.lower())
    except PermissionError:
        return {
            "nombre": path.name,
            "error": "Acceso denegado",
            "num_carpetas_hijas": 0,
            "num_archivos_hijos": 0,
            "tamano_total_bytes": 0,
            "tamano_total": "0 B",
            "archivos_totales": 0,
            "subcarpetas": [],
        }

    for entry in entries:
        try:
            # Omitimos enlaces simbólicos para prevenir bucles infinitos
            if entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                carpetas_directas.append(entry)
            elif entry.is_file(follow_symlinks=False):
                archivos_directos.append(entry)
        except PermissionError:
            continue

    # 1. Cálculo del tamaño de archivos directos de primer orden
    tamano_archivos_directos = 0
    for file_entry in archivos_directos:
        try:
            tamano_archivos_directos += file_entry.stat().st_size
        except (PermissionError, FileNotFoundError):
            pass

    # 2. Cálculo totales de la carpeta actual
    tamano_total = subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True)
    tamano_total_bytes = int(tamano_total.stdout.split()[0]) if tamano_total.returncode == 0 else 0
    ficheros_totales = subprocess.run(["find", str(path), "-type", "f"], capture_output=True, text=True)
    archivos_totales_count = len(ficheros_totales.stdout.splitlines()) if ficheros_totales.returncode == 0 else 0

    # 3. Análisis recursivo de subcarpetas
    subcarpetas_info = []
    tamano_subcarpetas = 0
    archivos_subcarpetas = len(archivos_directos)

    for dir_entry in carpetas_directas:
        sub_info = analyze_directory(dir_entry.path)
        subcarpetas_info.append(sub_info)
        tamano_subcarpetas += sub_info.get("tamano_total", 0)
        archivos_subcarpetas += sub_info.get("num_archivos_hijos", 0)

    return {
        "nombre": path.name,
        "num_carpetas_hijas": len(carpetas_directas),
        "num_archivos_hijos": len(archivos_directos),
        "num_archivos_subcarpetas": archivos_subcarpetas,
        "tamano_total": tamano_total_bytes,
        "archivos_totales": archivos_totales_count,
        "subcarpetas": subcarpetas_info,
    }

def save_structure_to_csv(structure: dict, csv_path: str):
    """Guarda nombre, archivos_totales y tamano_total de el primer nivel de subcarpetas de una estructura de directorio en un archivo CSV."""
    with open(csv_path, mode='w', newline='', encoding='utf-8') as csv_file:
        fieldnames = ['nombre', 'archivos_totales', 'tamano_total']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

        writer.writeheader()
        for subfolder in structure.get('subcarpetas', []):
            writer.writerow({
                'nombre': subfolder['nombre'],
                'archivos_totales': subfolder['archivos_totales'],
                'tamano_total': subfolder['tamano_total']
            })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analiza la estructura de un directorio generando archivos JSON y CSV.")
    parser.add_argument("ruta", help="Carpeta a analizar")
    parser.add_argument("-o", "--salida", help="Directorio o ruta de salida (por defecto, junto a la carpeta analizada)")
    args = parser.parse_args()

    ruta = args.ruta
    ruta_salida = os.path.join(args.salida, os.path.basename(ruta)) if args.salida else ruta

    try:
        resultado = analyze_directory(ruta)
        json_output = json.dumps(resultado, indent=2, ensure_ascii=False)
        save_structure_to_csv(resultado, ruta_salida + "_estructura.csv")

        if ruta_salida:
            with open(ruta_salida + "_estructura.json", "w", encoding="utf-8") as f:
                f.write(json_output)
            print(f"Estructura guardada exitosamente en '{ruta_salida + "_estructura.json"}'.")
        else:
            print(json_output)

    except Exception as e:
        print(f"Error: {e}")
