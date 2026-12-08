import json
import os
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

    # 2. Análisis recursivo de subcarpetas
    subcarpetas_info = []
    tamano_subcarpetas = 0

    for dir_entry in carpetas_directas:
        sub_info = analyze_directory(dir_entry.path)
        subcarpetas_info.append(sub_info)
        tamano_subcarpetas += sub_info.get("tamano_total_bytes", 0)

    # Tamaño total = archivos de esta carpeta + contenido de todas las subcarpetas
    tamano_total_bytes = tamano_archivos_directos + tamano_subcarpetas

    return {
        "nombre": path.name,
        "num_carpetas_hijas": len(carpetas_directas),
        "num_archivos_hijos": len(archivos_directos),
        "tamano_total_bytes": tamano_total_bytes,
        "tamano_total": format_size(tamano_total_bytes),
        "subcarpetas": subcarpetas_info,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Uso: python dir_walker.py <ruta_directorio> [archivo_salida.json]"
        )
        sys.exit(1)

    ruta = sys.argv[1]
    salida = sys.argv[2] if len(sys.argv) > 2 else ruta + "_estructura.json"

    try:
        resultado = analyze_directory(ruta)
        json_output = json.dumps(resultado, indent=2, ensure_ascii=False)

        if salida:
            with open(salida, "w", encoding="utf-8") as f:
                f.write(json_output)
            print(f"Estructura guardada exitosamente en '{salida}'.")
        else:
            print(json_output)

    except Exception as e:
        print(f"Error: {e}")
