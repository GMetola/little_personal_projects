#!/usr/bin/env python3
"""Lleva al NAS, con sus metadatos ya escritos, las fotos y vídeos que están decididos.

Uso:
    python3 exporta.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json            # plan
    python3 exporta.py ... --ejecutar --limite 50     # prueba con 50
    python3 exporta.py ... --ejecutar                 # todo lo decidido

Nunca modifica ~/Pictures ni el Takeout (salvo --liberar-takeout). Para cada archivo:
  1. lo copia a <trabajo>/staging/<destino>  (los JPEG metidos en gzip se descomprimen),
  2. escribe sus metadatos con exiftool (plan de exif_unifica.py) y comprueba que han quedado,
  3. lo copia al NAS, comprueba con el hash completo que la copia es idéntica y borra el de staging,
  4. lo apunta en ~/indices/exporta__log.csv. Lo ya exportado se salta: se puede repetir cuando se quiera.

Qué se exporta: lo emparejado (con los bytes locales, que tienen mejor calidad: Google recomprime los vídeos)
y lo marcado "conservar" en revisa.py, si no tiene un conflicto de metadatos sin contestar. Lo local marcado
"descartar" se copia a <trabajo>/descartadas/local/ para mirarlo antes de retirar ~/Pictures. Lo demás queda
en ~/indices/pendientes.csv.

Dónde va cada archivo:
  - local → su misma ruta;
  - solo Google → la carpeta local con más fotos de ese día; si no hay, AAAA/<álbum>/ o AAAA/;
  - bilder → <--bilder>/AAAA/<subcarpetas> (su propia carpeta compartida, /mnt/bilder): fotos con las personas de
    --persona (en Google o en las etiquetas del archivo), con su nombre en la ruta o en un álbum de Google, todo lo
    archivado o en la carpeta bloqueada de Google, y las carpetas de ~/indices/bilder_carpetas.txt y bilder/.
    En los registros y el plan aparecen como "bilder/AAAA/...".
"""

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePath

from diferencias import INDICES, decisiones as decisiones_grupos, fecha_de
from exif_lee import ETIQUETAS, ZONA_POR_DEFECTO, busca_exiftool, carga_indice, ejecuta_exiftool, escribible, resume_exif
from exif_unifica import (asignaciones, candidatos, carga_decisiones, comprueba, escribe, linea_argumentos,
                          plan_metadatos, ruta_decisiones_exif)
from indexa import huella_completa
from rescata import format_size

PERSONAS_BILDER = ["Sara", "Julia Salvador", "Sandra", "Estíbaliz", "M. Cecilia"]
# Nombres que, en la ruta, el nombre de archivo o un álbum de Google, mandan la foto a bilder/ ...
RE_NOMBRES_BILDER = re.compile(r"(?<![a-z])(sara|julia|sandra|esti|estibaliz|cecilia)(?![a-z])")
# ... salvo estas, que son otras personas que se llaman igual
OTRAS_PERSONAS = ["santi y sara", "santi sara", "sara mostoles", "viejos amigos, sara"]
TRABAJO_POR_DEFECTO = "/opt/fotos_trabajo"
LOTE = 50
RE_AÑO = re.compile(r"^(19|20)\d\d$")


def limpia(nombre: str) -> str:
    return re.sub(r'[/\\:*?"<>|]', "_", nombre).strip() or "_"


def año_de(c: dict, final: dict, zona: str) -> str:
    if "fecha" in final:
        return final["fecha"][0][:4]
    if dt := fecha_de(c["a"], c["g"], zona, c["lado"] == "google"):
        return str(dt.year)
    return "sin fecha"


def sin_tildes(texto: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", texto) if unicodedata.category(ch) != "Mn").lower()


def nombra_a_alguien(texto: str) -> bool:
    t = sin_tildes(texto)
    for otra in OTRAS_PERSONAS:
        t = t.replace(otra, " ")
    return bool(RE_NOMBRES_BILDER.search(t))


def es_bilder(c: dict, carpetas: list[str], personas: set[str]) -> bool:
    """Va a bilder si: sale una de esas personas (Google o etiquetas del archivo), su nombre está en la ruta o en un
    álbum de Google, está archivada o en la carpeta bloqueada de Google, o está en bilder/ o en bilder_carpetas.txt."""
    ruta = c["ruta"]
    if c["lado"] == "local" and (ruta.startswith("bilder/") or
                                 any(ruta == p or ruta.startswith(p.rstrip("/") + "/") for p in carpetas)):
        return True
    a, g = c["a"], c["g"] or {}
    etiquetas = set(g.get("personas", [])) | set(a.get("personas", [])) | \
        {e.split("|", 1)[1] for e in a.get("jerarquia", []) if e.startswith("Personas|")}
    if personas & etiquetas or g.get("archivado") or g.get("bloqueado"):
        return True
    return nombra_a_alguien(ruta) or any(nombra_a_alguien(x) for x in g.get("albumes", []))


def destino_de(c: dict, año: str, bilder: bool, carpeta_del_dia: dict, zona: str) -> str:
    if c["lado"] == "local":
        if not bilder:
            return c["ruta"]
        partes = list(PurePath(c["ruta"]).parts)
        if partes[0] == "bilder":
            partes = partes[1:]
        if len(partes) > 1 and RE_AÑO.match(partes[0]):
            partes = partes[1:]
        return str(PurePath("bilder", año, *partes))
    nombre = PurePath(c["ruta"]).name
    albumes = (c["g"] or {}).get("albumes") or []
    album = limpia(albumes[0]) if albumes else None
    if bilder:
        return str(PurePath("bilder", año, *([album] if album else []), nombre))
    dt = fecha_de(c["a"], c["g"], zona, True)
    if dt and (carpeta := carpeta_del_dia.get(dt.date())):
        return str(PurePath(carpeta, nombre))
    return str(PurePath(año, *([album] if album else []), nombre))


def ruta_nas(destino: str, nas: Path, bilder: Path) -> Path:
    """bilder/ tiene su propia carpeta compartida en el NAS: 'bilder/2019/x.jpg' -> <bilder>/2019/x.jpg."""
    if destino.startswith("bilder/"):
        return bilder / destino[len("bilder/"):]
    return nas / destino


def libre(destino: str, usados: set, nas: Path, bilder: Path) -> str:
    """Añade ' (2)', ' (3)'... si el destino ya está cogido en este plan o existe en el NAS."""
    p = PurePath(destino)
    n, candidato = 2, destino
    while candidato.lower() in usados or ruta_nas(candidato, nas, bilder).exists():
        candidato = str(p.with_name(f"{p.stem} ({n}){p.suffix}"))
        n += 1
    return candidato


def lee_log(ruta: Path) -> dict:
    """(lado, ruta) -> fila del log de lo ya exportado bien."""
    if not ruta.exists():
        return {}
    with open(ruta, newline="", encoding="utf-8") as f:
        return {(r["lado"], r["ruta"]): r for r in csv.DictReader(f) if r["resultado"].startswith("ok")}


def copia_a_staging(c: dict, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    if c["a"].get("tipo") == "GZIP":
        with gzip.open(c["abs"], "rb") as fi, open(destino, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        st = c["abs"].stat()
        os.utime(destino, (st.st_atime, st.st_mtime))
    else:
        shutil.copy2(c["abs"], destino)


def lee_staging(exiftool: str, staging: Path, por_archivo: dict) -> dict:
    return {s["SourceFile"]: resume_exif(s) for s in
            ejecuta_exiftool(exiftool, ETIQUETAS, [str(staging / d) for d in por_archivo])}


def rehaz_exif(exiftool: str, ruta: Path) -> None:
    """Reconstruye los metadatos de un archivo con el EXIF roto copiándolos de él mismo (receta de exiftool)."""
    subprocess.run([exiftool, "-m", "-P", "-overwrite_original_in_place", "-charset", "filename=utf8",
                    "-all=", "-tagsfromfile", "@", "-all:all", "-unsafe", "-icc_profile", str(ruta)],
                   capture_output=True, text=True)


def escribe_xmp(exiftool: str, ruta: Path, cambios: list[tuple[str, object]]) -> None:
    """Crea <ruta>.xmp con los metadatos del archivo pasados a XMP más los cambios (los de EXIF/GPS, en XMP-exif)."""
    xmp = Path(str(ruta) + ".xmp")
    xmp.unlink(missing_ok=True)
    args = ["-m", "-charset", "filename=utf8", "-tagsfromfile", "@", "-xmp:all<all", *argumentos_xmp(cambios)]
    subprocess.run([exiftool, *args, "-o", str(xmp), str(ruta)], capture_output=True, text=True)


def argumentos_xmp(cambios: list[tuple[str, object]]) -> list[str]:
    """Argumentos de exiftool para escribir en un .xmp los cambios pensados para el archivo (asignaciones())."""
    offset = dict(cambios).get("EXIF:OffsetTimeOriginal") or ""
    args = []
    for etiqueta, valor in cambios:
        grupo, nombre = etiqueta.split(":", 1)
        if nombre.endswith("Ref") or nombre == "OffsetTimeOriginal":
            continue  # en XMP el signo y la zona van en el propio valor
        if nombre == "DateTimeOriginal":
            etiqueta, valor = "XMP-exif:DateTimeOriginal", f"{valor}{offset}"
        elif grupo in ("QuickTime", "Keys"):
            # Los vídeos ya traen la zona en el valor
            args += linea_argumentos("XMP-exif:DateTimeOriginal", valor)
            etiqueta = "XMP-xmp:CreateDate"
        elif nombre == "CreateDate":
            etiqueta, valor = "XMP-xmp:CreateDate", f"{valor}{offset}"
        elif nombre == "GPSCoordinates":
            lat, lon = valor.split(", ")
            args += linea_argumentos("XMP-exif:GPSLatitude", lat)
            etiqueta, valor = "XMP-exif:GPSLongitude", lon
        elif grupo == "GPS":
            etiqueta = f"XMP-exif:{nombre}"
        args += linea_argumentos(etiqueta, valor)
    return args


def copia_a_nas(origen: Path, destino: Path) -> None:
    """copyfile + fecha de modificación (en cifs, copy2 puede fallar al copiar permisos)."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_name(destino.name + ".parcial")
    shutil.copyfile(origen, temporal)
    st = origen.stat()
    os.utime(temporal, (st.st_atime, st.st_mtime))
    temporal.replace(destino)


def main():
    parser = argparse.ArgumentParser(description="Exporta al NAS, con los metadatos escritos, lo que ya está decidido.")
    parser.add_argument("indice", help="Índice de exif_lee.py de la biblioteca (.json)")
    parser.add_argument("takeout", help="Resultado de takeout.py (.json)")
    parser.add_argument("--nas", default="/mnt/fotos", help="Raíz de la biblioteca en el NAS (por defecto /mnt/fotos)")
    parser.add_argument("--bilder", default="/mnt/bilder", help="Raíz de bilder en el NAS (por defecto /mnt/bilder)")
    parser.add_argument("--trabajo", default=TRABAJO_POR_DEFECTO,
                        help=f"Carpeta de trabajo en el NVMe (staging y descartadas; por defecto {TRABAJO_POR_DEFECTO})")
    parser.add_argument("--persona", action="append", default=None, metavar="NOMBRE",
                        help=f"Persona de Google cuyas fotos van a bilder/ (por defecto: {', '.join(PERSONAS_BILDER)})")
    parser.add_argument("--ejecutar", action="store_true", help="Copiar de verdad (sin esto solo enseña el plan)")
    parser.add_argument("--limite", type=int, help="Exportar como mucho N archivos nuevos")
    parser.add_argument("--liberar-takeout", action="store_true",
                        help="Borrar del Takeout cada foto de Google ya exportada y comprobada (los .json se quedan)")
    parser.add_argument("--exiftool", help="Ruta a exiftool si no está en el PATH")
    parser.add_argument("--zona", default=ZONA_POR_DEFECTO, help="Zona horaria para las fechas UTC de Google")
    parser.add_argument("-o", "--salida", default=str(INDICES), help="Carpeta de índices y registros (por defecto ~/indices)")
    args = parser.parse_args()

    indice = carga_indice(args.indice)
    with open(Path(args.takeout).expanduser(), encoding="utf-8") as f:
        tk = json.load(f)
    if tk["fotos_raiz"] != indice["raiz"]:
        sys.exit(f"Error: el Takeout se emparejó con '{tk['fotos_raiz']}', no con '{indice['raiz']}'.")
    salida = Path(args.salida).expanduser()
    nas, bilder, trabajo = Path(args.nas), Path(args.bilder), Path(args.trabajo)
    personas = set(args.persona or PERSONAS_BILDER)
    ruta_carpetas = salida / "bilder_carpetas.txt"
    carpetas_bilder = []
    if ruta_carpetas.exists():
        carpetas_bilder = [l.strip() for l in ruta_carpetas.read_text(encoding="utf-8").splitlines()
                           if l.strip() and not l.lstrip().startswith("#")]

    cands = candidatos(tk, indice, decisiones_grupos(salida))
    decisiones = carga_decisiones(ruta_decisiones_exif(salida, indice))
    finales, _, conflictos = plan_metadatos(cands, args.zona, decisiones)
    con_conflicto = {(c["lado"], c["ruta"]) for c in conflictos if (c["ruta"], c["campo"]) not in decisiones}

    # Carpeta local con más fotos de cada día (sin contar bilder), para colocar lo que solo está en Google
    por_dia = defaultdict(Counter)
    for c in cands:
        if c["lado"] == "local" and c["estado"] != "descartar" and not es_bilder(c, carpetas_bilder, personas):
            carpeta = str(PurePath(c["ruta"]).parent)
            if carpeta != "." and (dt := fecha_de(c["a"], c["g"], args.zona, False)):
                por_dia[dt.date()][carpeta] += 1
    carpeta_del_dia = {dia: cont.most_common(1)[0][0] for dia, cont in por_dia.items()}

    ruta_log = salida / "exporta__log.csv"
    hechos = lee_log(ruta_log)
    usados = {r["destino"].lower() for r in hechos.values()}
    exportar, descartadas, pendientes = [], [], []
    for c in sorted(cands, key=lambda c: (c["lado"] != "local", c["ruta"].lower())):
        clave = (c["lado"], c["ruta"])
        if c["estado"] is None:
            pendientes.append((c, "grupo sin decidir"))
        elif c["estado"] == "descartar":
            descartadas.append(c)
        elif clave in con_conflicto:
            pendientes.append((c, "conflicto de metadatos sin contestar"))
        elif clave in hechos:
            c["destino"], c["hecho"] = hechos[clave]["destino"], True
            exportar.append(c)
        else:
            final = finales.get(clave, {})
            a_bilder = es_bilder(c, carpetas_bilder, personas)
            destino = destino_de(c, año_de(c, final, args.zona), a_bilder, carpeta_del_dia, args.zona)
            c["destino"], c["hecho"], c["final"], c["bilder"] = libre(destino, usados, nas, bilder), False, final, a_bilder
            usados.add(c["destino"].lower())
            exportar.append(c)

    nuevos = [c for c in exportar if not c["hecho"]]
    print(f"Biblioteca: {indice['raiz']}\nTakeout:    {tk['takeout_raiz']}\nNAS:        {nas}  (bilder: {bilder})\n")
    print(f"Para exportar: {len(exportar)}  (ya en el NAS {len(exportar) - len(nuevos)}, nuevos {len(nuevos)}, "
          f"{format_size(sum(c['a']['tamano'] for c in nuevos))})")
    print(f"  de los nuevos: {sum(c['lado'] == 'local' for c in nuevos)} locales, "
          f"{sum(c['lado'] == 'google' for c in nuevos)} solo de Google, {sum(c['bilder'] for c in nuevos)} a bilder/, "
          f"{sum(bool(c['final']) for c in nuevos)} con metadatos que escribir")
    print(f"Descartadas: {len(descartadas)}  ({sum(c['lado'] == 'local' for c in descartadas)} locales se copian a "
          f"{trabajo / 'descartadas'})")
    print(f"Pendientes:  {len(pendientes)}")
    for motivo, n in Counter(m for _, m in pendientes).most_common():
        print(f"  {n:6}  {motivo}")

    with open(salida / "pendientes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lado", "ruta", "motivo"])
        w.writerows([c["lado"], c["ruta"], m] for c, m in pendientes)
    with open(salida / "exporta_plan.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lado", "ruta", "destino", "ya_exportado", "bilder", "metadatos"])
        for c in exportar:
            w.writerow([c["lado"], c["ruta"], c["destino"], "sí" if c["hecho"] else "", "sí" if c.get("bilder") else "",
                        json.dumps(c.get("final", {}), ensure_ascii=False) if c.get("final") else ""])
    print(f"\nPlan en '{salida / 'exporta_plan.csv'}', pendientes en '{salida / 'pendientes.csv'}'")

    if not args.ejecutar:
        print("\nModo prueba: no se ha copiado nada. Añade --ejecutar (y --limite 50 la primera vez).")
        return

    exiftool = busca_exiftool(args.exiftool)
    for d in (nas, bilder):
        if not d.is_dir():
            sys.exit(f"\nError: el NAS no está montado en '{d}'.")
    try:
        (trabajo / "staging").mkdir(parents=True, exist_ok=True)
    except OSError as e:
        sys.exit(f"\nError: no puedo crear '{trabajo}' ({e.strerror}). Créala con:\n"
                 f"  sudo mkdir -p {trabajo} && sudo chown $USER: {trabajo}")
    staging = trabajo / "staging"

    # Descartadas locales: copia para mirarlas antes de retirar ~/Pictures
    # (las que ya no están en ~/Pictures se borraron a mano: no hay nada que copiar)
    a_copiar = [c for c in descartadas if c["lado"] == "local" and c["abs"].exists()
                and not (trabajo / "descartadas" / "local" / c["ruta"]).exists()]
    if a_copiar:
        total = sum(c["a"]["tamano"] for c in a_copiar)
        if shutil.disk_usage(trabajo).free < total * 1.1:
            sys.exit(f"Error: no caben las descartadas en '{trabajo}' ({format_size(total)}).")
        print(f"\nCopiando {len(a_copiar)} descartadas locales ...")
        for c in a_copiar:
            d = trabajo / "descartadas" / "local" / c["ruta"]
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(c["abs"], d)

    if args.limite is not None:
        nuevos = nuevos[:args.limite]
    if not nuevos:
        print("\nNada nuevo que exportar.")
        return
    cuenta = Counter()
    momento = datetime.now().isoformat(timespec="seconds")
    existe = ruta_log.exists()
    print(f"\nExportando {len(nuevos)} archivos ...")
    with open(ruta_log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not existe:
            w.writerow(["momento", "lado", "ruta", "destino", "resultado", "huella", "metadatos"])
        for i in range(0, len(nuevos), LOTE):
            lote = nuevos[i:i + LOTE]
            if shutil.disk_usage(staging).free < sum(c["a"]["tamano"] for c in lote) * 2 + 2**30:
                sys.exit(f"\nError: poco espacio en '{staging}'.")
            resultado = {}
            for c in lote:
                try:
                    copia_a_staging(c, staging / c["destino"])
                except OSError as e:
                    resultado[id(c)] = f"ERROR al copiar a staging: {e}"
            # Metadatos: un exiftool por lote, solo lo que tiene cambios y se puede escribir
            por_archivo = {}
            for c in lote:
                if id(c) in resultado or not c["final"]:
                    continue
                entrada = dict(c["a"], tipo="JPEG") if c["a"].get("tipo") == "GZIP" else c["a"]
                if not escribible(entrada):
                    resultado[id(c)] = "ok (sin metadatos: formato no escribible)"
                    continue
                por_archivo[c["destino"]] = [x for campo, valor in c["final"].items()
                                             for x in asignaciones(entrada, campo, valor)]
            if por_archivo:
                final_de = {c["destino"]: c["final"] for c in lote}
                avisos = escribe(exiftool, staging, por_archivo, crudo=False)
                leidos = lee_staging(exiftool, staging, por_archivo)
                # Si no ha quedado bien suele ser un EXIF roto (p. ej. Samsung GT-I8190): se rehace el bloque EXIF
                # a partir de sus propias etiquetas (la imagen no se toca) y se vuelve a escribir
                fallidos = {d: v for d, v in por_archivo.items()
                            if not comprueba(final_de[d], leidos.get(str(staging / d), {}))}
                if fallidos:
                    for d in fallidos:
                        rehaz_exif(exiftool, staging / d)
                    avisos += escribe(exiftool, staging, fallidos, crudo=False)
                    leidos.update(lee_staging(exiftool, staging, fallidos))
                # Si ni así: JPEG que exiftool no puede reescribir (p. ej. panorámicas de Samsung sin marcador de fin).
                # Va tal cual y los metadatos en un .xmp al lado, que Immich lee
                for d, cambios in fallidos.items():
                    if comprueba(final_de[d], leidos.get(str(staging / d), {})):
                        continue
                    c = next(c for c in lote if c["destino"] == d)
                    copia_a_staging(c, staging / d)
                    escribe_xmp(exiftool, staging / d, cambios)
                    if comprueba(final_de[d], lee_staging(exiftool, staging, {d + ".xmp": None}).get(str(staging / d) + ".xmp", {})):
                        resultado[id(c)] = "ok (metadatos en .xmp: el archivo no se puede escribir)"
                for c in lote:
                    if id(c) in resultado:
                        continue
                    if c["destino"] in por_archivo and not comprueba(c["final"], leidos.get(str(staging / c["destino"]), {})):
                        resultado[id(c)] = "ERROR: los metadatos no han quedado bien"
                    elif c["destino"] in fallidos:
                        cuenta["EXIF roto rehecho"] += 1
                if avisos.strip():
                    print("\n  exiftool avisa:\n    " + "\n    ".join(avisos.strip().splitlines()[:5]))
            for c in lote:
                origen, destino = staging / c["destino"], ruta_nas(c["destino"], nas, bilder)
                xmp = Path(str(origen) + ".xmp")
                r = resultado.get(id(c), "ok")
                h = ""
                if r.startswith("ok"):
                    try:
                        copia_a_nas(origen, destino)
                        h = huella_completa(str(origen), origen.stat().st_size)
                        if huella_completa(str(destino), destino.stat().st_size) != h:
                            destino.unlink()
                            r = "ERROR: la copia del NAS no coincide, borrada"
                        elif xmp.exists():
                            copia_a_nas(xmp, Path(str(destino) + ".xmp"))
                    except OSError as e:
                        r = f"ERROR al copiar al NAS: {e}"
                for x in (origen, xmp):
                    if x.exists():
                        x.unlink()
                if r.startswith("ok") and args.liberar_takeout and c["lado"] == "google":
                    try:
                        c["abs"].unlink()
                    except OSError:
                        cuenta["no se pudo borrar del Takeout"] += 1
                cuenta[r.split(":")[0]] += 1
                w.writerow([momento, c["lado"], c["ruta"], c["destino"], r, h,
                            json.dumps(c["final"], ensure_ascii=False) if c["final"] else ""])
                if not r.startswith("ok"):
                    print(f"\n  {r}: {c['ruta']}")
            f.flush()
            print(f"\r  {min(i + LOTE, len(nuevos))}/{len(nuevos)}", end="", flush=True)
    print("\n")
    for r, n in sorted(cuenta.items()):
        print(f"  {r}: {n}")
    print(f"\nRegistro en '{ruta_log}'. Buen momento para un snapshot del dataset en TrueNAS.")


if __name__ == "__main__":
    main()
