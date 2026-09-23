#!/usr/bin/env python3
"""Busca, dentro de un índice, carpetas cuyo contenido ya está en otra carpeta.

Sirve para limpiar el disco maestro sin revisar archivo por archivo. Tipos de resultado:

  copia exacta  la carpeta tiene exactamente los mismos contenidos que otra.
                Solo se lista UNA de las dos (la de ruta más profunda/larga), la otra se conserva.
  contenida     todos sus archivos están también en otra carpeta mayor.
  casi          al menos --umbral (por defecto 90 %) de sus archivos están en otra carpeta;
                se indican los que faltan para revisarlos antes de borrar nada.

Los archivos se comparan por contenido, así que no importan los nombres. Solo se muestran
las carpetas "más altas": si una carpeta aparece, sus subcarpetas no se repiten.

"Carpeta/·" significa solo los archivos sueltos de esa carpeta, sin sus subcarpetas. Así se
detectan también archivos repetidos entre una carpeta y una de sus propias subcarpetas.

Sin opciones no borra nada. Con --borrar pregunta, grupo a grupo, qué hacer con cada par de
carpetas A / B. Solo se borran los archivos que están en las dos; en los grupos "casi" los
archivos que solo existen en una de ellas no se tocan nunca. Para encontrar solapamientos
parciales (p. ej. una carpeta y su subcarpeta con la mitad de canciones repetidas) baja el
umbral: -u 0.5.

  [a]  conservar A: borrar en B los archivos que también están en A
  [b]  conservar B: borrar en A los archivos que también están en B
  [n]  no borrar nada (también con Intro)
  [l]  listar los archivos del grupo      [q]  terminar

Antes de borrar cada archivo se comprueba con el hash completo que la copia que se conserva
existe y es idéntica; si no, ese archivo no se borra. Las carpetas que quedan vacías se eliminan.
Si algún contenido tiene una tercera copia fuera de A y B, se avisa: vuelve a ejecutar --borrar
para tratarla. Al terminar se actualiza el índice (copia del original en .json.bak) y se deja un
registro CSV de lo borrado junto al índice (borrados_<índice>.csv, se va ampliando).
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePath

from indexa import BASURA, huella_completa


def format_size(bytes_size: float) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"


SUELTOS = "/·"  # sufijo para "solo los archivos directos de la carpeta"


def base(c: str) -> str:
    return c[:-len(SUELTOS)] if c.endswith(SUELTOS) else c


def dentro(ruta: str, c: str) -> bool:
    """¿El archivo ruta pertenece a la carpeta (o grupo de sueltos) c?"""
    if c.endswith(SUELTOS):
        return str(PurePath(ruta).parent) == base(c)
    return ruta.startswith(c + "/")


def incluida(c: str, b: str) -> bool:
    """¿Todos los archivos de c están dentro de b (por estructura, no por contenido)?"""
    if b.endswith(SUELTOS):
        return c == b
    return base(c) == b or base(c).startswith(b + "/")


def emparentadas(a: str, b: str) -> bool:
    """¿Comparten archivos a y b por estar una dentro de la otra?"""
    return incluida(a, b) or incluida(b, a)


def nombre(c: str) -> str:
    return f"{base(c)}  (solo archivos sueltos, sin subcarpetas)" if c.endswith(SUELTOS) else c


def borrar_interactivo(ruta_indice: str, indice: dict, grupos: list, contenido: dict, todas: dict, papelera: bool):
    raiz = Path(indice["raiz"])
    if not raiz.is_dir():
        print(f"\nError: '{raiz}' no está montado; no se puede borrar nada.")
        return
    por_ruta = {a["ruta"]: a for a in indice["archivos"]}
    vivos = {r for rs in todas.values() for r in rs}
    borrados = []  # (ruta, huella, copia conservada)
    cache_hash: dict[str, str] = {}

    def hash_real(ruta: str) -> str | None:
        """Hash completo si el archivo sigue como en el índice; None si ha cambiado o no existe."""
        if ruta not in cache_hash:
            a = por_ruta[ruta]
            try:
                st = (raiz / ruta).stat()
                ok = st.st_size == a["tamano"] and int(st.st_mtime) == a["mtime"]
                cache_hash[ruta] = huella_completa(str(raiz / ruta), st.st_size) if ok else None
            except OSError:
                cache_hash[ruta] = None
        return cache_hash[ruta]

    def elimina(ruta: Path):
        if papelera:
            subprocess.run(["gio", "trash", str(ruta)], check=True)
        else:
            ruta.unlink()

    def limpia_carpetas(carpeta: str):
        """Quita, de abajo arriba, las carpetas vacías (o con solo basura de Windows) dentro de carpeta."""
        if carpeta.endswith(SUELTOS):
            carpeta = base(carpeta)
            recorrido = [(str(raiz / carpeta), None, None)]  # solo esa carpeta, sin tocar subcarpetas
        else:
            recorrido = os.walk(raiz / carpeta, topdown=False)
        for dirpath, dirnames, filenames in recorrido:
            try:
                restos = os.listdir(dirpath)
                if restos and all(n.lower() in BASURA and os.path.isfile(os.path.join(dirpath, n)) for n in restos):
                    for n in restos:
                        elimina(Path(dirpath) / n)
                        borrados.append((os.path.relpath(os.path.join(dirpath, n), raiz), "", "basura"))
                if not os.listdir(dirpath):
                    os.rmdir(dirpath)
            except OSError:
                pass
        # Y las carpetas padre que se hayan quedado vacías, sin salir de la raíz
        padre = (raiz / carpeta).parent
        while padre != raiz and padre.is_dir() and not os.listdir(padre):
            padre.rmdir()
            padre = padre.parent

    def borra_lado(lado: str, conserva: str, comunes: set):
        n_ok = n_mal = liberado = 0
        for h in sorted(comunes, key=lambda h: min(todas[h])):
            a_borrar = [r for r in todas[h] if dentro(r, lado) and r in vivos]
            if not a_borrar:
                continue
            copia = next((r for r in todas[h] if dentro(r, conserva) and r in vivos and hash_real(r)), None)
            for r in a_borrar:
                if not hash_real(r):
                    print(f"    No se borra (ha cambiado o desaparecido desde que se indexó; vuelve a indexar): {r}")
                    n_mal += 1
                elif not copia or hash_real(r) != hash_real(copia):
                    print(f"    No se borra (no hay en {conserva} una copia idéntica que conservar): {r}")
                    n_mal += 1
                else:
                    try:
                        elimina(raiz / r)
                    except (OSError, subprocess.CalledProcessError) as e:
                        print(f"    ERROR borrando {r}: {e}")
                        n_mal += 1
                        continue
                    vivos.discard(r)
                    borrados.append((r, h, copia))
                    n_ok += 1
                    liberado += por_ruta[r]["tamano"]
        limpia_carpetas(lado)
        print(f"    Borrados {n_ok} archivos ({format_size(liberado)}) en {nombre(lado)}" + (f"; {n_mal} no borrados" if n_mal else ""))

    print(f"\n=== Borrado interactivo ({'a la papelera' if papelera else 'definitivo'}) ===")
    terceras_total = 0
    for i, (tipo, A, B) in enumerate(grupos, 1):
        comunes = contenido[A] & contenido[B]
        en_A = [r for h in comunes for r in todas[h] if dentro(r, A) and r in vivos]
        en_B = [r for h in comunes for r in todas[h] if dentro(r, B) and r in vivos]
        if not en_A or not en_B:
            continue  # ya resuelto por una decisión anterior
        terceras = {h: [r for r in todas[h] if r in vivos and not dentro(r, A) and not dentro(r, B)] for h in comunes}
        terceras = {h: rs for h, rs in terceras.items() if rs}
        tam = lambda rs: format_size(sum(por_ruta[r]["tamano"] for r in rs))

        print(f"\n[{i}/{len(grupos)}] {tipo}" + ("  (solo se borran los archivos comunes; los únicos se quedan)" if tipo == "casi" else ""))
        print(f"  A: {nombre(A)}   ({len(en_A)} archivos en común, {tam(en_A)})")
        print(f"  B: {nombre(B)}   ({len(en_B)} archivos en común, {tam(en_B)})")
        if terceras:
            terceras_total += len(terceras)
            carpetas_3 = sorted({str(PurePath(r).parent) for rs in terceras.values() for r in rs})
            print(f"  Nota: {len(terceras)} de estos contenidos tienen además otra copia fuera de A y B, en: "
                  f"{', '.join(carpetas_3[:3])}{' ...' if len(carpetas_3) > 3 else ''}")
            print("        Vuelve a ejecutar --borrar después para tratarla (con -m 1 si esa carpeta tiene pocos archivos).")
        while True:
            op = input("  [a] conservar A (borrar en B)  [b] conservar B (borrar en A)  [n] no borrar  [l] listar  [q] salir > ").strip().lower()
            if op == "l":
                for etq, rs in (("A", en_A), ("B", en_B)):
                    for r in sorted(rs):
                        print(f"    {etq}  {r}")
                continue
            if op in ("a", "b", "n", "", "q"):
                break
        if op == "q":
            break
        if op == "a":
            borra_lado(B, A, comunes)
        elif op == "b":
            borra_lado(A, B, comunes)

    if not borrados:
        print("\nNo se ha borrado nada.")
        return

    # Actualizar el índice para que la siguiente ejecución parta del estado real
    shutil.copy2(ruta_indice, ruta_indice + ".bak")
    quitados = {r for r, _, _ in borrados}
    indice["archivos"] = [a for a in indice["archivos"] if a["ruta"] not in quitados]
    indice["num_archivos"] = len(indice["archivos"])
    indice["tamano_total"] = sum(a["tamano"] for a in indice["archivos"])
    with open(ruta_indice, "w", encoding="utf-8") as f:
        json.dump(indice, f, ensure_ascii=False, indent=0)

    registro = Path(ruta_indice).with_name(f"borrados_{Path(ruta_indice).stem}.csv")
    nuevo = not registro.exists()
    fecha = datetime.now().isoformat(timespec="seconds")
    with open(registro, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if nuevo:
            writer.writerow(["fecha", "borrado", "huella", "copia_conservada"])
        writer.writerows((fecha, *b) for b in borrados)
    print(f"\n{len(borrados)} archivos borrados. Registro en '{registro}'. Índice actualizado (original en .bak).")
    if terceras_total:
        print(f"Quedan {terceras_total} contenidos con una tercera copia: vuelve a ejecutar con --borrar (y -m 1 si no aparecen).")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("indice", help="Índice generado con indexa.py (.json)")
    parser.add_argument("-u", "--umbral", type=float, default=0.9, help="Fracción mínima para 'casi' (por defecto 0.9; 1 = solo completas)")
    parser.add_argument("-m", "--minimo", type=int, default=3, help="Ignorar carpetas con menos archivos (por defecto 3)")
    parser.add_argument("-o", "--csv", help="Ruta del CSV (por defecto duplicados_<disco>__<carpeta>.csv junto al índice)")
    parser.add_argument("--borrar", action="store_true", help="Preguntar grupo a grupo qué copia borrar (ver arriba)")
    parser.add_argument("--papelera", action="store_true", help="Con --borrar, mandar a la papelera en vez de borrar definitivamente")
    args = parser.parse_args()

    with open(args.indice, encoding="utf-8") as f:
        indice = json.load(f)

    # carpeta -> huellas de todo lo que cuelga de ella (recursivo)
    contenido: dict[str, set[str]] = defaultdict(set)
    tamanos: dict[str, int] = {}
    rutas_de: dict[tuple[str, str], str] = {}  # (carpeta, huella) -> una ruta, para listar faltantes
    todas: dict[str, list[str]] = defaultdict(list)
    for a in indice["archivos"]:
        if not a.get("huella") or PurePath(a["ruta"]).name.lower() in BASURA:
            continue
        h = a["huella"]
        tamanos[h] = a["tamano"]
        todas[h].append(a["ruta"])
        partes = PurePath(a["ruta"]).parts[:-1]
        for i in range(1, len(partes) + 1):
            carpeta = "/".join(partes[:i])
            contenido[carpeta].add(h)
            rutas_de.setdefault((carpeta, h), a["ruta"])
        if partes:
            sueltos = "/".join(partes) + SUELTOS
            contenido[sueltos].add(h)
            rutas_de.setdefault((sueltos, h), a["ruta"])

    # Los "sueltos" solo tienen sentido en carpetas que además tienen subcarpetas
    con_subcarpetas = {str(PurePath(c).parent) for c in contenido if not c.endswith(SUELTOS) and "/" in c}
    for c in [c for c in contenido if c.endswith(SUELTOS) and base(c) not in con_subcarpetas]:
        del contenido[c]

    # huella -> carpetas que la contienen
    carpetas_con: dict[str, list[str]] = defaultdict(list)
    for carpeta, hs in contenido.items():
        for h in hs:
            carpetas_con[h].append(carpeta)

    def peso(c: str) -> tuple:
        # Cuál se conserva en una copia exacta: la menos profunda y, a igualdad, la más corta
        return (c.count("/"), len(c), c.lower())

    def tamano_carpeta(c):
        return sum(tamanos[h] for h in contenido[c])

    # 1. Candidatas: para cada carpeta, las otras carpetas que contienen al menos el umbral de sus archivos
    candidatas = {}
    for carpeta, hs in contenido.items():
        if len(hs) < args.minimo:
            continue
        coincidencias = defaultdict(int)
        for h in hs:
            for otra in carpetas_con[h]:
                coincidencias[otra] += 1
        opciones, descartadas = [], []
        for otra, n in coincidencias.items():
            if emparentadas(carpeta, otra) or n / len(hs) < args.umbral:
                continue
            exacta = n == len(hs) == len(contenido[otra])
            if exacta and peso(carpeta) < peso(otra):
                descartadas.append((n, otra))  # en copias exactas solo sobra una de las dos
            elif not exacta and contenido[otra] <= hs:
                descartadas.append((n, otra))  # la otra está contenida en esta: la que sobra es la otra
            else:
                opciones.append((n, otra))
        # Tampoco vale una carpeta que solo coincide gracias a una subcarpeta descartada
        opciones = [(n, otra) for n, otra in opciones
                    if not any(d != otra and incluida(d, otra) and nd >= n for nd, d in descartadas)]
        if opciones:
            # Mayor coincidencia primero y, a igualdad, la carpeta más pequeña (más específica)
            opciones.sort(key=lambda o: (-o[0], len(contenido[o[1]])))
            candidatas[carpeta] = opciones

    # 2. Elegir qué se puede borrar sin perder nada, de una en una. Una carpeta no se propone si
    #    otra propuesta depende de ella (o de algo dentro/encima de ella) como copia, y la copia
    #    elegida debe seguir teniendo los archivos después de borrar las propuestas anteriores.
    def bajo(ruta: str, carpetas) -> bool:
        return any(dentro(ruta, c) for c in carpetas)

    def orden_proceso(c):
        completa = candidatas[c][0][0] == len(contenido[c])
        return (not completa, -tamano_carpeta(c), peso(c))

    borradas, protegidas, finales = [], [], {}
    for carpeta in sorted(candidatas, key=orden_proceso):
        if any(emparentadas(carpeta, x) for x in borradas + protegidas):
            continue
        hs = contenido[carpeta]
        for _, otra in candidatas[carpeta]:
            if any(incluida(otra, b) for b in borradas):
                continue  # la copia está dentro de algo que ya se va a borrar
            presentes = {h for h in hs
                         if any(dentro(r, otra) and not bajo(r, borradas) for r in todas[h])}
            if len(presentes) / len(hs) < args.umbral:
                continue
            # Mostrar la subcarpeta más concreta de "otra" que sigue teniendo todas esas copias
            for sub in sorted((c for c in contenido if c != otra and incluida(c, otra) and presentes <= contenido[c]
                               and not any(incluida(c, b) for b in borradas)), key=lambda c: len(contenido[c]))[:1]:
                otra = sub
            tipo = "copia exacta" if presentes == hs == contenido[otra] else ("contenida" if presentes == hs else "casi")
            faltan = sorted(rutas_de[(carpeta, h)] for h in hs - presentes)
            finales[carpeta] = (tipo, otra, len(presentes) / len(hs), faltan)
            borradas.append(carpeta)
            protegidas.append(otra)
            break

    orden = sorted(finales, key=lambda c: -tamano_carpeta(c))
    ahorro = 0
    print(f"Índice: {indice['disco']}  {indice['raiz']}  (indexado {indice['fecha']})\n")
    for c in orden:
        tipo, otra, frac, faltan = finales[c]
        t = tamano_carpeta(c)
        if tipo != "casi":
            ahorro += t
        print(f"[{tipo}{'' if tipo != 'casi' else f' {frac:.0%}'}] {format_size(t):>10}  {len(contenido[c]):5} arch  {nombre(c)}")
        print(f"{'':32}en  {nombre(otra)}")
        for r in faltan[:5]:
            print(f"{'':32}  solo aquí: {r}")
        if len(faltan) > 5:
            print(f"{'':32}  ... y {len(faltan) - 5} más (ver CSV)")

    duplicados_totales = sum(tamanos[h] * (len(rs) - 1) for h, rs in todas.items())
    print(f"\n{len(orden)} carpetas. Borrar las 'copia exacta' y 'contenida' liberaría {format_size(ahorro)}.")
    print(f"Espacio total ocupado por archivos duplicados en el índice: {format_size(duplicados_totales)}")

    ruta_csv = Path(args.csv) if args.csv else Path(args.indice).with_name(f"duplicados_{Path(args.indice).stem}.csv")
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["tipo", "porcentaje", "carpeta", "archivos", "tamano", "esta_en", "archivos_que_faltan"])
        for c in orden:
            tipo, otra, frac, faltan = finales[c]
            writer.writerow([tipo, f"{frac:.0%}", c, len(contenido[c]), tamano_carpeta(c), otra, " | ".join(faltan)])
    print(f"Detalle en '{ruta_csv}'")

    if args.borrar:
        grupos = [(finales[c][0], c, finales[c][1]) for c in orden]
        borrar_interactivo(args.indice, indice, grupos, contenido, todas, args.papelera)


if __name__ == "__main__":
    main()
