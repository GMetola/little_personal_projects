#!/usr/bin/env python3
"""Busca archivos duplicados dentro de un índice y ayuda a quedarse con una sola copia.

Los archivos se comparan por contenido (huella), así que no importan los nombres. Todos los
contenidos que están exactamente en los mismos sitios forman un grupo, y los grupos se
muestran de mayor a menor tamaño duplicado. Cada contenido pertenece a un solo grupo.

  - Si las carpetas de las copias acaban igual (Rock/Mumford/CD1 y Copias/Mumford/CD1), esa
    parte común se ignora: un árbol copiado entero sale como un único grupo Rock ↔ Copias.
  - Los duplicados dentro de una misma carpeta (foto.jpg / foto (1).jpg) salen uno a uno.

Sin opciones solo muestra el informe y no borra nada. Con --borrar pregunta grupo a grupo:

  a, b, c...  letras de los sitios (o de los nombres, en una misma carpeta) donde CONSERVAR,
              separadas por coma: "a" o "a, c". Se saltan l, n y q.
  [n]         no borrar nada (también con Intro)
  [l]         listar los archivos del grupo      [q]  terminar

Para cada sitio se indica qué % suponen esos duplicados sobre los archivos directos de sus
carpetas, se avisa si una carpeta tiene más de 50 archivos sueltos o menos de 5, y se sugiere
un sitio (preferencia: carpeta de 5 a 50 archivos, luego mayor %, luego ruta más corta).

Borrado:
  - Por defecto todo va a la papelera. Con --sin-papelera, lo que decides a mano se borra
    definitivamente.
  - --auto-sitios aplica la sugerencia sin preguntar; --auto-nombres conserva el nombre más
    simple en los duplicados de una misma carpeta. Lo automático va SIEMPRE a la papelera y se
    detalla en pantalla archivo a archivo.
  - Antes de borrar cada archivo se comprueba con el hash completo que la copia que se conserva
    existe y es idéntica; si no, ese archivo no se borra.
  - Si en un sitio conservado quedan varias copias en la misma carpeta, se pregunta después
    cuál conservar, en la misma ejecución.
  - Las carpetas que quedan vacías se eliminan. Se actualiza el índice (copia en .json.bak) y
    se amplía el registro borrados_<índice>.csv junto al índice.
"""

import argparse
import csv
import heapq
import itertools
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePath

from indexa import BASURA, huella_completa

LETRAS = [c for c in "abcdefghijkmoprstuvwxyz"]  # sin l, n, q: son órdenes
MUCHOS, POCOS = 50, 5
MARCAS_COPIA = re.compile(r"(\s*\(\d+\)$)|(\s*-\s*copia)|(^copy of )|(^copia de )|(-\d$)", re.IGNORECASE)
CABECERA_REGISTRO = ["fecha", "modo", "destino", "borrado", "huella", "copia_conservada"]


def format_size(bytes_size: float) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"


def carpeta_de(ruta: str) -> str:
    return str(PurePath(ruta).parent)


def muestra(carpeta: str) -> str:
    return "(raíz)" if carpeta == "." else carpeta


def letras(n: int) -> list[str]:
    if n <= len(LETRAS):
        return LETRAS[:n]
    return ["".join(p) for p in itertools.product(LETRAS, repeat=2)][:n]


def sufijo_comun(carpetas) -> int:
    """Nº de componentes finales comunes a todas las carpetas, dejando al menos uno en cada una."""
    partes = [PurePath(c).parts if c != "." else () for c in carpetas]
    k = 0
    while all(len(p) > k + 1 for p in partes) and len({p[-1 - k] for p in partes}) == 1:
        k += 1
    return k


def ancestro_comun(carpetas) -> str:
    partes = [PurePath(c).parts if c != "." else () for c in carpetas]
    comun = []
    for trozos in zip(*partes):
        if len(set(trozos)) != 1:
            break
        comun.append(trozos[0])
    return "/".join(comun) or "."


def nombre_mas_simple(rutas: list[str]) -> str:
    def clave(r):
        nombre = PurePath(r).stem
        return (bool(MARCAS_COPIA.search(nombre)), len(PurePath(r).name), PurePath(r).name.lower())
    return min(rutas, key=clave)


def construye_grupos(todas: dict, tamanos: dict) -> list[dict]:
    """Agrupa los contenidos duplicados por el conjunto de sitios donde están."""
    por_clave = {}
    for h, rs in todas.items():
        if len(rs) < 2:
            continue
        padres = {carpeta_de(r) for r in rs}
        if len(padres) == 1:
            grupo = {"tipo": "misma", "opciones": [[r] for r in sorted(rs)], "contenidos": {h: rs}}
            por_clave[("misma", h)] = grupo
            continue
        k = sufijo_comun(padres)
        sitio_de = {}
        for r in rs:
            partes = PurePath(carpeta_de(r)).parts
            sitio_de[r] = "/".join(partes[:len(partes) - k]) if partes else "."
        clave = ("sitios", frozenset(sitio_de.values()))
        grupo = por_clave.setdefault(clave, {"tipo": "sitios", "sitios": defaultdict(list), "contenidos": {}})
        grupo["contenidos"][h] = rs
        for r, s in sitio_de.items():
            grupo["sitios"][s].append(r)
    grupos = list(por_clave.values())
    for g in grupos:
        if g["tipo"] == "sitios":
            g["opciones"] = [sorted(g["sitios"][s]) for s in sorted(g["sitios"], key=str.lower)]
        g["bytes"] = sum(tamanos[h] * (len(rs) - 1) for h, rs in g["contenidos"].items())
    return grupos


def describe_opcion(rutas: list[str], directos: dict) -> dict:
    carpetas = sorted({carpeta_de(r) for r in rutas})
    total = sum(directos[c] for c in carpetas)
    raiz = ancestro_comun(carpetas)
    return {
        "carpetas": carpetas,
        "nombre": muestra(carpetas[0]) if len(carpetas) == 1 else f"{muestra(raiz)}  ({len(carpetas)} subcarpetas)",
        "n": len(rutas),
        "total": total,
        "pct": len(rutas) / total if total else 0,
        "max_directos": max(directos[c] for c in carpetas),
        "en_rango": all(POCOS <= directos[c] <= MUCHOS for c in carpetas),
        "profundidad": raiz.count("/") + (raiz != "."),
    }


def avisos(d: dict) -> str:
    if d["max_directos"] > MUCHOS:
        return f"⚠ {d['max_directos']} archivos sueltos"
    if d["total"] < POCOS:
        return f"pocos archivos ({d['total']})"
    return ""


def sugerencia(descs: list[dict]) -> tuple[int, str]:
    i = max(range(len(descs)), key=lambda i: (descs[i]["en_rango"], descs[i]["pct"],
                                              -descs[i]["profundidad"], -len(descs[i]["nombre"])))
    d = descs[i]
    motivo = f"{d['n']} archivos, {d['pct']:.0%}, {'dentro' if d['en_rango'] else 'fuera'} de {POCOS}-{MUCHOS}"
    return i, motivo


def borrar_interactivo(ruta_indice: str, indice: dict, grupos: list, todas: dict, tamanos: dict,
                       directos: dict, sin_papelera: bool, auto_sitios: bool, auto_nombres: bool):
    raiz = Path(indice["raiz"])
    if not raiz.is_dir():
        print(f"\nError: '{raiz}' no está montado; no se puede borrar nada.")
        return
    por_ruta = {a["ruta"]: a for a in indice["archivos"]}
    vivos = {r for rs in todas.values() for r in rs}
    borrados = []  # (modo, destino, ruta, huella, copia conservada)
    cache_hash: dict[str, str | None] = {}
    resumen = defaultdict(lambda: [0, 0])  # (modo, destino) -> [archivos, bytes]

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

    def elimina(ruta: Path, papelera: bool):
        if papelera:
            subprocess.run(["gio", "trash", str(ruta)], check=True, capture_output=True)
        else:
            ruta.unlink()

    def limpia_carpeta(carpeta: str, papelera: bool, modo: str):
        """Quita la carpeta si ha quedado vacía (o solo con basura de Windows), y sus padres vacíos."""
        ruta = raiz / carpeta
        while ruta != raiz and ruta.is_dir():
            try:
                restos = os.listdir(ruta)
                if restos and all(n.lower() in BASURA and (ruta / n).is_file() for n in restos):
                    for n in restos:
                        elimina(ruta / n, papelera)
                        borrados.append((modo, "papelera" if papelera else "definitivo",
                                         os.path.relpath(ruta / n, raiz), "", "basura"))
                if os.listdir(ruta):
                    return
                ruta.rmdir()
            except (OSError, subprocess.CalledProcessError):
                return
            ruta = ruta.parent

    cola, contador = [], itertools.count()

    def encola(grupo):
        heapq.heappush(cola, (-grupo["bytes"], next(contador), grupo))

    for g in grupos:
        encola(g)

    def aplica(grupo, conservar: set, modo: str, detalle: bool):
        papelera = modo == "auto" or not sin_papelera
        destino = "papelera" if papelera else "definitivo"
        n_ok = n_mal = liberado = 0
        tocadas = set()
        for h, rs in grupo["contenidos"].items():
            rs_vivas = [r for r in rs if r in vivos]
            quedan = [r for i, op in enumerate(grupo["opciones"]) if i in conservar for r in op if r in rs_vivas]
            fuera = [r for i, op in enumerate(grupo["opciones"]) if i not in conservar for r in op if r in rs_vivas]
            if not fuera:
                continue
            ref = next((r for r in quedan if hash_real(r)), None)
            for r in fuera:
                if not ref:
                    print(f"    No se borra (ninguna copia a conservar está como en el índice; vuelve a indexar): {r}")
                    n_mal += 1
                elif not hash_real(r):
                    print(f"    No se borra (ha cambiado o desaparecido desde que se indexó; vuelve a indexar): {r}")
                    n_mal += 1
                elif hash_real(r) != hash_real(ref):
                    print(f"    No se borra (no es idéntico a la copia que se conserva, {ref}): {r}")
                    n_mal += 1
                else:
                    try:
                        elimina(raiz / r, papelera)
                    except (OSError, subprocess.CalledProcessError) as e:
                        motivo = e.stderr.decode(errors="replace").strip() if isinstance(e, subprocess.CalledProcessError) else str(e)
                        print(f"    ERROR, no se borra {r}: {motivo}")
                        if "Permission denied" in motivo or "Permiso denegado" in motivo:
                            print(f"      La carpeta es de solo lectura (típico de copias desde Windows). Para arreglarlo:\n"
                                  f"      chmod u+w '{raiz / carpeta_de(r)}'")
                        n_mal += 1
                        continue
                    vivos.discard(r)
                    borrados.append((modo, destino, r, h, ref))
                    tocadas.add(carpeta_de(r))
                    n_ok += 1
                    liberado += por_ruta[r]["tamano"]
                    if detalle:
                        print(f"    → {destino}: {r}\n        queda: {ref}")
            # Varias copias en una misma carpeta conservada: preguntar después cuál dejar
            por_carpeta = defaultdict(list)
            for r in quedan:
                por_carpeta[carpeta_de(r)].append(r)
            for rs_c in por_carpeta.values():
                if len(rs_c) > 1 and grupo["tipo"] == "sitios":
                    encola({"tipo": "misma", "opciones": [[r] for r in sorted(rs_c)],
                            "contenidos": {h: rs_c}, "bytes": tamanos[h] * (len(rs_c) - 1)})
        for c in tocadas:
            limpia_carpeta(c, papelera, modo)
        resumen[(modo, destino)][0] += n_ok
        resumen[(modo, destino)][1] += liberado
        print(f"    {'Enviados a la papelera' if papelera else 'Borrados'} {n_ok} archivos ({format_size(liberado)})"
              + (f"; {n_mal} no borrados" if n_mal else ""))

    print(f"\n=== Borrado ({'definitivo' if sin_papelera else 'a la papelera'} en lo manual; "
          f"lo automático siempre a la papelera) ===")
    hechos = 0
    while cola:
        _, _, grupo = heapq.heappop(cola)
        opciones = [[r for r in op if r in vivos] for op in grupo["opciones"]]
        if sum(1 for op in opciones if op) < 2:
            continue
        grupo["opciones"] = opciones
        hechos += 1
        etq = letras(len(opciones))
        n_cont = len(grupo["contenidos"])
        cabecera = f"\n[{hechos}/{hechos + len(cola)}]  {format_size(grupo['bytes'])} duplicados"

        if grupo["tipo"] == "sitios":
            descs = [describe_opcion(op, directos) for op in opciones]
            sug, motivo = sugerencia(descs)
            print(f"{cabecera}, {n_cont} archivos en {len(opciones)} sitios")
            ancho = max(len(d["nombre"]) for d in descs)
            for e, d in zip(etq, descs):
                print(f"  {e}) {d['nombre']:<{ancho}}  {d['n']} de {d['total']} archivos ({d['pct']:.0%})  {avisos(d)}")
            print(f"  sugerencia: {etq[sug]}  ({motivo})")
            automatico = auto_sitios
        else:
            carpeta = carpeta_de(opciones[0][0])
            print(f"{cabecera}, {len(opciones)} copias en {muestra(carpeta)}  ({directos[carpeta]} archivos en la carpeta)")
            for e, op in zip(etq, opciones):
                print(f"  {e}) {PurePath(op[0]).name}")
            sug = opciones.index([nombre_mas_simple([op[0] for op in opciones])])
            motivo = "nombre más simple"
            automatico = auto_nombres

        if automatico:
            print(f"  AUTO: se conserva {etq[sug]}  ({motivo})")
            aplica(grupo, {sug}, "auto", detalle=True)
            continue

        while True:
            que = "sitios" if grupo["tipo"] == "sitios" else "nombres"
            op = input(f"  Letras de los {que} a CONSERVAR (p. ej. a  o  a, c)   [n] no borrar   [l] listar   [q] salir > ")
            op = op.strip().lower()
            if op in ("", "n", "q"):
                break
            if op == "l":
                for e, rs in zip(etq, opciones):
                    for r in rs:
                        print(f"    {e}  {r}")
                continue
            elegidas = [x.strip() for x in op.split(",") if x.strip()]
            if elegidas and all(x in etq for x in elegidas):
                break
            print(f"    Respuesta no válida. Usa letras de {', '.join(etq)} separadas por coma, o n / l / q.")
        if op == "q":
            break
        if op in ("", "n"):
            continue
        conservar = {etq.index(x) for x in elegidas}
        if len(conservar) == len(opciones):
            continue
        aplica(grupo, conservar, "manual", detalle=False)

    if not borrados:
        print("\nNo se ha borrado nada.")
        return

    # Actualizar el índice para que la siguiente ejecución parta del estado real
    shutil.copy2(ruta_indice, ruta_indice + ".bak")
    quitados = {b[2] for b in borrados}
    indice["archivos"] = [a for a in indice["archivos"] if a["ruta"] not in quitados]
    indice["num_archivos"] = len(indice["archivos"])
    indice["tamano_total"] = sum(a["tamano"] for a in indice["archivos"])
    with open(ruta_indice, "w", encoding="utf-8") as f:
        json.dump(indice, f, ensure_ascii=False, indent=0)

    registro = Path(ruta_indice).with_name(f"borrados_{Path(ruta_indice).stem}.csv")
    if registro.exists():
        with open(registro, newline="", encoding="utf-8") as f:
            filas = list(csv.reader(f))
        if filas and filas[0] != CABECERA_REGISTRO:
            # Registro del formato anterior: se añaden las columnas modo y destino (desconocido)
            with open(registro, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(CABECERA_REGISTRO)
                writer.writerows([fila[0], "manual", "", *fila[1:]] for fila in filas[1:])
    nuevo = not registro.exists()
    fecha = datetime.now().isoformat(timespec="seconds")
    with open(registro, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if nuevo:
            writer.writerow(CABECERA_REGISTRO)
        writer.writerows((fecha, *b) for b in borrados)

    print("\n=== Resumen ===")
    en_papelera = 0
    for (modo, destino), (n, t) in sorted(resumen.items()):
        if n:
            print(f"  {modo:6} → {destino:10}  {n} archivos  {format_size(t)}")
        if destino == "papelera":
            en_papelera += t
    print(f"Registro en '{registro}'. Índice actualizado (original en .bak).")
    if en_papelera:
        print(f"Vacía la papelera para liberar {format_size(en_papelera)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("indice", help="Índice generado con indexa.py (.json)")
    parser.add_argument("-o", "--csv", help="Ruta del CSV (por defecto duplicados_<disco>__<carpeta>.csv junto al índice)")
    parser.add_argument("--borrar", action="store_true", help="Preguntar grupo a grupo qué copias conservar")
    parser.add_argument("--sin-papelera", action="store_true", help="Lo decidido a mano se borra definitivamente (lo automático, nunca)")
    parser.add_argument("--auto-sitios", action="store_true", help="Aplicar la sugerencia en grupos de carpetas distintas (implica --borrar)")
    parser.add_argument("--auto-nombres", action="store_true", help="Conservar el nombre más simple en una misma carpeta (implica --borrar)")
    args = parser.parse_args()

    with open(args.indice, encoding="utf-8") as f:
        indice = json.load(f)

    todas: dict[str, list[str]] = defaultdict(list)
    tamanos: dict[str, int] = {}
    directos: dict[str, int] = defaultdict(int)
    for a in indice["archivos"]:
        if not a.get("huella") or PurePath(a["ruta"]).name.lower() in BASURA:
            continue
        todas[a["huella"]].append(a["ruta"])
        tamanos[a["huella"]] = a["tamano"]
        directos[carpeta_de(a["ruta"])] += 1

    grupos = sorted(construye_grupos(todas, tamanos), key=lambda g: -g["bytes"])
    total = sum(g["bytes"] for g in grupos)

    print(f"Índice: {indice['disco']}  {indice['raiz']}  (indexado {indice['fecha']})\n")
    for g in grupos[:30]:
        if g["tipo"] == "sitios":
            descs = [describe_opcion(op, directos) for op in g["opciones"]]
            print(f"{format_size(g['bytes']):>10}  {len(g['contenidos']):5} arch  en {len(descs)} sitios")
            for d in descs:
                print(f"{'':20}{d['nombre']}  ({d['n']} de {d['total']}, {d['pct']:.0%})  {avisos(d)}")
        else:
            print(f"{format_size(g['bytes']):>10}  {len(g['opciones']):5} copias en la misma carpeta: "
                  f"{muestra(carpeta_de(g['opciones'][0][0]))}")
    if len(grupos) > 30:
        print(f"... y {len(grupos) - 30} grupos más (ver CSV)")
    print(f"\n{len(grupos)} grupos. Espacio ocupado por duplicados: {format_size(total)}")

    ruta_csv = Path(args.csv) if args.csv else Path(args.indice).with_name(f"duplicados_{Path(args.indice).stem}.csv")
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["tipo", "bytes_duplicados", "archivos", "sitios"])
        for g in grupos:
            if g["tipo"] == "sitios":
                sitios = " | ".join(f"{d['nombre']} ({d['n']}/{d['total']}, {d['pct']:.0%})"
                                    for d in (describe_opcion(op, directos) for op in g["opciones"]))
                writer.writerow(["sitios", g["bytes"], len(g["contenidos"]), sitios])
            else:
                writer.writerow(["misma carpeta", g["bytes"], len(g["opciones"]), " | ".join(op[0] for op in g["opciones"])])
    print(f"Detalle en '{ruta_csv}'")

    if args.borrar or args.auto_sitios or args.auto_nombres:
        borrar_interactivo(args.indice, indice, grupos, todas, tamanos, directos,
                           args.sin_papelera, args.auto_sitios, args.auto_nombres)


if __name__ == "__main__":
    main()
