"""Sorteo del amigo invisible.

Reglas:
- Nadie se regala a sí mismo ni a nadie de su misma 'familia' (columna del CSV).
- Nadie repite a quien ya regaló en años anteriores (todos los resultado_*.csv que haya).
  Si con todos los años no hay solución, o no se encuentra en TIMEOUT segundos, se olvida
  el año más antiguo y se vuelve a probar, hasta no tener en cuenta ninguno.
- Los regalos forman una sola cadena cerrada (A -> B -> C -> ... -> A) que empieza por INICIO.

Lee amigo_invisible_<año>.csv y los resultado_amigo_invisible_<año>.csv anteriores,
y guarda resultado_amigo_invisible_<año>.csv.

Uso:
    python amigo_invisible.py               # año actual
    python amigo_invisible.py --anio 2026
    python amigo_invisible.py --timeout 30  # segundos de búsqueda por cada combinación de años
"""
import argparse
import csv
import random
import sys
import time
from datetime import datetime
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent
INICIO = None       # quien empieza la cadena
ORGANIZADOR = "Gabriel"   # a quien regala se enseña aparte, al final
TIMEOUT = 10             # segundos buscando antes de olvidar el año más antiguo
COLUMNAS = ["nombre", "email", "familia", "Exclusiones", "Regala a", "dificultad"]


class Agotado(Exception):
    """La búsqueda ha superado su límite de pasos o de tiempo."""


def leer_csv(ruta):
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def leer_participantes(año):
    ruta = BASE_PATH / f"amigo_invisible_{año}.csv"
    if not ruta.exists():
        sys.exit(f"No existe {ruta.name}: créalo copiando el del año pasado y ajusta quién participa.")
    filas = leer_csv(ruta)
    for fila in filas:
        fila["nombre"] = fila["nombre"].strip()
        fila["familia"] = (fila.get("familia") or "").strip()
        if not fila["familia"]:
            sys.exit(f"{fila['nombre']} no tiene familia en {ruta.name}")
    nombres = [f["nombre"] for f in filas]
    repetidos = {n for n in nombres if nombres.count(n) > 1}
    if repetidos:
        sys.exit(f"Hay nombres repetidos en {ruta.name}: {repetidos}")
    # Nadie regala a nadie de su familia (ni a sí mismo).
    for fila in filas:
        fila["Exclusiones"] = [f["nombre"] for f in filas if f["familia"] == fila["familia"]]
    return filas


def regalos_anteriores(año):
    """Lista de (año, {quién regaló: a quién}) de todos los sorteos anteriores a `año`,
    del más reciente al más antiguo."""
    anteriores = []
    for ruta in BASE_PATH.glob("resultado_amigo_invisible_*.csv"):
        sufijo = ruta.stem.rsplit("_", 1)[-1]
        if sufijo.isdigit() and int(sufijo) < año:
            regalos = {f["nombre"].strip(): f["Regala a"].strip() for f in leer_csv(ruta)}
            anteriores.append((int(sufijo), regalos))
    return sorted(anteriores, reverse=True)


def construir_prohibidos(filas, anteriores):
    """Para cada persona, el conjunto de gente a la que no puede regalar.
    Devuelve también la lista de (quién, a quién, año) que se evitan por años anteriores."""
    nombres = {f["nombre"] for f in filas}
    prohibidos = {f["nombre"]: set(f["Exclusiones"]) | {f["nombre"]} for f in filas}
    evitados = []
    for año, regalos in anteriores:
        for quien, a_quien in regalos.items():
            if quien in nombres and a_quien in nombres and a_quien not in prohibidos[quien]:
                prohibidos[quien].add(a_quien)
                evitados.append((quien, a_quien, año))
    return prohibidos, evitados


def buscar_cadena(nombres, prohibidos, inicio, timeout=TIMEOUT):
    """Busca al azar una cadena [inicio, ..., último] en la que cada uno regala al
    siguiente y el último a inicio.

    Devuelve (cadena, None) si la encuentra, (None, "imposible") si ha demostrado que
    no existe, o (None, "tiempo") si pasan `timeout` segundos sin encontrarla.

    Es una búsqueda con vuelta atrás: si alguien se queda sin opciones, deshace
    el último paso y prueba otro. Si un intento se alarga, vuelve a empezar con otro
    orden al azar y el doble de pasos permitidos."""
    def puede(a, b):
        return b not in prohibidos[a]

    fin = time.monotonic() + timeout
    limite_pasos = 1000
    while time.monotonic() < fin:
        cadena = [inicio]
        libres = set(nombres) - {inicio}
        pasos = 0

        def es_viable(actual):
            # Poda: descarta caminos que ya no pueden cerrarse.
            if libres and not any(puede(p, inicio) for p in libres):
                return False  # nadie de los que quedan podría regalar a inicio
            for p in libres:
                if not any(puede(g, p) for g in libres | {actual}):
                    return False  # p se quedaría sin regalo
                if not any(puede(p, r) for r in libres | {inicio}):
                    return False  # p no tendría a quién regalar
            return True

        def avanzar():
            nonlocal pasos
            pasos += 1
            if pasos > limite_pasos or (pasos % 256 == 0 and time.monotonic() > fin):
                raise Agotado
            actual = cadena[-1]
            if not libres:
                return puede(actual, inicio)
            candidatos = [p for p in libres if puede(actual, p)]
            random.shuffle(candidatos)
            for siguiente in candidatos:
                cadena.append(siguiente)
                libres.remove(siguiente)
                if es_viable(siguiente) and avanzar():
                    return True
                cadena.pop()
                libres.add(siguiente)
            return False

        try:
            if avanzar():
                return cadena, None
            return None, "imposible"  # se ha recorrido todo: no hay ninguna cadena
        except Agotado:
            limite_pasos *= 2  # vuelve a empezar con otro orden y más margen
    return None, "tiempo"


def comprobar(cadena, nombres, prohibidos):
    if sorted(cadena) != sorted(nombres):
        raise AssertionError("La cadena no incluye a todos exactamente una vez")
    for quien, a_quien in zip(cadena, cadena[1:] + cadena[:1]):
        if a_quien in prohibidos[quien]:
            raise AssertionError(f"{quien} no puede regalar a {a_quien}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anio", type=int, default=datetime.now().year, help="año del sorteo (por defecto, el actual)")
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help=f"segundos de búsqueda por cada combinación de años (por defecto, {TIMEOUT})")
    parser.add_argument("--sobrescribir", action="store_true", help="repetir el sorteo aunque ya exista el resultado de ese año")
    args = parser.parse_args()
    año = args.anio

    salida = BASE_PATH / f"resultado_amigo_invisible_{año}.csv"
    if salida.exists() and not args.sobrescribir:
        sys.exit(f"Ya existe {salida.name}. Usa --sobrescribir si de verdad quieres repetir el sorteo de {año}.")

    filas = leer_participantes(año)
    nombres = [f["nombre"] for f in filas]

    original = {f["nombre"].strip() for f in leer_csv(BASE_PATH / "amigo_invisible.csv")}
    print("Personas que faltan con respecto al original: ", original - set(nombres))
    print("Personas que no estaban en el original: ", set(nombres) - original)

    anteriores = regalos_anteriores(año)
    print("Sorteos anteriores encontrados:", ", ".join(str(a) for a, _ in anteriores) or "ninguno")
    inicio = INICIO if INICIO in nombres else random.choice(nombres)
    print(f"Este año empieza a regalar {inicio}")

    # Se empieza evitando los regalos de todos los años. Si no hay solución, o no se
    # encuentra a tiempo, se olvida el año más antiguo, y así hasta no tener ninguno.
    for n_años in range(len(anteriores), -1, -1):
        usados = anteriores[:n_años]
        prohibidos, evitados = construir_prohibidos(filas, usados)
        cadena, motivo = buscar_cadena(nombres, prohibidos, inicio, args.timeout)
        if cadena:
            break
        años = ", ".join(str(a) for a, _ in usados) or "ningún año"
        if motivo == "imposible":
            print(f"No hay combinación posible evitando los regalos de {años}.")
        else:
            print(f"No encuentro combinación en {args.timeout:g} s evitando los regalos de {años}.")
        if usados:
            print(f"  -> Olvido los regalos de {usados[-1][0]} y vuelvo a probar.")
    else:
        if motivo == "imposible":
            sys.exit("No hay ninguna combinación posible ni sin contar años anteriores: revisa las exclusiones.")
        sys.exit("No encuentro combinación a tiempo ni sin contar años anteriores: prueba con un --timeout mayor.")

    comprobar(cadena, nombres, prohibidos)
    print("Se evitan los regalos de:", ", ".join(str(a) for a, _ in usados) or "ningún año")
    for quien, a_quien, año_regalo in evitados:
        print(f"Este año {quien} no regala a {a_quien} (ya le regaló en {año_regalo})")
    print(f"Done! :-) Una sola cadena con los {len(cadena)} participantes.")

    regala_a = dict(zip(cadena, cadena[1:] + cadena[:1]))
    por_nombre = {f["nombre"]: f for f in filas}

    if ORGANIZADOR in regala_a:
        secreto = next(q for q, a in regala_a.items() if a == ORGANIZADOR)
        for quien in sorted(regala_a):
            if quien != secreto:
                print(f"  {quien:>10} -> {regala_a[quien]}")
        input(f"Va a salir el nombre de la persona que regala a {ORGANIZADOR}. Pulsa Intro para verlo...")
        print(secreto)
    else:
        for quien in sorted(regala_a):
            print(f"  {quien:>10} -> {regala_a[quien]}")

    print("Guardando el resultado para evitar repetirlo el año que viene.")
    with open(salida, "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f, delimiter=";")
        escritor.writerow(COLUMNAS)
        for quien in cadena:  # en el orden de la cadena
            fila = por_nombre[quien]
            exclusiones = fila["Exclusiones"] + [a for q, a, _ in evitados if q == quien]
            dificultad = len(fila["Exclusiones"])  # cuántos son en su familia
            escritor.writerow([quien, fila.get("email", ""), fila["familia"], str(exclusiones), regala_a[quien], dificultad])
    print(f"Guardado en {salida.name}. Bye")


if __name__ == "__main__":
    main()
