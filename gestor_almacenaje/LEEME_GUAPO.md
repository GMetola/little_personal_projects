# Unificación de mis archivos

## Objetivos generales

### Unir en un mismo sitio todos mis archivos

1. Indexar los archivos de cada disco duro y de la nube (`indexa.py`)
2. Comparar los índices y rescatar lo que solo está en un disco (`compara.py`, `rescata.py`)

### Limpiar

1. Eliminar archivos duplicados (`duplicados.py --borrar`)
2. Eliminar archivos innecesarios
3. Eliminar carpetas viejas

### Reducir tamaño de multimedia

1. Comprobar el estado de las fotos y vídeos: tamaño, resoluciones, bit rate, códec, etc.
2. Vídeos: reducir su resolución a 2k máximo, cambiarlos a H265 y valorar reducir bit rate. Ojo, elegir excepciones

## Cómo trabajo ahora

### Reglas

- **No comparo árboles de carpetas a mano.** Comparo por contenido (huella de cada archivo), así que no importa
  dónde esté cada cosa ni cómo se llame.
- **Maestro = `/home/oraculo3060/...` (SSD).** Es la versión buena y limpia de cada tema. Los demás discos no los
  reorganizo: solo miro qué tienen que no esté en el maestro.
- **Archivo = Seagate Expansion Desk 2TB.** Lo que no cabe o no uso a diario (p. ej. vídeos del máster) vive ahí.
- **Todo archivo en al menos 2 discos físicos distintos.** Antes de borrar la copia de un disco, comprobar que el
  resto está al día.
- **Fotos: el maestro pasa a ser el NAS (`/mnt/fotos`)** según se exportan con `exporta.py`, ya con sus metadatos.
  Nunca hacer rsync de `~/Pictures` → NAS: las fotos exportadas llevan metadatos nuevos y rsync las pisaría con las
  viejas. `~/Pictures` y el Takeout no se tocan: son el deshacer hasta que todo esté bien en Immich.
- **Lo que se borró en un lado (local o Google) se borró a propósito.** Lo que nunca llegó al otro lado se conserva.

### Flujo

```bash
cd ~/git/little_personal_projects/gestor_almacenaje

# 1. Indexar (los índices van a ~/indices/). Repetir es casi instantáneo: reutiliza las huellas.
python3 indexa.py ~/Music -d local
python3 indexa.py "/media/oraculo3060/Seagate Expansion Drive1/Música" -j 2   # -j 2 en discos mecánicos/USB

# 2. Comparar dos o más índices (qué le falta a cada uno)
python3 compara.py ~/indices/local__Music.json ~/indices/Windows__Music.json --solo-diferencias -n 2

# 3. Rescatar al maestro lo que solo está en el otro disco (UN origen por ejecución).
#    Sin --ejecutar solo enseña el plan. Copia a <maestro>/_rescatado/<disco>/ y verifica cada copia.
python3 rescata.py ~/indices/local__Pictures.json ~/indices/Windows__Pictures.json --excluir "*.mp4"
python3 rescata.py ~/indices/local__Pictures.json ~/indices/Windows__Pictures.json --excluir "*.mp4" --ejecutar
python3 indexa.py ~/Pictures -d local          # volver a indexar el maestro después de rescatar

# 4. Limpiar duplicados en el maestro, de mayor a menor tamaño. Contesto con las letras de los sitios
#    donde CONSERVAR ("a" o "a, c"); [n] o Intro = nada, [l] listar, [q] salir. Por defecto, a la papelera.
python3 duplicados.py ~/indices/local__Pictures.json            # solo el informe
python3 duplicados.py ~/indices/local__Pictures.json --borrar
```

Notas:

- `duplicados.py` agrupa los archivos que están exactamente en los mismos sitios y enseña **todos** los sitios de
  cada grupo, así que no hay que ejecutarlo varias veces. Si una carpeta entera se copió en otro sitio (aunque sea
  con subcarpetas, o dentro de sí misma), sale como un único grupo.
- En cada sitio indica qué % suponen esos duplicados sobre los archivos de la carpeta y avisa si tiene más de 50
  archivos sueltos (`⚠`) o menos de 5 (`pocos archivos`). Da una **sugerencia** (carpeta de 5 a 50 archivos, luego
  mayor %, luego ruta más corta), pero la decisión es mía.
- Los duplicados dentro de una misma carpeta (`foto.jpg` / `foto (1).jpg`) salen uno a uno: elijo por letra qué
  nombre(s) conservar. Si conservo un sitio con dos copias en la misma carpeta, me pregunta después cuál dejar.
- **Papelera por defecto.** `--sin-papelera` borra definitivamente, pero solo lo que decido a mano.
- `--auto-sitios` aplica la sugerencia sin preguntar; `--auto-nombres` conserva el nombre más simple (sin ` (1)`,
  `copia`…, luego el más corto). **Lo automático va siempre a la papelera** y enseña archivo a archivo qué ha hecho.
- Antes de borrar compara con el hash completo que la copia que se queda es idéntica. Actualiza el índice solo
  (copia del original en `.json.bak`) y apunta todo en `~/indices/borrados_<índice>.csv` (con modo y destino).
- Las fotos de Ordesa e Irlanda de "Revisar a mano" seguirán saliendo arriba del todo: su huella rápida coincide pero
  el contenido no, así que nunca se borran solas.
- En carpetas de código o ejercicios (Coursera `ex*/lib`, datasets de prácticas) los duplicados son a propósito:
  no borrarlos aunque no se pierdan datos, porque los ejercicios dejarían de funcionar.
- La huella rápida lee principio, mitad y final de cada archivo. Para la comprobación final antes de borrar un disco
  entero, indexar con `--completo` (tarda más).
- `Thumbs.db` y `desktop.ini` se ignoran siempre (los regenera Windows).
- `analiza_carpetas.py` e `inventory_scanner.py` quedan como herramientas antiguas; ya no las uso para comparar.
- `indexa.py` excluye por defecto carpetas de Windows como `AppData/Local/*`, `NTUSER.DAT*`, etc. (92% de los archivos
  en C: son cache/sistema). Usa `--incluir-todos` si necesitas indexarlas, o `--excluir PATRÓN` para añadir más exclusiones.

### Fotos → NAS e Immich (unir local + Google Takeout)

Objetivo: una sola biblioteca en el NAS con todo lo de `~/Pictures` y lo de Google Fotos que merece la pena, y cada foto
con su fecha, GPS, personas y álbumes **dentro del archivo**. Se trabaja en el NVMe (`/opt/fotos_trabajo`) y al NAS solo
va lo decidido, ya con los metadatos escritos.

```bash
sudo apt install libimage-exiftool-perl
sudo mkdir -p /opt/fotos_trabajo && sudo chown $USER: /opt/fotos_trabajo
T="/opt/extracted/fotos1/Takeout/Google Photos"

# 1. Leer los dos lados (no toca nada) y emparejar
python3 exif_lee.py ~/Pictures -d local
python3 exif_lee.py "$T" -d takeout
python3 takeout.py "$HOME/indices/exif_takeout__Google Photos.json" ~/indices/exif_local__Pictures.json

# 2. Lo que solo está en un lado, por grupos (+ enlaces en /opt/fotos_trabajo/revision para verlo en el visor)
python3 diferencias.py ~/indices/takeout__local__Pictures.json ~/indices/exif_local__Pictures.json
python3 revisa.py --aceptar-sugerencias     # acepta lo claro y pregunta solo lo que sugiere "revisar"
python3 revisa.py --grupo "2018/China"      # repasar un grupo concreto (o --todas)

# 3. Metadatos: plan y conflictos (por defecto gana Google)
python3 exif_unifica.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json --decidir

# 4. Exportar al NAS: staging → exiftool → copia comprobada al NAS. Se puede repetir: salta lo ya exportado
python3 exporta.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json              # plan
python3 exporta.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json --ejecutar --limite 50
python3 exporta.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json --ejecutar
```

Emparejado (`takeout.py`), en este orden: huella idéntica → nombre + fecha EXIF → nombre + fecha de Google → nombre
único (`solo nombre (revisar)`) → nombre + dimensiones → misma fecha EXIF y cámara (renombradas). De lo emparejado se
exportan **los bytes locales** (Google recomprime los vídeos) con los datos de Google.

Takeout: cuentan `Photos from AAAA`, `Archive` (lo archivado no sale en las anuales) y `Locked Folder`; los álbumes solo
dan su nombre (etiqueta `Álbumes|X`). `Trash` y `Failed Videos` se ignoran, igual que los `.trashed-…` (papelera del
móvil) de los dos lados. Las copias `-editado` de Google también.

Qué se conserva de lo que solo está en un lado (`diferencias.py`, sugerencias en `~/indices/decisiones_grupos.csv`):

- **Solo en Google**: si su nombre está en los índices de discos antiguos (`~/indices/*.json` de indexa.py) o en los
  borrados de `duplicados.py`, estuvo en local y la quité → descartar. Si nunca llegó a ningún disco, no se bajó → conservar.
- **Solo en local**: si casi toda su carpeta está en Google, estas se borraron allí → descartar; si la carpeta casi no
  está en Google, nunca se subió → conservar; a medias → revisar.
- Lo descartado local se copia a `/opt/fotos_trabajo/descartadas/local/` para mirarlo antes de retirar `~/Pictures`.

Fechas (`exif_unifica.py`):

- **Google guarda UTC y el EXIF hora local sin zona**: diferencias de horas enteras (múltiplos de 15 min, hasta 14 h) no
  son conflicto. Los `PXL_...` del Pixel también van en UTC. Para pasar a hora local: offset de la foto o `Europe/Madrid`.
- Sin fecha de captura, Google pone la de **subida**: esa fecha nunca manda sobre el EXIF ni sobre el nombre.
- WhatsApp (`IMG-20140101-WA0001`) solo da el día (se pone a las 12:00). Si Google da una hora de ese día o antes, se usa
  la de Google; si da una fecha posterior, gana el nombre (no puede ser posterior a cuando llegó).
- Conflictos reales (la foto dice una fecha y Google otra): se pregunta por carpeta, `Intro` = Google. Típico: escaneos
  con la fecha del escáner y cámaras con el reloj mal, que corregí en Google.
- Personas → `PersonInImage` + `Personas|Nombre`; álbumes → `Álbumes|Nombre`. Takeout no dice dónde está cada cara:
  Immich las detecta y las nombro usando las etiquetas de pista.

**bilder/** (carpeta compartida propia: `/mnt/bilder`, con carpetas `AAAA/<subcarpetas>`): van las fotos en las que
sale **Sara, Julia Salvador, Sandra, Estíbaliz o M. Cecilia** (personas de Google o etiquetas del propio archivo), las que
tienen uno de esos nombres en la ruta, el nombre de archivo o un álbum de Google (`2019/Grecia/Sara`, `Esti`,
`sandra y yo jaja.jpg`...), todo lo **archivado** y la **carpeta bloqueada** de Google, `bilder/` entero y las carpetas de
`~/indices/bilder_carpetas.txt`. Muchas archivadas en Google siguen en las carpetas de su año en local: salen de ahí y
van a bilder. "Sara Móstoles", "Santi Sara", `Boda Santi y Sara` y `Viejos amigos, Sara` son otra Sara. El año es el de
la foto. En los planes y registros aparecen como `bilder/AAAA/...`.

**Vídeos**: los que solo están en local nunca se subieron a Google, así que se conservan todos aunque su grupo se
descarte (decisión por archivo en `~/indices/decisiones_archivos.csv`, que manda sobre la del grupo).

Dónde va cada foto en `/mnt/fotos`: la de local, a su misma ruta; la que solo está en Google, a la carpeta local con más fotos
de ese día, si no a `AAAA/<álbum>/` o `AAAA/`. Si el nombre está cogido, ` (2)`.

## Mapa de discos

| Disco | Montado como | Tamaño | Libre (24-sep) | Papel |
|---|---|---|---|---|
| Samsung SSD 980 PRO 1TB | `/home` | 273 GB | 35 GB | **Maestro** |
| Samsung SSD 980 PRO 1TB | `01DCEF891F270080` (Windows C:) | 359 GB | 18 GB | Sin indexar |
| ST1000DM003 1TB (HDD interno) | `Windows` | 920 GB | 455 GB | Copia antigua de Windows (`Users/Gabriel`) |
| WDC WD10EZEX 1TB | sin montar | 1 TB | ? | Sin indexar |
| Seagate 500GB (portátil) | `Seagate Expansion Drive` | 466 GB | 121 GB | Copia antigua (`GABRIEL/`) |
| Seagate Expansion Desk 2TB | `Seagate Expansion Drive1` | 1,9 TB | 1,1 TB | **Archivo** |

## Estado por tema

### Música ✅

- Copiada al NAS (`/mnt/musica`).
- Las 4 copias (SSD, HDD Windows, Seagate 500, Seagate 2TB) tienen **el mismo contenido**: no falta nada en ninguna.
- El maestro está limpio de duplicados de carpetas: 22.96 GB → 21.30 GB (411 archivos borrados). Quedan 244
  duplicados sueltos, sobre todo canciones repetidas entre selecciones tipo `Nochevieja`, `Música Sara` y
  `Recopilatorios anuales` (son listas, las dejo).

### Formación (Documents/Formación) ✅ casi

- Rescatado del HDD Windows todo lo que no era vídeo → `~/Documents/Formación/_rescatado/Windows` (914 archivos, 397 MB).
- `Vision Artificial` copiada al Seagate 2TB. Los **vídeos del máster MOVA** (144 vídeos, ~38 GB, 171 horas) están a
  propósito **solo en el HDD Windows y en el Seagate 2TB**, no en el SSD. Ya van ligeros (720p H.264, ~0.6 Mbps):
  pasarlos a H.265 ahorraría poco para un día de CPU.
- Limpiados 1530 duplicados en el maestro.

### Imágenes (Pictures) ✅ casi

- Rescatado al maestro todo lo que faltaba:
  - HDD Windows → `~/Pictures/_rescatado/Windows` (2355 archivos, 2.69 GB)
  - Seagate 2TB `iMAGES` → `~/Pictures/_rescatado/Seagate Expansion Drive1` (22 archivos, 1.64 GB, incluye `Vídeos Salsa`)
- El maestro (168 GB) tiene ya **todo** lo que hay en HDD Windows, Seagate 2TB `iMAGES` y Seagate 500 `GABRIEL/Imágenes`.
- Limpiados 2047 duplicados. Quedan 361 duplicados sueltos (~880 MB).
- Carpetas limpias de copias duplicadas. Siguiente: copiar al NAS y arreglar metadatos (ver "Fotos → NAS e Immich").
- Estado de metadatos (26-oct, 23.299 fotos y vídeos): 3.766 sin fecha EXIF; 2.940 se pueden fechar por el nombre
  (2.571 solo con el día, casi todo WhatsApp) y 826 no tienen solución sin Google. 69 con fecha EXIF y nombre que no
  cuadran (vídeos `_001` editados, fotos guardadas más tarde...).

### Documentos (resto)

Estoy copiando todos los documentos a oracle3060/Documents/:
- Seagate Expansion 1
  - GABRIEL-PC abr2019/Documents
  - Documents
  - My Documents 2020nov

He empezado a limpiar los documentos repetidos

## Estado por disco

### Seagate Expansion 1 (2TB)

- GABRIEL-PC tiene backups de 2014 y 2015 en formato zip
- GABRIEL-PC abr2019 tiene
  - Los archivos del máster
  - 6GB de imágenes varias viejas y seguramente sin limpiar
  - Vídeos del máster (ahora también copiados en `Vision Artificial/`)

## Tareas

### Revisar a mano

- [x] **Mirar visualmente estas fotos/vídeos.** Tienen el mismo nombre y tamaño en las dos carpetas pero el
      contenido no es idéntico, así que `duplicados.py` se negó a borrarlas. Puede que una de las dos copias esté
      corrupta. Decidir cuál se queda y borrar la otra a mano:
  - `~/Pictures/2017/Pamplona - Donostia - Ordesa/Ordesa Monte Perdido/` frente a `~/Pictures/2017/Parque Nacional Ordesa/`:
    `20170712_131309.jpg`, `20170712_132245.jpg`, `20170712_132258.jpg`, `20170712_144011.jpg`,
    `20170712_155145.jpg`, `20170712_155625.mp4`, `20170713_130218.mp4`, `20170713_132746.jpg`
  - `~/Pictures/2017/Irlanda/` frente a `~/Pictures/2017/Irlanda/Norte de Irlanda/`:
    `20170415_122036.jpg`, `20170415_122045.jpg`, `20170415_122557.jpg`, `20170415_122826.jpg`,
    `20170416_103423.jpg`, `20170416_185630.mp4`
- [ ] Recolocar lo rescatado en su sitio y vaciar las carpetas `_rescatado/` (Formación y Pictures).
- [x] `~/Pictures/2007/cumple naza/`: 48 `.jpg` que en realidad son JPEG comprimidos con gzip. `exporta.py` los
      descomprime al llevarlos al NAS.
- [x] Pedir el Google Takeout (solo Google Fotos): en `/opt/extracted/fotos1/Takeout/Google Photos/`.
- [x] Fotos → NAS: `revisa.py` (todos los grupos decididos), `exif_unifica.py --decidir` (211 conflictos de fecha
      contestados) y `exporta.py` completo. Snapshot de TrueNAS hecho.
- [ ] Repasar con `marca_bilder.py` las fotos de `/mnt/fotos` donde salen las exnovias sin etiquetar (con mascarilla,
      bufanda, de lado...) y llevarlas a bilder con su nombre. Al final salen las 144 sin fecha (darles fecha ahí) y al
      menos una foto con fecha del futuro (2027-12-16) que hay que corregir con `F`.
- [ ] Revisar `/opt/fotos_trabajo/descartadas/` (869 locales, 23 GB) antes de retirar `~/Pictures`.
- [ ] Instalar Immich apuntando a `/mnt/fotos` y `/mnt/bilder` como bibliotecas externas (lee los `.xmp`). Después de
      comprobar que todo está bien: retirar `~/Pictures`, el Takeout y `descartadas`.
- [ ] Mirar las 620 parejas emparejadas "solo nombre (revisar)": son las menos seguras y una pareja mal hecha
      daría a una foto las personas de otra.
- [ ] Commit de los scripts nuevos (`exif_lee.py`, `takeout.py`, `diferencias.py`, `revisa.py`, `exif_unifica.py`,
      `exporta.py`, `marca_bilder.py`/`.html`) y los cambios de `indexa.py`, `duplicados.py`, etc.
- [x] Revisar los dos `mova_RP2_02.pdf` de `Vision Artificial/Patrones/Patrones Alfredo/Apuntes Alfredo patrones/`
      (casi mismo tamaño, contenido distinto) y quedarme con uno.

### Copias de seguridad

- [ ] Actualizar la copia del Seagate 2TB desde el maestro limpio (Música, Pictures, Formación). Ahora el maestro
      tiene cosas que el Seagate no (lo rescatado + fotos nuevas: ~33 archivos en Pictures).
- [ ] Cuando el Seagate 2TB esté al día y comprobado con `indexa.py --completo` + `compara.py`: borrar las copias
      sobrantes de Música e Imágenes del HDD Windows y del Seagate 500 (este último tiene 266 GB de imágenes con
      ~11.800 duplicados).

### Siguientes temas

- [ ] Resto de Documents: terminar de limpiar los documentos repetidos en /home/oracle3060/Documents y dejarlo como
      la base (indexar cada origen → compara → rescata → duplicados).
- [ ] Videos, Desktop, Downloads.
- [ ] Indexar los discos que faltan: Windows C: del SSD (`01DCEF…`, 96 % lleno) y el WDC 1TB (montarlo antes).
- [ ] Reducir tamaño de multimedia (ver objetivos).

### Ideas para las herramientas

- [x] `duplicados.py`: modo para duplicados dentro de la misma carpeta (`foto.jpg` / `foto (1).jpg`) y para
      duplicados sueltos entre carpetas que casi no se parecen.
- [ ] `rescata.py`: aceptar varios discos de origen en una sola ejecución.

## Cuaderno de bitácora

### 2026-08-18

Creo inventory_scanner.py para analizar imágenes y vídeos en el futuro y reducir su tamaño. Pero de momento creo que es mejor comenzar por otro lado

### 2026-09-06

- Cambio analiza_carpetas.py para que guarde en el CSV el número total de archivos en cada subcarpeta, no solo los archivos directos. Esto me permitirá ver cuántos archivos hay en total en cada subcarpeta y no solo los que están directamente dentro de ella.
- Guardo los progresos en Google Drive, en el excel de chapuzas.
- Estoy unificando todos los documentos en ST1000DM003 HD 1TB.
- He creado un comando para llamar a analiza_carpetas.py. Simplemente escribe 'analiza':

```bash
oraculo3060@pop-os:~/Pictures$ analiza
Estructura guardada exitosamente en '/home/oraculo3060/Pictures_estructura.json'.
```

### 2026-09-23/24

- Cambio de método: en vez de comparar estructuras de carpetas, comparo por contenido. Creo `indexa.py`,
  `compara.py`, `rescata.py` y `duplicados.py` (ver "Cómo trabajo ahora").
- **Música**: compruebo que las 4 copias son iguales. Limpio duplicados en el maestro (411 archivos, −1.66 GB).
- **Formación**: rescato del HDD Windows lo que no era vídeo (397 MB). Copio `Vision Artificial` al Seagate 2TB,
  así los vídeos del máster quedan en dos discos sin ocupar el SSD. Limpio 1530 duplicados.
- **Imágenes**: rescato 2355 archivos del HDD Windows y 22 del Seagate 2TB. El maestro ya tiene todo lo de los tres
  discos. Limpio 2047 duplicados.
- Espacio libre en `/home`: 21 GB → 35 GB, y eso que he metido ~4.7 GB rescatados.
- Descubro 14 fotos/vídeos con mismo nombre y tamaño pero contenido distinto (ver "Revisar a mano").
- Rehago `duplicados.py`: en vez de parejas de carpetas A/B, grupos con todos los sitios de cada archivo, ordenados
  de mayor a menor tamaño. Quito `-u` y `-m` (ya no hacen falta), la papelera pasa a ser lo normal y añado
  `--auto-sitios` / `--auto-nombres` (siempre a la papelera).

### 2026-10-26

- Para dejar Google Fotos por Immich creo `exif_lee.py`, `takeout.py` y `exif_unifica.py` (ver "Fotos → NAS e
  Immich"). Decido escribir los metadatos dentro de los archivos y hacerlo en el NAS (el SSD está casi lleno), con un
  snapshot `@pristino` antes: lo editado ocupa el doble hasta que lo borre, pero hay sitio de sobra.
- Descubro 48 fotos de 2007 que son JPEG dentro de un gzip.

### 2026-10-27

- Cambio de plan con las fotos: no se editan en el NAS. Se decide todo en local y `exporta.py` lleva al NAS (`/mnt/fotos`)
  solo lo decidido, con los metadatos ya escritos; `~/Pictures` y el Takeout no se tocan. Sin snapshot `@pristino`.
- Takeout (132 GB): 24.853 fotos y vídeos distintos. Emparejadas 18.223 de local; solo en Google 6.745 (24 GB); solo en
  local 5.037 (47 GB). De lo solo en Google, apenas 281 nombres estuvieron alguna vez en mis discos: casi todo es que
  nunca se bajó, no que lo borrara.
- Sugerencias: 335 grupos a conservar, 147 a descartar y 5 a revisar. Creo `diferencias.py`, `revisa.py` y `exporta.py`.
- Decido todo con `revisa.py`: 353 grupos de Google (278 conservar, 75 descartar), 134 de local (solo cambio
  `2018/China` y `2017/Asturias Sella 2017` de revisar a conservar) y 149 archivos uno a uno. Contesto 211 conflictos de
  fecha con `exif_unifica.py --decidir` (153 Google, 56 nombre, 2 la fecha del propio archivo).
- Dudas que aclaro: las 3 fotos `20140906_145750_NNNNN.jpg` son fotogramas sacados del vídeo `20140906_145750.mp4`
  (Samsung pone la fecha del vídeo en el nombre y los milisegundos en el sufijo), así que vale la fecha del nombre y
  no la de Google (la de guardarlas). Y no hay GPS en nada anterior a 2017: es que entonces no lo tenía, no un fallo.
- **Exporto al NAS** con `exporta.py`: 28.888 de 28.894 archivos (172 GB), con los metadatos escritos y comprobados:
  `/mnt/fotos` 24.473 (143 GB) y `/mnt/bilder` 4.415 (24 GB). Descartadas locales: 869 (23 GB) en
  `/opt/fotos_trabajo/descartadas`. El plan escribía metadatos en 16.435 archivos: personas en 13.462, fechas en 5.020,
  GPS en 77 y descripción en 97.
- Casos raros que `exporta.py` aprende a resolver sobre la marcha (en este orden: escribir, rehacer el EXIF y, si ni
  así, `.xmp` al lado, que Immich lee):
  - 6 fotos del Samsung GT-I8190 con el EXIF roto (`Bad format for IFD1`): se rehace el bloque EXIF con sus propias
    etiquetas (la imagen queda idéntica byte a byte).
  - 24 archivos que exiftool no puede escribir van tal cual con `<archivo>.xmp` (19 en fotos, 5 en bilder): panorámicas
    del Galaxy S7 sin marcador de fin de JPEG, vídeos de WhatsApp con el último atom cortado, y archivos cuya extensión
    no corresponde (PNG con nombre `.jpg`, capturas editadas por Google que son JPEG con nombre `.png`).
  - 20 archivos `.bmp`/`.gif` van sin metadatos: el formato no los admite.
- `exporta.py` ya no se rompe si una foto desaparece de `~/Pictures` durante la ejecución.
- Creo `marca_bilder.py` (+ `marca_bilder.html`): una web local que recorre `/mnt/fotos` por fecha para marcar a mano
  las fotos de las exnovias que no salían etiquetadas. Se ejecuta en el PC, no en el NAS (TrueNAS no tiene pantalla; las
  fotos se leen por SMB). Pregunta desde qué fecha empezar; `→`/Intro siguiente, `←` anterior, `Av Pág`/`Re Pág`
  carpeta siguiente/anterior, `S` Sara, `J` Julia Salvador, `R` Sandra, `E` Estíbaliz, `C` M. Cecilia (se pueden
  marcar varias), `F` escribir la fecha (las 144 sin fecha salen al final), `G` ir a una fecha, `O` abrir con el visor del
  sistema, `Supr` descartar la foto (pide confirmar con Intro; la saca de `/mnt/fotos` a
  `/opt/fotos_trabajo/descartadas/nas/` comprobando el hash, y queda apuntada en `~/indices/descartadas_nas.csv`). Guarda cada marca al momento en `~/indices/bilder_marcas.csv`. `--aplicar [--ejecutar]` mueve las marcadas:
  copia al NVMe, añade las personas (y la fecha si la escribí), copia a `/mnt/bilder/AAAA/...`, comprueba con el hash
  completo y borra de `/mnt/fotos`; registro en `~/indices/bilder_movidas.csv`. Probado con un NAS de prueba; aún no
  lo he usado con las fotos de verdad.
