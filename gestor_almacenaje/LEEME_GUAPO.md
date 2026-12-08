# Unificación de mis archivos

## Objetivos generales

### Unir en un mismo sitio todos mis archivos

1. Listar todos los archivos que tengo en cada uno de los discos duros y en la nube (analiza_carpetas.py)
2. Comparar los archivos listados

### Limpiar

1. Eliminar archivos duplicados
2. Eliminar archivos innecesarios
3. Eliminar carpetas viejas

### Reducir tamaño de multimedia

1. Comprobar el estado de las fotos y vídeos: tamaño, resoluciones, bit rate, códec, etc.
2. Vídeos: reducir su resolución a 2k máximo, cambiarlos a H265 y valorar reducir bit rate. Ojo, elegir excepciones

## Estado por tema

### Música

Las carpetas de **música** parecen estar unificadas con:

```json
  "num_carpetas_hijas": 29,
  "num_archivos_hijos": 4,
  "tamano_total_bytes": 24656772819,
  "tamano_total": "22.96 GB",
```

### Documentos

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
  - Vídeos del máster

## Tareas

- [ ] Terminar de limpiar los documentos repetidos en /home/oracle3060/Documents (Samsung SSD partición 299GB)
- [ ] Dejar /home/oracle3060/Documents como la base, cargarse todos los documentos de todos lados y unificar con esa versión reducida y limpia.

## Cuaderno de bitácora

### 2026-08-18

Creo inventory_scanner.py para analizar imágenes y vídeos en el futuro y reducir su tamaño. Pero de momento creo que es mejor comenzar por otro lado

