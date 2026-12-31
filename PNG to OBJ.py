import base64  # Codificación en base64 para incrustar búferes binarios en glTF
import json  # Generación de estructura JSON del archivo glTF
import pathlib  # Manejo moderno de rutas de archivos y directorios
import cv2  # OpenCV: detección de contornos, jerarquía y simplificación poligonal
import numpy  # Operaciones matriciales con imágenes y geometría
import PIL.Image  # Lectura de archivos PNG con canal alfa

# VARIABLES GLOBALES
ruta_script = pathlib.Path(__file__).parent  # Directorio donde se ubica el script
carpeta_salida = ruta_script / "GLTF"  # Carpeta de destino para los archivos glTF


# FUNCIONES
# Genera y guarda un archivo glTF 2.0 autocontenido con material PBR mate sin texturas ni especular
def exportar_gltf(ruta_destino, vertices_lista, indices_lista, color_rgba):
    arreglo_vertices = numpy.array(vertices_lista, dtype=numpy.float32)
    arreglo_indices = numpy.array(indices_lista, dtype=numpy.uint32)

    min_coords = arreglo_vertices.min(axis=0).tolist()
    max_coords = arreglo_vertices.max(axis=0).tolist()

    bytes_vertices = arreglo_vertices.tobytes()
    bytes_indices = arreglo_indices.tobytes()

    relleno_vertices = (4 - (len(bytes_vertices) % 4)) % 4
    bytes_vertices_alineados = bytes_vertices + (b"\x00" * relleno_vertices)

    relleno_indices = (4 - (len(bytes_indices) % 4)) % 4
    bytes_indices_alineados = bytes_indices + (b"\x00" * relleno_indices)

    buffer_binario = bytes_vertices_alineados + bytes_indices_alineados
    uri_base64 = "data:application/octet-stream;base64," + base64.b64encode(buffer_binario).decode("ascii")

    modo_alfa = "BLEND" if color_rgba[3] < 1.0 else "OPAQUE"

    datos_gltf = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_specular"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": color_rgba,
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0
            },
            "extensions": {"KHR_materials_specular": {"specularFactor": 0.0}},
            "alphaMode": modo_alfa,
            "doubleSided": True
        }],
        "buffers": [{"uri": uri_base64, "byteLength": len(buffer_binario)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(bytes_vertices), "target": 34962},
            {"buffer": 0, "byteOffset": len(bytes_vertices_alineados), "byteLength": len(bytes_indices), "target": 34963}
        ],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": 5126,
                "count": len(arreglo_vertices),
                "type": "VEC3",
                "min": min_coords,
                "max": max_coords
            },
            {
                "bufferView": 1,
                "byteOffset": 0,
                "componentType": 5125,
                "count": len(arreglo_indices),
                "type": "SCALAR"
            }
        ]
    }

    with ruta_destino.open("w", encoding="utf-8") as archivo_abierto:
        json.dump(datos_gltf, archivo_abierto, separators=(",", ":"))


# Calcula el área con signo de un polígono 2D para determinar su orientación
def area_poligono(puntos_array):
    coord_x = puntos_array[:, 0]
    coord_y = puntos_array[:, 1]
    return 0.5 * numpy.sum(coord_x * numpy.roll(coord_y, -1) - numpy.roll(coord_x, -1) * coord_y)


# Verifica si un punto está contenido dentro de un triángulo mediante coordenadas baricéntricas
def punto_en_triangulo(punto_p, vertice_a, vertice_b, vertice_c):
    vec_0_x, vec_0_y = vertice_c[0] - vertice_a[0], vertice_c[1] - vertice_a[1]
    vec_1_x, vec_1_y = vertice_b[0] - vertice_a[0], vertice_b[1] - vertice_a[1]
    vec_2_x, vec_2_y = punto_p[0] - vertice_a[0], punto_p[1] - vertice_a[1]

    prod_00 = vec_0_x * vec_0_x + vec_0_y * vec_0_y
    prod_01 = vec_0_x * vec_1_x + vec_0_y * vec_1_y
    prod_02 = vec_0_x * vec_2_x + vec_0_y * vec_2_y
    prod_11 = vec_1_x * vec_1_x + vec_1_y * vec_1_y
    prod_12 = vec_1_x * vec_2_x + vec_1_y * vec_2_y

    denominador = prod_00 * prod_11 - prod_01 * prod_01
    if abs(denominador) < 1e-12:
        return False

    inv_denom = 1.0 / denominador
    coord_u = (prod_11 * prod_02 - prod_01 * prod_12) * inv_denom
    coord_v = (prod_00 * prod_12 - prod_01 * prod_02) * inv_denom

    return (coord_u >= -1e-9) and (coord_v >= -1e-9) and (coord_u + coord_v <= 1.0 + 1e-9)


# Triangula un polígono simple sin agujeros mediante recorte de orejas (Ear Clipping)
def triangular_poligono(puntos_array):
    total_puntos = len(puntos_array)
    if total_puntos < 3:
        return []
    if total_puntos == 3:
        return [(0, 1, 2)]

    if area_poligono(puntos_array) < 0:
        puntos_trabajo = puntos_array[::-1]
        esta_invertido = True
    else:
        puntos_trabajo = puntos_array
        esta_invertido = False

    indices_activos = list(range(total_puntos))
    triangulos_lista = []
    intentos_fallidos = 0

    while len(indices_activos) > 3 and intentos_fallidos < len(indices_activos) * 2:
        cantidad_actual = len(indices_activos)
        oreja_encontrada = False

        for iter_val in range(cantidad_actual):
            idx_prev = indices_activos[(iter_val - 1) % cantidad_actual]
            idx_curr = indices_activos[iter_val]
            idx_next = indices_activos[(iter_val + 1) % cantidad_actual]

            vert_a = puntos_trabajo[idx_prev]
            vert_b = puntos_trabajo[idx_curr]
            vert_c = puntos_trabajo[idx_next]

            prod_cruz = (vert_b[0] - vert_a[0]) * (vert_c[1] - vert_a[1]) - (vert_b[1] - vert_a[1]) * (vert_c[0] - vert_a[0])
            if prod_cruz <= 1e-9:
                continue

            tiene_punto_interno = False
            for iter_test in range(cantidad_actual):
                idx_test = indices_activos[iter_test]
                if idx_test in (idx_prev, idx_curr, idx_next):
                    continue
                if punto_en_triangulo(puntos_trabajo[idx_test], vert_a, vert_b, vert_c):
                    tiene_punto_interno = True
                    break

            if not tiene_punto_interno:
                if esta_invertido:
                    triangulos_lista.append((total_puntos - 1 - idx_prev, total_puntos - 1 - idx_next, total_puntos - 1 - idx_curr))
                else:
                    triangulos_lista.append((idx_prev, idx_curr, idx_next))

                indices_activos.pop(iter_val)
                oreja_encontrada = True
                intentos_fallidos = 0
                break

        if not oreja_encontrada:
            intentos_fallidos += 1

    if len(indices_activos) == 3:
        idx_0, idx_1, idx_2 = indices_activos
        if esta_invertido:
            triangulos_lista.append((total_puntos - 1 - idx_0, total_puntos - 1 - idx_2, total_puntos - 1 - idx_1))
        else:
            triangulos_lista.append((idx_0, idx_1, idx_2))

    return triangulos_lista


# Abre cualquier anillo cerrado trazando un corte microscópico desde los huecos hacia afuera
def abrir_anillos_en_mascara(mascara_binaria):
    # Escalar máscara x2 para que el corte sea de medio píxel real y no destruya trazos finos
    alto, ancho = mascara_binaria.shape
    mascara_alta = cv2.resize(mascara_binaria, (ancho * 2, alto * 2), interpolation=cv2.INTER_NEAREST)

    contornos, jerarquia = cv2.findContours(mascara_alta, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos or jerarquia is None:
        return mascara_alta, 2.0

    jerarquia_datos = jerarquia[0]
    for idx_cont in range(len(contornos)):
        profundidad = 0
        padre = jerarquia_datos[idx_cont][3]
        while padre != -1:
            profundidad += 1
            padre = jerarquia_datos[padre][3]

        # Si el contorno es un agujero interior (profundidad impar), trazar corte horizontal hacia la derecha
        if profundidad % 2 != 0:
            puntos = contornos[idx_cont].reshape(-1, 2)
            idx_max_x = int(numpy.argmax(puntos[:, 0]))
            punto_inicio = tuple(puntos[idx_max_x])
            punto_fin = (ancho * 2 - 1, punto_inicio[1])
            cv2.line(mascara_alta, punto_inicio, punto_fin, 0, thickness=1)

    return mascara_alta, 2.0


# Extrae la geometría 3D y el color RGBA predominante
def generar_modelo_png(ruta_png, carpeta_salida):
    with PIL.Image.open(ruta_png) as imagen_abierta:
        ancho_val, alto_val = imagen_abierta.size
        matriz_rgba = numpy.array(imagen_abierta.convert("RGBA"))
        canal_alfa = matriz_rgba[:, :, 3]
        opacidad_maxima = int(numpy.max(canal_alfa))

    if opacidad_maxima == 0:
        return False

    umbral_opacidad = max(1, opacidad_maxima - 5)
    condicion_opaca = canal_alfa >= umbral_opacidad
    mascara_binaria = numpy.where(condicion_opaca, 255, 0).astype(numpy.uint8)

    pixeles_seleccionados = matriz_rgba[condicion_opaca]
    color_rgb_medio = numpy.mean(pixeles_seleccionados[:, :3], axis=0) / 255.0
    alfa_medio = float(numpy.mean(pixeles_seleccionados[:, 3])) / 255.0
    color_rgba_material = [float(color_rgb_medio[0]), float(color_rgb_medio[1]), float(color_rgb_medio[2]), alfa_medio]

    # Convertir anillos cerrados en polígonos abiertos simples sin agujeros
    mascara_procesada, factor_escala = abrir_anillos_en_mascara(mascara_binaria)
    tolerancia_val = max(0.5, min(ancho_val, alto_val) * 0.0004 * factor_escala)

    contornos_lista, _ = cv2.findContours(mascara_procesada, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos_lista:
        return False

    vertices_totales = []
    indices_totales = []

    for contorno in contornos_lista:
        if cv2.contourArea(contorno) < (1.5 * factor_escala * factor_escala):
            continue

        poligono = cv2.approxPolyDP(contorno, tolerancia_val, True).reshape(-1, 2).astype(numpy.float64)
        if len(poligono) < 3:
            continue

        triangulos_lista = triangular_poligono(poligono)
        if not triangulos_lista:
            continue

        desplazamiento_vertice = len(vertices_totales)

        for coord_x, coord_y in poligono:
            vertices_totales.append([float(coord_x / factor_escala), float(alto_val - (coord_y / factor_escala)), 0.0])

        for idx_0, idx_1, idx_2 in triangulos_lista:
            indices_totales.extend([desplazamiento_vertice + idx_0, desplazamiento_vertice + idx_2, desplazamiento_vertice + idx_1])

    if not indices_totales:
        return False

    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta_gltf = carpeta_salida / f"{ruta_png.stem}.gltf"
    exportar_gltf(ruta_gltf, vertices_totales, indices_totales, color_rgba_material)
    return True


# Recorre el directorio buscando archivos PNG y genera los modelos glTF correspondientes
def procesar_directorio_imagenes(directorio_entrada, carpeta_salida):
    contador_modelos = 0
    print("-" * 36)
    for archivo_iter in pathlib.Path(directorio_entrada).glob("*.png"):
        if archivo_iter.is_file():
            if generar_modelo_png(archivo_iter, carpeta_salida):
                print(archivo_iter.name)
                contador_modelos += 1
    if contador_modelos == 0:
        print("No images processed")
    print("-" * 36 + "\n")


# PUNTO DE PARTIDA

while True:
    while True:
        directorio_entrada = input("Enter directory: ").strip('"')
        if not pathlib.Path(directorio_entrada).exists():
            print("Wrong directory\n")
        else:
            break
    procesar_directorio_imagenes(directorio_entrada, carpeta_salida)