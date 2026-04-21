# ADVERTENCIA: Las detecciones pueden ser erroneas o no incluir
#Usar comando "python main.py" para iniciar el bot. Luego, enviar una imagen con el comando "!detectar".
# todos los animales presentes.

import os
import cv2
import json
import discord
from dotenv import load_dotenv
from discord.ext import commands
from datetime import datetime
from ultralytics import YOLO

# ─── Configuración ────────────────────────────────────────────

load_dotenv()
TOKEN = os.getenv("DISCORD_TOKEN")

if TOKEN is None:
    print("Error: no se encontro DISCORD_TOKEN en el archivo .env")
    exit()
# -------------------------------------------------------------------
CONFIANZA_MINIMA = 0.5

ANIMALES_COLORES = {
    14: ("ave",       (176,  39, 156)),
    15: ("gato",      (255, 150,  33)),
    16: ("perro",     (  0, 109, 255)),
    17: ("caballo",   ( 99,  30, 233)),
    18: ("oveja",     ( 80, 175,  76)),
    19: ("vaca",      ( 37, 168, 249)),
    20: ("elefante",  (212, 188,   0)),
    21: ("oso",       ( 54,  67, 244)),
    22: ("cebra",     ( 74, 195, 139)),
    23: ("jirafa",    ( 34,  87, 255)),
}

ANIMALES_INFO = {
    14: {"nombre": "Ave",      "alimentacion": "Semillas, insectos, frutos",   "habitat": "Bosques, ciudades",   "dato": "Ven luz ultravioleta"},
    15: {"nombre": "Gato",     "alimentacion": "Carnivoro: pollo, pescado",    "habitat": "Domestico",           "dato": "Ronronear reduce estres"},
    16: {"nombre": "Perro",    "alimentacion": "Omnivoro: carne, cereales",    "habitat": "Domestico, campo",    "dato": "Olfato 40x mas potente"},
    17: {"nombre": "Caballo",  "alimentacion": "Herbivoro: pasto, heno",       "habitat": "Praderas, establos",  "dato": "Duermen de pie"},
    18: {"nombre": "Oveja",    "alimentacion": "Herbivora: pasto, hojas",      "habitat": "Praderas, granjas",   "dato": "Reconocen 50 rostros"},
    19: {"nombre": "Vaca",     "alimentacion": "Herbivora: pasto, maiz",       "habitat": "Granjas, pastizales", "dato": "Tienen 4 estómagos"},
    20: {"nombre": "Elefante", "alimentacion": "Herbivoro: ramas, frutas",     "habitat": "Sabana, selva",       "dato": "Come 150 kg al dia"},
    21: {"nombre": "Oso",      "alimentacion": "Omnivoro: peces, bayas, miel", "habitat": "Bosques, montanas",   "dato": "Hibernan 7 meses"},
    22: {"nombre": "Cebra",    "alimentacion": "Herbivora: pasto, cortezas",   "habitat": "Sabana africana",     "dato": "Rayas unicas por individuo"},
    23: {"nombre": "Jirafa",   "alimentacion": "Herbivora: hojas de acacia",   "habitat": "Sabana africana",     "dato": "Animal terrestre mas alto"},
}

# ─── Modelo ───────────────────────────────────────────────────

modelo = YOLO("yolov8n.pt")

# ─── Bot ──────────────────────────────────────────────────────

intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)


# ─── Funciones YOLO ───────────────────────────────────────────

def detectar_animales(imagen):
    """
    Ejecuta YOLO sobre la imagen y filtra solo animales conocidos.
    Recibe   : imagen OpenCV
    Devuelve : lista de dicts con nombre, color, confianza, bbox e info
    """
    results = modelo(imagen, verbose=False)
    detecciones = []

    for box in results[0].boxes:
        clase_id  = int(box.cls)
        confianza = float(box.conf)

        if clase_id not in ANIMALES_COLORES:
            continue
        if confianza < CONFIANZA_MINIMA:
            continue

        nombre, color = ANIMALES_COLORES[clase_id]
        info = ANIMALES_INFO.get(clase_id, {
            "nombre":       nombre,
            "alimentacion": "No disponible",
            "habitat":      "No disponible",
            "dato":         "No disponible",
        })
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detecciones.append({
            "nombre":    nombre,
            "confianza": confianza,
            "color":     color,
            "bbox":      (x1, y1, x2, y2),
            "info":      info,
        })

    return detecciones


def dibujar_ficha(imagen, x1, y1, x2, info, color):
    """
    Dibuja una tarjeta informativa compacta sobre el bounding box.
    Recibe   : imagen, coordenadas, info del animal, color
    Devuelve : imagen modificada
    """
    lineas = [
        f"Come: {info['alimentacion'][:22]}",
        f"Hab : {info['habitat'][:22]}",
        f"Dato: {info['dato'][:22]}",
    ]

    fuente     = cv2.FONT_HERSHEY_SIMPLEX
    escala     = 0.35
    grosor     = 1
    padding    = 4
    alto_linea = 14

    ancho_tarjeta = x2 - x1
    alto_tarjeta  = alto_linea * len(lineas) + padding * 2

    tx = x1
    ty = y1 - alto_tarjeta - 30
    if ty < 0:
        ty = y1 + 30

    overlay = imagen.copy()
    cv2.rectangle(overlay, (tx, ty), (tx + ancho_tarjeta, ty + alto_tarjeta), color, -1)
    cv2.addWeighted(overlay, 0.5, imagen, 0.5, 0, imagen)
    cv2.rectangle(imagen,   (tx, ty), (tx + ancho_tarjeta, ty + alto_tarjeta), color, 1)

    for i, linea in enumerate(lineas):
        pos_y = ty + padding + alto_linea * i + 10
        cv2.putText(imagen, linea, (tx + padding, pos_y),
                    fuente, escala, (255, 255, 255), grosor)

    return imagen


def dibujar_detecciones(imagen, detecciones):
    """
    Dibuja bounding boxes, labels y fichas informativas.
    Recibe   : imagen OpenCV, lista de detecciones
    Devuelve : imagen con todo dibujado
    """
    for det in detecciones:
        x1, y1, x2, y2 = det["bbox"]
        color = det["color"]
        label = f"{det['nombre']} {det['confianza']:.0%}"

        cv2.rectangle(imagen, (x1, y1), (x2, y2), color, 1)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(imagen, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(imagen, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        imagen = dibujar_ficha(imagen, x1, y1, x2, det["info"], color)

    # Fecha y hora
    fecha = datetime.now().strftime("%d/%m/%Y  %H:%M:%S")
    cv2.putText(imagen, fecha, (10, imagen.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    return imagen


def construir_embed(detecciones):
    """
    Construye un embed de Discord con la info de los animales detectados.
    Recibe   : lista de detecciones
    Devuelve : objeto discord.Embed
    """
    embed = discord.Embed(
        title       = "Animales detectados",
        description = f"Se encontraron **{len(detecciones)}** animales",
        color       = discord.Color.green(),
        timestamp   = datetime.now()
    )

    for det in detecciones:
        info = det["info"]
        embed.add_field(
            name  = f"{det['nombre'].upper()}  —  {det['confianza']:.0%}",
            value = (
                f"Come  : {info['alimentacion']}\n"
                f"Hab   : {info['habitat']}\n"
                f"Dato  : {info['dato']}"
            ),
            inline = False
        )

    embed.set_footer(text="Detector de animales con YOLO")
    return embed


def guardar_reporte(detecciones, ruta="reporte.json"):
    """
    Guarda un reporte JSON con todas las detecciones.
    Recibe   : lista de detecciones, ruta de salida
    Devuelve : nada
    """
    reporte = {
        "fecha": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "total": len(detecciones),
        "detecciones": [
            {
                "animal":       det["nombre"],
                "confianza":    f"{det['confianza']:.0%}",
                "bbox":         det["bbox"],
                "alimentacion": det["info"]["alimentacion"],
                "habitat":      det["info"]["habitat"],
                "dato_curioso": det["info"]["dato"],
            }
            for det in detecciones
        ]
    }
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(reporte, f, ensure_ascii=False, indent=2)


# ─── Comandos del bot ─────────────────────────────────────────

@bot.event
async def on_ready():
    print(f"  Bot conectado como : {bot.user}")
    print(f"  Modelo cargado     : yolov8n.pt")
    print(f"  Prefijo            : !")


@bot.command(name="detectar")
async def detectar(ctx):
    """
    Comando !detectar — el usuario manda una imagen adjunta.
    El bot responde con la imagen procesada y un embed informativo.
    """
    # Verificar que haya imagen adjunta
    if not ctx.message.attachments:
        await ctx.send("Manda una imagen junto al comando `!detectar`")
        return

    attachment = ctx.message.attachments[0]

    # Verificar que sea imagen
    if not attachment.filename.lower().endswith((".jpg", ".jpeg", ".png")):
        await ctx.send("Solo acepto imagenes JPG o PNG.")
        return

    # Mensaje de espera
    msg = await ctx.send("Analizando imagen...")

    # Guardar imagen temporalmente
    ruta_entrada = f"temp_{attachment.filename}"
    ruta_salida  = f"resultado_{attachment.filename}"
    await attachment.save(ruta_entrada)

    # Procesar con YOLO
    imagen = cv2.imread(ruta_entrada)
    detecciones = detectar_animales(imagen)

    if not detecciones:
        await msg.edit(content="No se detectaron animales en la imagen.")
        os.remove(ruta_entrada)
        return

    # Dibujar y guardar resultado
    imagen_resultado = dibujar_detecciones(imagen, detecciones)
    cv2.imwrite(ruta_salida, imagen_resultado)

    # Guardar reporte JSON
    guardar_reporte(detecciones)

    # Construir embed con info
    embed = construir_embed(detecciones)

    # Enviar imagen procesada + embed
    await msg.delete()
    await ctx.send(
        file  = discord.File(ruta_salida),
        embed = embed
    )

    # Limpiar archivos temporales
    os.remove(ruta_entrada)
    os.remove(ruta_salida)

bot.run(TOKEN)