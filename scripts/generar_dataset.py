# -*- coding: utf-8 -*-
"""
Generador del dataset SIMULADO de reseñas de audífonos (Proyecto N.º 20).

- Los productos son modelos reales; las reseñas son redactadas por el grupo
  (simuladas), NO copiadas de Amazon ni de ningún otro sitio.
- Se agrega suciedad controlada (mayúsculas, espacios, nulos, formatos de fecha)
  para poder aplicar el proceso KDD completo.
- Se divide en 90 (preparación) y 30 (prueba reservada), estratificado por
  sentimiento, con semilla fija para que sea reproducible.

Uso (desde la raíz del repositorio):
    python scripts/generar_dataset.py
"""
import os
import random
from datetime import date, timedelta

import pandas as pd

SEMILLA = 2026
random.seed(SEMILLA)

# (producto, opinion, calificacion, sentimiento, tema_referencia, uso_declarado)
R = []
def a(prod, txt, cal, sent, tema, uso):
    R.append((prod, txt, cal, sent, tema, uso))

# ---------------------------------------------------------------- Sony WH-1000XM5
P = "Sony WH-1000XM5"
a(P, "Llevo dos meses usándolos para estudiar en la biblioteca y la cancelación de ruido es una locura, ni escucho a la gente hablando al lado.", 5, "Positivo", "cancelacion_ruido", "estudio")
a(P, "La batería me dura toda la semana de trabajo, los cargo un par de veces al mes y listo.", 5, "Positivo", "bateria", "trabajo")
a(P, "El sonido es limpio y con buenos graves sin ser exagerado. Con LDAC en mi celular se nota la diferencia.", 5, "Positivo", "sonido", "diario")
a(P, "Muy cómodos, los tuve puestos cinco horas seguidas en un vuelo y no me dolieron las orejas.", 5, "Positivo", "comodidad", "viaje")
a(P, "Caros, pero valen cada peso. Los compré en oferta y estoy encantado, el micrófono en reuniones de Teams también cumple.", 4, "Positivo", "precio", "trabajo")
a(P, "Se conectan rápido al teléfono y a la laptop a la vez, cambio de uno a otro sin complicaciones.", 5, "Positivo", "conectividad", "trabajo")
a(P, "Excelentes para concentrarme, me los pongo y desaparece el ruido del aire acondicionado de la oficina.", 5, "Positivo", "cancelacion_ruido", "trabajo")
a(P, "Buen producto en general y la app tiene muchas opciones. Lo único es que ya no se doblan como los anteriores y ocupan más en la mochila.", 4, "Positivo", "comodidad", "viaje")
a(P, "Suenan muy bien y cancelan ruido, pero por el precio esperaba algo más. Es bueno, no es perfecto.", 3, "Neutral", "precio", "diario")
a(P, "La cancelación funciona, aunque en la calle con viento se cuela algo de ruido. Para la oficina está bien.", 3, "Neutral", "cancelacion_ruido", "trabajo")
a(P, "Después de cinco meses la diadema empezó a crujir y el soporte tardó semanas en responder. Mucho dinero para este problema.", 2, "Negativo", "durabilidad", "diario")
a(P, "Se desconectan solos de mi laptop con Windows cada cierto tiempo, tuve que reinstalar el driver bluetooth dos veces. Muy molesto.", 2, "Negativo", "conectividad", "trabajo")

# ---------------------------------------------------------------- AirPods Pro 2
P = "Apple AirPods Pro 2"
a(P, "Para mí los mejores intrauriculares si tienes iPhone, la conexión es instantánea y el modo transparencia suena muy natural.", 5, "Positivo", "conectividad", "diario")
a(P, "La cancelación de ruido en el bus es impresionante, ya no subo el volumen para tapar el motor.", 5, "Positivo", "cancelacion_ruido", "viaje")
a(P, "Calidad de sonido muy superior a los AirPods anteriores, graves más firmes y voces claras.", 5, "Positivo", "sonido", "diario")
a(P, "Me quedan cómodos con las almohadillas medianas, los uso para correr y no se me han caído ni una vez.", 5, "Positivo", "comodidad", "gym")
a(P, "El estuche con altavoz para localizarlo me salvó, los había dejado debajo del sofá jaja. Muy buen detalle.", 4, "Positivo", "conectividad", "diario")
a(P, "Llevan casi un año conmigo y siguen como el primer día, la batería del estuche rinde bastante.", 5, "Positivo", "bateria", "diario")
a(P, "Están bien, pero el precio es alto comparado con otras opciones que suenan casi igual en Android.", 3, "Neutral", "precio", "diario")
a(P, "La batería me da unas cinco horas con la cancelación activada, suficiente para el día pero justa en viajes largos.", 3, "Neutral", "bateria", "viaje")
a(P, "Funcionan bien para llamadas, pero en lugares con mucho ruido la otra persona me dice que me escucha bajito.", 3, "Neutral", "microfono", "trabajo")
a(P, "El audífono izquierdo empezó a sonar con estática a los tres meses. Me costó mucho que me lo cambiaran.", 1, "Negativo", "durabilidad", "diario")
a(P, "Me aprietan el oído y me duelen después de una hora, ninguna talla me quedó bien. Tuve que devolverlos.", 2, "Negativo", "comodidad", "diario")
a(P, "Con mi teléfono Android pierden casi todas las funciones, no lo sabía y pagué de más. Mala decisión.", 2, "Negativo", "conectividad", "diario")

# ---------------------------------------------------------------- JBL Tune 510BT
P = "JBL Tune 510BT"
a(P, "Por menos de 40 dólares es difícil encontrar algo mejor. Los graves de JBL se oyen fuertes y la batería es larguísima.", 5, "Positivo", "precio", "diario")
a(P, "Los uso para ir al trabajo y la batería me dura más de dos semanas con uso normal, ni me acuerdo de cargarlos.", 5, "Positivo", "bateria", "trabajo")
a(P, "Livianos y plegables, caben en el bolsillo de la chaqueta. Perfectos para llevarlos al gimnasio.", 4, "Positivo", "comodidad", "gym")
a(P, "Se emparejan con el celular en segundos y no he tenido cortes de audio.", 4, "Positivo", "conectividad", "diario")
a(P, "Buen sonido para lo que cuestan, con pop y reggaetón se sienten muy bien.", 4, "Positivo", "sonido", "diario")
a(P, "Cumplen lo básico. El sonido es correcto pero sin mucho detalle y no tienen cancelación de ruido, cosa que ya sabía por el precio.", 3, "Neutral", "cancelacion_ruido", "diario")
a(P, "Son cómodos por un rato, pero después de una hora las almohadillas me presionan las orejas. Para trayectos cortos sirven.", 3, "Neutral", "comodidad", "diario")
a(P, "Para llamadas regular, la voz se oye algo lejana, pero para escuchar música no tengo queja.", 3, "Neutral", "microfono", "diario")
a(P, "A los cuatro meses se rompió la bisagra de un lado. Se nota que el plástico es muy fino.", 2, "Negativo", "durabilidad", "diario")
a(P, "Los graves son demasiado exagerados y tapan las voces, el sonido me parece muy embarullado.", 2, "Negativo", "sonido", "diario")
a(P, "Tardan en reconectarse cuando los apago y los prendo, a veces tengo que olvidar el dispositivo y emparejar de nuevo.", 2, "Negativo", "conectividad", "diario")
a(P, "Intenté estudiar con ellos y el ruido de afuera se cuela completo, no sirven para concentrarse.", 2, "Negativo", "cancelacion_ruido", "estudio")

# ---------------------------------------------------------------- Soundcore Q30
P = "Anker Soundcore Q30"
a(P, "Increíble relación calidad precio: cancelación decente y 40 horas de batería. Los uso para estudiar en casa mientras mis hermanos hacen ruido.", 5, "Positivo", "cancelacion_ruido", "estudio")
a(P, "La app deja ajustar el ecualizador y los modos de cancelación, muy completa para lo que cuestan.", 4, "Positivo", "sonido", "diario")
a(P, "Llegaron bien empacados y se sienten sólidos. La batería me dura como dos semanas.", 5, "Positivo", "bateria", "diario")
a(P, "Los he usado en vuelos largos y son bastante cómodos, la almohadilla es suave.", 4, "Positivo", "comodidad", "viaje")
a(P, "Pagué mucho menos que por unos Sony y cumplen. No son lo mismo, pero para el uso diario sobran.", 4, "Positivo", "precio", "diario")
a(P, "La cancelación es buena para el precio, aunque con un ruido grave constante, como un motor, no es perfecta.", 3, "Neutral", "cancelacion_ruido", "viaje")
a(P, "El sonido es bueno aunque los agudos a veces suenan fuertes. Con el ecualizador lo arreglé.", 3, "Neutral", "sonido", "diario")
a(P, "Son un poco grandes y pesan más de lo que pensaba, pero se aguantan bien.", 3, "Neutral", "comodidad", "diario")
a(P, "Cuando hablo por teléfono mis compañeros me escuchan con eco, el micrófono es muy malo.", 2, "Negativo", "microfono", "trabajo")
a(P, "Se me desemparejan del celular cuando camino con el teléfono en el bolsillo trasero.", 2, "Negativo", "conectividad", "diario")
a(P, "A los seis meses la almohadilla izquierda se despegó y el material se está pelando. Decepcionante.", 2, "Negativo", "durabilidad", "diario")
a(P, "Con la cancelación activada se oye un siseo constante que me molesta cuando no hay música.", 2, "Negativo", "cancelacion_ruido", "estudio")

# ---------------------------------------------------------------- Razer BlackShark V2 X
P = "Razer BlackShark V2 X"
a(P, "Muy ligeros, puedo jugar seis horas seguidas sin cansancio. Los pasos en los shooters se escuchan clarísimos.", 5, "Positivo", "comodidad", "gaming")
a(P, "El micrófono se oye muy bien en Discord, mis compañeros de equipo dicen que se me entiende perfecto.", 5, "Positivo", "microfono", "gaming")
a(P, "Para el precio es una compra excelente para jugar en PC y consola.", 5, "Positivo", "precio", "gaming")
a(P, "El sonido posicional me ayuda mucho en Warzone, sé de dónde vienen los disparos.", 4, "Positivo", "sonido", "gaming")
a(P, "Sólidos y simples, conectan con el cable de 3.5 mm a cualquier cosa. Sin baterías ni drivers que fallen.", 4, "Positivo", "conectividad", "gaming")
a(P, "Buenos para jugar, pero para escuchar música no me convencen, el sonido es algo plano.", 3, "Neutral", "sonido", "gaming")
a(P, "Cómodos las primeras horas, pero luego la diadema me presiona la cabeza. Para sesiones normales están bien.", 3, "Neutral", "comodidad", "gaming")
a(P, "Se rompió el cable a los cinco meses, justo en la entrada del auricular. Muy frágil para el uso diario.", 1, "Negativo", "durabilidad", "gaming")
a(P, "El micrófono capta el ruido de mi ventilador y del teclado, y no hay forma de mejorarlo con software.", 2, "Negativo", "microfono", "gaming")
a(P, "No tienen cancelación ni aislamiento, escucho todo lo que pasa en mi cuarto mientras juego.", 2, "Negativo", "cancelacion_ruido", "gaming")
a(P, "Me aprietan mucho los lados de la cabeza, estiré la diadema con un libro y aun así molestan.", 2, "Negativo", "comodidad", "gaming")
a(P, "Esperaba más por el nombre Razer. El sonido es metálico y los graves casi no se sienten.", 2, "Negativo", "sonido", "gaming")

# ---------------------------------------------------------------- HyperX Cloud II
P = "HyperX Cloud II"
a(P, "Los uso hace años para jugar y siguen perfectos. La espuma de memoria es muy cómoda en sesiones largas.", 5, "Positivo", "comodidad", "gaming")
a(P, "El sonido envolvente virtual me ayuda a ubicar enemigos en CS y los graves están bien equilibrados.", 5, "Positivo", "sonido", "gaming")
a(P, "El micrófono desmontable tiene buena calidad y filtra bastante el ruido de fondo.", 4, "Positivo", "microfono", "gaming")
a(P, "Estructura de aluminio, se siente robusta. Después de dos años no tiene ni una fisura.", 5, "Positivo", "durabilidad", "gaming")
a(P, "Buena compra por el precio, mejor que muchos headsets que cuestan más.", 4, "Positivo", "precio", "gaming")
a(P, "Conexión estable por cable con la PC y la consola, sin retrasos de audio.", 4, "Positivo", "conectividad", "gaming")
a(P, "Buen headset, pero la almohadilla de cuero sintético da calor en verano y termino sudando.", 3, "Neutral", "comodidad", "gaming")
a(P, "El sonido es bueno para juegos, pero para música me parece algo oscuro y sin brillo.", 3, "Neutral", "sonido", "gaming")
a(P, "A los catorce meses se empezó a pelar el material de las almohadillas y dejó hojuelas negras en mi cabello.", 2, "Negativo", "durabilidad", "gaming")
a(P, "El micrófono mete estática cuando se mueve el cable, y no es práctico quitarlo y ponerlo siempre.", 2, "Negativo", "microfono", "gaming")
a(P, "Esperaba mejor sonido por lo que pagué. Los graves son flojos y las voces suenan nasales.", 2, "Negativo", "sonido", "gaming")
a(P, "El control de volumen del cable es incómodo y se suelta, y la caja USB falla a veces con mi laptop.", 2, "Negativo", "conectividad", "gaming")

# ---------------------------------------------------------------- Galaxy Buds2
P = "Samsung Galaxy Buds2"
a(P, "Son pequeños y casi no se sienten en la oreja, los uso todo el día en la oficina.", 5, "Positivo", "comodidad", "trabajo")
a(P, "Con mi Samsung se conectan al abrir el estuche y la cancelación de ruido funciona bien.", 4, "Positivo", "conectividad", "diario")
a(P, "El sonido me sorprendió, equilibrado y con buen detalle en las voces.", 4, "Positivo", "sonido", "diario")
a(P, "Los compré en rebaja y valen mucho la pena, pequeños y livianos para correr.", 4, "Positivo", "precio", "gym")
a(P, "La cancelación de ruido ayuda con sonidos constantes, pero no es tan fuerte como en otros modelos.", 3, "Neutral", "cancelacion_ruido", "viaje")
a(P, "La batería rinde unas cinco horas, suficiente para mi jornada, aunque tengo que cargar el estuche cada pocos días.", 3, "Neutral", "bateria", "trabajo")
a(P, "Funcionan bien con Samsung, pero con mi laptop Windows la experiencia es más limitada.", 3, "Neutral", "conectividad", "trabajo")
a(P, "Al poco tiempo el izquierdo se desconectaba y tuve que reiniciarlos varias veces. Muy molesto.", 2, "Negativo", "conectividad", "diario")
a(P, "Se me caen cuando corro, no tienen buen agarre. Para deporte no los recomiendo.", 2, "Negativo", "comodidad", "gym")
a(P, "En las llamadas se escucha mucho ruido de fondo, mi voz suena robótica cuando hay viento.", 2, "Negativo", "microfono", "trabajo")
a(P, "La batería cae rapidísimo con la cancelación activa y tras un año apenas dura tres horas.", 2, "Negativo", "bateria", "diario")
a(P, "Mala atención de la tienda cuando uno falló, y el precio que pagué no lo vale.", 1, "Negativo", "precio", "diario")

# ---------------------------------------------------------------- Bose QuietComfort 45
P = "Bose QuietComfort 45"
a(P, "Son lo más cómodo que he usado, después de horas casi no los siento.", 5, "Positivo", "comodidad", "trabajo")
a(P, "Cancelación de ruido excelente, me permiten estudiar en cafeterías llenas de gente.", 5, "Positivo", "cancelacion_ruido", "estudio")
a(P, "Sonido equilibrado y natural, ideal para jazz y música clásica.", 5, "Positivo", "sonido", "diario")
a(P, "Los llevé a un viaje de doce horas y la batería aguantó sin problemas. Se doblan y caben en su estuche.", 5, "Positivo", "bateria", "viaje")
a(P, "El micrófono se oye bien en videollamadas y emparejarlos con dos dispositivos es fácil.", 4, "Positivo", "microfono", "trabajo")
a(P, "Caros, pero los uso a diario desde hace un año y siguen perfectos.", 4, "Positivo", "durabilidad", "diario")
a(P, "Muy buenos, pero por lo que cuestan esperaba algo más innovador. Los Sony me parece que cancelan un poco mejor.", 4, "Neutral", "precio", "diario")
a(P, "Sonido agradable aunque algo plano para mi gusto, me gustarían más graves.", 3, "Neutral", "sonido", "diario")
a(P, "Cuando los uso con la laptop hay a veces un pequeño retraso en el audio de los videos.", 3, "Neutral", "conectividad", "trabajo")
a(P, "A los ocho meses se aflojó la bisagra y la diadema se siente floja. Mala calidad para el precio.", 2, "Negativo", "durabilidad", "diario")
a(P, "Se me desconectan de la tableta y tengo que volver a emparejarlos cada semana.", 2, "Negativo", "conectividad", "diario")
a(P, "Me parecieron demasiado caros para lo que ofrecen, hay alternativas más baratas con características parecidas.", 2, "Negativo", "precio", "diario")

# ---------------------------------------------------------------- Jabra Elite 4
P = "Jabra Elite 4"
a(P, "Por el precio ofrecen cancelación de ruido y multipunto, me sorprendió que funcionaran tan bien.", 5, "Positivo", "cancelacion_ruido", "trabajo")
a(P, "Muy pequeños y cómodos, los uso en el gimnasio y no se mueven.", 5, "Positivo", "comodidad", "gym")
a(P, "Resisten sudor y polvo, los llevo a todas partes y siguen como nuevos.", 4, "Positivo", "durabilidad", "gym")
a(P, "Las llamadas se escuchan muy claras, mis clientes no notan que estoy con audífonos.", 5, "Positivo", "microfono", "trabajo")
a(P, "Sonido agradable y la app de Jabra permite ajustar el ecualizador a mi gusto.", 4, "Positivo", "sonido", "diario")
a(P, "La batería dura unas cinco horas con cancelación activa, está bien pero no es para viajes largos.", 3, "Neutral", "bateria", "viaje")
a(P, "El sonido es bueno aunque le faltan graves. Para podcasts y llamadas es perfecto.", 3, "Neutral", "sonido", "diario")
a(P, "La cancelación es básica, ayuda un poco pero no elimina el ruido de la calle.", 3, "Neutral", "cancelacion_ruido", "diario")
a(P, "El estuche se rompió a los tres meses, la tapa dejó de cerrar bien.", 2, "Negativo", "durabilidad", "diario")
a(P, "Se corta el derecho cuando estoy en el metro con mucha gente. Pierdo la señal constantemente.", 2, "Negativo", "conectividad", "viaje")
a(P, "Me lastiman por dentro después de un rato, las almohadillas de silicona no me sirven.", 2, "Negativo", "comodidad", "diario")
a(P, "Pagué más de lo que valen, hay opciones parecidas más baratas con mejor autonomía.", 3, "Negativo", "precio", "diario")

# ---------------------------------------------------------------- Redmi Buds 4 Pro
P = "Xiaomi Redmi Buds 4 Pro"
a(P, "Increíble sonido por el precio, los graves son profundos y no tapan las voces.", 5, "Positivo", "sonido", "diario")
a(P, "La cancelación de ruido es sorprendente para lo que cuestan, los uso en el bus y se nota mucho.", 5, "Positivo", "cancelacion_ruido", "viaje")
a(P, "La batería rinde bastante y el estuche carga rápido, nunca me quedo sin audio.", 4, "Positivo", "bateria", "diario")
a(P, "Los compré por recomendación de un amigo y son los mejores audífonos baratos que he tenido.", 5, "Positivo", "precio", "diario")
a(P, "Se conectan rápido a mi celular Xiaomi y la conexión es estable.", 4, "Positivo", "conectividad", "diario")
a(P, "Cómodos para uso diario y de diseño discreto, los uso para estudiar sin problema.", 4, "Positivo", "comodidad", "estudio")
a(P, "El sonido es bueno, pero el micrófono para llamadas es regular y se oye lejano.", 3, "Neutral", "microfono", "diario")
a(P, "La app para iPhone no está disponible, así que no puedo personalizar nada. Por lo demás funcionan bien.", 3, "Neutral", "conectividad", "diario")
a(P, "La cancelación es buena pero no tan fuerte como unos de gama alta, lo cual es normal por el precio.", 3, "Neutral", "cancelacion_ruido", "viaje")
a(P, "Tras tres meses de uso van bien, aunque el estuche se raya muy fácil.", 3, "Neutral", "durabilidad", "diario")
a(P, "Un auricular dejó de cargar a los dos meses y me costó que respondieran la garantía.", 1, "Negativo", "durabilidad", "diario")
a(P, "Se me corta el audio cuando camino por zonas con muchas redes wifi.", 2, "Negativo", "conectividad", "diario")

assert len(R) == 120, len(R)
assert len(set(r[1] for r in R)) == 120, "hay opiniones repetidas"

# ------------------------------------------------------------------ mezclar y numerar
random.shuffle(R)
df = pd.DataFrame(R, columns=["producto", "opinion", "calificacion", "sentimiento",
                              "tema_referencia", "uso_declarado"])
df.insert(0, "id", range(1, 121))

# ------------------------------------------------------------------ fechas (2025-03 a 2026-11)
inicio, fin = date(2025, 3, 1), date(2026, 11, 30)
def fecha_aleatoria():
    d = inicio + timedelta(days=random.randint(0, (fin - inicio).days))
    r = random.random()
    if r < 0.82:
        return d.strftime("%d/%m/%Y")
    if r < 0.92:
        return d.strftime("%Y-%m-%d")
    return d.strftime("%d-%m-%Y")
df["fecha"] = [fecha_aleatoria() for _ in range(120)]

# ------------------------------------------------------------------ suciedad controlada
def sucio_producto(p):
    r = random.random()
    if r < 0.12: return p.lower()
    if r < 0.20: return p.upper()
    if r < 0.28: return "  " + p + " "
    return p
df["producto"] = df["producto"].apply(sucio_producto)

def sucia_opinion(t):
    r = random.random()
    if r < 0.05: return t.upper()
    if r < 0.13: return "  " + t + "  "
    if r < 0.19: return t.rstrip(".") + "!!!"
    if r < 0.24: return t.lower()
    return t
df["opinion"] = df["opinion"].apply(sucia_opinion)

# nulos: 6 en calificacion, 6 en fecha, 5 en tema_referencia (filas distintas por columna)
for col, n in (("calificacion", 6), ("fecha", 6), ("tema_referencia", 5)):
    for i in random.sample(range(120), n):
        df.loc[i, col] = None

df["calificacion"] = df["calificacion"].astype("Int64")

# ------------------------------------------------------------------ división 90/30 estratificada
def dividir(df, frac=0.25, semilla=SEMILLA):
    prueba_idx = []
    for _, g in df.groupby("sentimiento"):
        prueba_idx += g.sample(n=round(len(g) * frac), random_state=semilla).index.tolist()
    prueba = df.loc[sorted(prueba_idx)]
    prep = df.drop(index=prueba.index)
    return prep, prueba

prep, prueba = dividir(df)

os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/opiniones_audifonos_sucio.csv", index=False, encoding="utf-8")
prep.to_csv("data/processed/preparacion_90.csv", index=False, encoding="utf-8")
prueba.to_csv("data/processed/prueba_30_reservada.csv", index=False, encoding="utf-8")

print("Total:", len(df), "| preparación:", len(prep), "| prueba:", len(prueba))
print("\nSentimiento en preparación:\n", prep["sentimiento"].value_counts().to_dict())
print("Sentimiento en prueba:\n", prueba["sentimiento"].value_counts().to_dict())
print("\nNulos:\n", df.isna().sum().to_dict())
