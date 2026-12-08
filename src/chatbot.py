# -*- coding: utf-8 -*-
"""
Chatbot de RESEÑAS (recuperación, sin LLM) - se coloca en src/chatbot.py

Idea: el bot NO inventa nada. Cada respuesta sale de las 120 reseñas reales del dataset:
  1) entiende la pregunta (producto, tema, sentimiento, tipo de pregunta) con reglas fijas;
  2) filtra el DataFrame con esos datos;
  3) ordena por similitud TF-IDF (misma vectorización del proyecto) y cita reseñas textuales;
  4) si es pregunta de conteo/ranking, calcula con pandas.
Reutiliza preprocesamiento.py, sentimientos.py y clustering.py: nada se reentrena.
"""
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocesamiento import (PRODUCTOS_CANONICOS, cargar_particiones,  # noqa: E402
                              limpiar_texto, validar_entrada)

# Alias cortos -> producto canónico (la gente no escribe "Anker Soundcore Q30" completo)
ALIAS_PRODUCTO = {
    "sony": "Sony WH-1000XM5", "xm5": "Sony WH-1000XM5",
    "airpods": "Apple AirPods Pro 2", "apple": "Apple AirPods Pro 2",
    "jbl": "JBL Tune 510BT", "anker": "Anker Soundcore Q30", "soundcore": "Anker Soundcore Q30",
    "razer": "Razer BlackShark V2 X", "blackshark": "Razer BlackShark V2 X",
    "hyperx": "HyperX Cloud II", "samsung": "Samsung Galaxy Buds2", "buds2": "Samsung Galaxy Buds2",
    "bose": "Bose QuietComfort 45", "jabra": "Jabra Elite 4",
    "xiaomi": "Xiaomi Redmi Buds 4 Pro", "redmi": "Xiaomi Redmi Buds 4 Pro",
}
# Palabras clave (ya sin tildes) -> tema del dataset
TEMAS = {
    "bateria": ["bateria", "carga", "autonomia", "dura", "duracion de la bateria"],
    "sonido": ["sonido", "graves", "agudos", "audio", "calidad de sonido"],
    "conectividad": ["bluetooth", "conexion", "conectividad", "emparej", "desconect", "latencia"],
    "comodidad": ["comod", "ergonomi", "almohadilla", "peso", "ajuste", "duelen", "incomod"],
    "precio": ["precio", "caro", "barato", "costo", "vale la pena", "calidad precio"],
    "durabilidad": ["durabilidad", "se rompe", "rompieron", "resistente", "construccion", "garantia"],
    "microfono": ["microfono", "llamadas", "voz", "mic"],
    "cancelacion_ruido": ["cancelacion", "ruido", "anc"],
}
USOS = {"gaming": ["gaming", "gamer", "juegos", "jugar"], "gym": ["gym", "gimnasio", "ejercicio", "entrenar"],
        "viaje": ["viaje", "viajar", "avion"], "trabajo": ["trabajo", "oficina", "reuniones"],
        "estudio": ["estudi", "universidad"], "diario": ["diario", "diaria"]}
MIN_RESENAS = 2   # un producto necesita al menos estas reseñas para entrar al ranking
PESO_PRIOR = 3    # "reseñas imaginarias" con la nota media global: evita que 1 reseña de 5/5 gane
SENT_NEG = ["problema", "queja", "malo", "mal ", "negativ", "defecto", "falla", "desventaja", "no gusta"]
SENT_POS = ["bueno", "buena", "ventaja", "positiv", "gusta", "recomiend", "excelente"]


def _sin_tildes(t):
    return re.sub(r"[^\w\s-]", " ", t.lower().translate(str.maketrans("áéíóúü", "aeiouu")))


class ChatbotResenas:
    def __init__(self, df=None):
        if df is None:
            prep, prueba = cargar_particiones()
            df = pd.concat([prep, prueba], ignore_index=True)
        self.df = df.reset_index(drop=True)
        # Índice de búsqueda: se ajusta con el texto de las reseñas, no con etiquetas
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matriz = self.vec.fit_transform(self.df["texto_limpio"])

    # ---------- 1) entender la pregunta ----------
    def entender(self, pregunta):
        q = _sin_tildes(pregunta)
        producto = next((p for a, p in ALIAS_PRODUCTO.items() if re.search(rf"\b{a}\b", q)), None)
        if producto is None:
            producto = next((p for p in PRODUCTOS_CANONICOS if _sin_tildes(p) in q), None)
        temas = [t for t, kws in TEMAS.items() if any(k in q for k in kws)]
        sent = "Negativo" if any(k in q for k in SENT_NEG) else ("Positivo" if any(k in q for k in SENT_POS) else None)
        uso = next((u for u, kws in USOS.items() if any(k in q for k in kws)), None)
        if re.search(r"cuant|porcentaje|proporcion|cantidad", q):
            tipo = "conteo"
        elif re.search(r"recomiend|recomend|\bmejor|\bpeor|ranking|conviene|comprar|elegir|"
                       r"que (audifono|modelo|marca)|cual (comprar|elegir)", q):
            tipo = "recomendar"
        else:
            tipo = "buscar"
        return {"producto": producto, "temas": temas, "sentimiento": sent, "uso": uso, "tipo": tipo,
                "peor": bool(re.search(r"\bpeor", q))}

    # ---------- 2) filtrar ----------
    def _filtrar(self, f):
        m = pd.Series(True, index=self.df.index)
        if f["producto"]:
            m &= self.df["producto"] == f["producto"]
        if f["temas"]:
            m &= self.df["tema_referencia"].isin(f["temas"])
        if f["sentimiento"]:
            m &= self.df["sentimiento"] == f["sentimiento"]
        if f["uso"]:
            m &= self.df["uso_declarado"] == f["uso"]
        return m

    # ---------- 3) responder ----------
    def responder(self, pregunta, k=3):
        if re.fullmatch(r"\s*(hola|buenas|hey|saludos)[\s!.]*", pregunta.lower()):
            return {"respuesta": "Hola. Pregúntame por un audífono, un tema o los problemas más comunes.", "evidencia": []}
        ok, msg = validar_entrada(pregunta)
        if not ok:
            return {"respuesta": msg, "evidencia": []}
        f = self.entender(pregunta)
        if f["tipo"] == "recomendar":
            return self._recomendar(f, k)
        if not (f["producto"] or f["temas"] or f["sentimiento"] or f["uso"]):
            return {"respuesta": "Solo puedo hablar de las reseñas de los 10 audífonos del dataset. "
                                 "Pregúntame por un producto, un tema (batería, sonido, precio...) "
                                 "o por problemas/ventajas.", "evidencia": []}
        m = self._filtrar(f)
        sub = self.df[m]
        if sub.empty:
            return {"respuesta": "No hay reseñas que cumplan esa combinación; prueba con menos filtros.",
                    "evidencia": []}
        if f["tipo"] == "conteo":
            c = sub["sentimiento"].value_counts()
            tot = len(sub)
            partes = ", ".join(f"{n} {s.lower()}s ({n / tot:.0%})" for s, n in c.items())
            return {"respuesta": f"Hay {tot} reseñas con esos criterios: {partes}.",
                    "evidencia": self._top(pregunta, m, k)}
        ev = self._top(pregunta, m, k)
        etiq = f["producto"] or "los audífonos"
        if f["temas"]:
            # un promedio por cada tema pedido (ej. "sonido y precio" -> dos promedios)
            lineas = [f"{t}: {self._promedio(sub[sub['tema_referencia'] == t])}"
                      for t in f["temas"] if (sub["tema_referencia"] == t).any()]
            texto = f"Sobre {etiq}, " + "; ".join(lineas) + ". Las reseñas más relacionadas:"
        else:
            texto = f"Sobre {etiq}, {self._promedio(sub)}. Las reseñas más relacionadas:"
        return {"respuesta": texto, "evidencia": ev}

    def _recomendar(self, f, k=3):
        """Recomienda productos según uno o varios temas (y/o un uso). Todo sale de las reseñas."""
        m = pd.Series(True, index=self.df.index)
        if f["temas"]:
            m &= self.df["tema_referencia"].isin(f["temas"])
        if f["uso"]:
            m &= self.df["uso_declarado"] == f["uso"]
        sub = self.df[m].assign(nota=lambda d: pd.to_numeric(d["calificacion"], errors="coerce")).dropna(subset=["nota"])
        criterio = " + ".join(f["temas"] + ([f"uso {f['uso']}"] if f["uso"] else [])) or "todas las reseñas"
        g = sub.groupby("producto").agg(n=("nota", "size"), media=("nota", "mean"),
                                        pos=("sentimiento", lambda x: (x == "Positivo").mean()))
        g = g[g["n"] >= MIN_RESENAS]
        if g.empty:
            return {"respuesta": f"Hay muy pocas reseñas sobre {criterio} para recomendar con base "
                                 f"(mínimo {MIN_RESENAS} por producto). Prueba con menos criterios.", "evidencia": []}
        # Puntaje ajustado (promedio bayesiano): media del producto "tirada" hacia la media global
        # según cuántas reseñas tiene. Con pocas reseñas el puntaje se queda cerca del promedio general.
        mg = sub["nota"].mean()
        g["puntaje"] = (g["n"] * g["media"] + PESO_PRIOR * mg) / (g["n"] + PESO_PRIOR)
        g = g.sort_values("puntaje", ascending=f["peor"])
        ganador = g.index[0]
        fila = lambda p, r: f"{p} ({r['media']:.1f}/5, {int(r['n'])} reseñas, {r['pos']:.0%} positivas)"
        texto = (f"{'Evitaría' if f['peor'] else 'Te recomiendo'} {fila(ganador, g.iloc[0])} "
                 f"según {criterio}.")
        if len(g) > 1:
            texto += " Le siguen: " + "; ".join(fila(p, r) for p, r in g.iloc[1:k].iterrows()) + "."
        if g.iloc[0]["n"] < 4:
            texto += " Ojo: se basa en pocas reseñas."
        # La evidencia debe ir en la MISMA dirección que la recomendación: las reseñas mejor
        # calificadas del ganador (o las peor calificadas si se está advirtiendo contra él).
        del_ganador = sub[sub["producto"] == ganador]
        media_g = del_ganador["nota"].mean()
        lado = del_ganador[del_ganador["nota"] <= media_g] if f["peor"] else del_ganador[del_ganador["nota"] >= media_g]
        cand = lado.sort_values("nota", ascending=f["peor"], kind="stable").head(2)
        ev = [{"producto": r["producto"], "opinion": r["opinion"],
               "sentimiento": r["sentimiento"], "calificacion": r["calificacion"]} for _, r in cand.iterrows()]
        texto += " Reseñas que lo respaldan:" if not f["peor"] else " Reseñas que lo explican:"
        return {"respuesta": texto, "evidencia": ev}

    @staticmethod
    def _promedio(sub):
        """Promedio de calificación (1-5) y reparto de sentimientos de un conjunto de reseñas."""
        notas = pd.to_numeric(sub["calificacion"], errors="coerce").dropna()
        prom = f"{notas.mean():.1f}/5" if len(notas) else "sin calificaciones"
        c = sub["sentimiento"].value_counts()
        plural = {"Positivo": "positivos", "Neutral": "neutrales", "Negativo": "negativos"}
        reparto = ", ".join(f"{n} {s.lower() if n == 1 else plural[s]}" for s, n in c.items())
        return f"promedio {prom} sobre {len(sub)} {'reseña' if len(sub) == 1 else 'reseñas'} ({reparto})"

    def _top(self, pregunta, mascara, k):
        idx = mascara[mascara].index
        sim = cosine_similarity(self.vec.transform([limpiar_texto(pregunta)]), self.matriz[idx]).ravel()
        orden = sim.argsort()[::-1][:k]
        return [{"producto": self.df.at[idx[i], "producto"], "opinion": self.df.at[idx[i], "opinion"],
                 "sentimiento": self.df.at[idx[i], "sentimiento"], "calificacion": self.df.at[idx[i], "calificacion"]}
                for i in orden]


if __name__ == "__main__":
    bot = ChatbotResenas()
    for p in ["¿Qué problemas tienen los Bose con la conectividad?",
              "¿Qué dicen de la batería de los AirPods?",
              "¿Cuántas reseñas negativas hay sobre el precio?",
              "¿Cuál es el mejor audífono para gaming en sonido?",
              "¿Quién ganó el mundial?", "hola"]:
        r = bot.responder(p)
        print("\nP:", p, "\nR:", r["respuesta"])
        for e in r["evidencia"]:
            print("   -", e["producto"], f"[{e['sentimiento']}, {e['calificacion']}/5]", e["opinion"][:90])
