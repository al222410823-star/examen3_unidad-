# MI ESPACIO DE BUSQUEDA - MAPA LABORATORIO A BIBLIOTECA

MAPA = {
    "LABORATORIO": ["CAFETERIA", "ACTAS"],
    "CAFETERIA": ["BIBLIOTECA"],
    "AULAS": ["AUDITORIO", "BIBLIOTECA"],
    "AUDITORIO": ["BIBLIOTECA"],
    "BIBLIOTECA": [],
    "ACTAS": []  
}


def buscar_ruta(inicio, objetivo):

    cola = [[inicio]]
    visitados = set()

    while cola:
        ruta_actual = cola.pop(0)
        nodo_actual = ruta_actual[-1]

        if nodo_actual == objetivo:
            return ruta_actual

        if nodo_actual not in visitados:
            visitados.add(nodo_actual)
            for vecino in MAPA.get(nodo_actual, []):
                nueva_ruta = list(ruta_actual)
                nueva_ruta.append(vecino)
                cola.append(nueva_ruta)
    
    return None

inicio = "LABORATORIO"
fin = "BIBLIOTECA"

ruta = buscar_ruta(inicio, fin)

if ruta:
    print(f"Ruta encontrada de {inicio} a {fin}:")
    print(" -> ".join(ruta))
else:
    print(f"No hay ruta de {inicio} a {fin}")


def buscar_todas_rutas(inicio, objetivo, ruta=[]):
    ruta = ruta + [inicio]
    if inicio == objetivo:
        return [ruta]
    if inicio not in MAPA:
        return []
    
    rutas = []
    for nodo in MAPA[inicio]:
        if nodo not in ruta:
            nuevas_rutas = buscar_todas_rutas(nodo, objetivo, ruta)
            for r in nuevas_rutas:
                rutas.append(r)
    return rutas

print("\nTodas las rutas posibles:")
for r in buscar_todas_rutas("LABORATORIO", "BIBLIOTECA"):
    print(" -> ".join(r))