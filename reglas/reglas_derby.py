
def limites_pista_en_s(frenet, limites_pista, ds, s):

    s = s % frenet.longitud_pista

    idx = min(int(s/ds), len(limites_pista)-2)

    s0, dmin0, dmax0 = limites_pista[idx]
    s1, dmin1, dmax1 = limites_pista[idx+1]

    t = (s-s0)/(s1-s0)

    dmin = dmin0 + t*(dmin1-dmin0)
    dmax = dmax0 + t*(dmax1-dmax0)

    return dmin, dmax


def dentro_pista(frenet, limites_pista, ds, s, d):

    dmin, dmax = limites_pista_en_s(frenet, limites_pista, ds, s)
    dentro=  (dmin <= d <= dmax)
    #if not dentro:
        #print("fuera de pista")
    return dentro

def es_colision_legal(pack, jammer):
    return pack.en_zona_contacto(jammer)

def ha_pasado_pack(estado_anterior, estado_actual):
    return estado_anterior == "dentro" and estado_actual == "delante"