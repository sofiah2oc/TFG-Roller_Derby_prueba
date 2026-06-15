
import numpy as np

#Exp_xx_2_v6 
def resolver_colision_frenet(jammer, bloqueadora, frenet):

    s_j_before = jammer.s
    d_j_before = jammer.d

    s_b_before = bloqueadora.s
    d_b_before = bloqueadora.d
    # =========================
    # 1. POSICIONES
    # =========================
    xj, yj = jammer.posicion_xy()
    xb, yb = bloqueadora.posicion_xy()

    dx = xb - xj
    dy = yb - yj
    dist = np.hypot(dx, dy)

    d_contacto = jammer.radio + bloqueadora.radio

    if dist >= d_contacto or dist < 1e-6:
        return {
            "colision": False
        }

    s_antes = jammer.s

    # =========================
    # 2. NORMAL DE COLISIÓN
    # =========================
    nx = dx / dist
    ny = dy / dist

    overlap = d_contacto - dist

    # =========================
    # 3. BASE FRENET
    # =========================
    tx, ty = frenet.tangente_en_s(jammer.s)
    nx_f, ny_f = frenet.normal_en_s(jammer.s)

    dot_t = nx * tx + ny * ty          # componente tangencial
    dot_n = nx * nx_f + ny * ny_f      # componente lateral 

    # =========================
    # 4. SEPARACIÓN
    # =========================
    separacion = overlap * 0.7

    xj -= nx * separacion
    yj -= ny * separacion

    xb += nx * separacion
    yb += ny * separacion

    # =========================
    # 5. EMPUJE
    # =========================
    L = frenet.longitud_pista
    dist_s = (jammer.s - bloqueadora.s + L/2) % L - L/2
    radio = jammer.radio + bloqueadora.radio
    alineados = abs(dist_s) < (radio *0.5)
    
    es_bloqueo = (
        bloqueadora.tipo == "bloqueadora" and
        jammer.tipo == "jammer" and alineados and
        bloqueadora.accion_actual in [2, 3]
    )

    if es_bloqueo:
        # lateralidad (0 → frontal, 1 → lateral puro)
        factor_lateral = abs(dot_n)

        fuerza_lateral = 0.3 * factor_lateral**2

    factor_bloqueo = (1 - bloqueadora.fatiga )
    #fuerza que hace la bloqueadora sobre el jammer
    fuerza_b = overlap * (0.3 * factor_bloqueo)
    #fuerza que hace el jammer sobre la bloqueadora (menos, por acción-reacción)
    fuerza_j= overlap * (0.3*(bloqueadora.fatiga + 0.1))

    xb += nx * fuerza_j
    yb += ny * fuerza_j

    xj -= nx * fuerza_b
    yj -= ny * fuerza_b

    # =========================
    # 6. VOLVER A FRENET
    # =========================
    jammer.s, jammer.d = frenet.xy_a_sd(xj, yj)
    if es_bloqueo:
        fuerza_lateral = 0.4 * abs(dot_n)**2
        # empuje directo en d
        jammer.d -= fuerza_lateral
        
        #fuerzaj = overlap * (0.1 + 0.9 * bloqueadora.fatiga)
        #xb += nx * fuerzaj        
        #yb += ny * fuerzaj

    bloqueadora.s, bloqueadora.d = frenet.xy_a_sd(xb, yb)
    # =========================
    # 7. EFECTO BLOQUEO (LONGITUDINAL)
    # =========================
    #if dot_t > 0:
    factor = (1 - bloqueadora.fatiga)
    jammer.v *= (1 - 0.9 * factor)
  
    # =========================
    # 8. FATIGA
    # =========================
    if (bloqueadora.tipo == "bloqueadora" and
        jammer.tipo == "jammer"):
        bloqueadora.fatiga += bloqueadora.fatiga_por_colision * overlap
        bloqueadora.fatiga = np.clip(bloqueadora.fatiga, 0, 1)

    # =========================
    # 9. MÉTRICAS DEBUG
    # =========================
    L = frenet.longitud_pista
    delta_s = (jammer.s - s_antes + L/2) % L - L/2

    return {
        "colision": True,
        "overlap": overlap,
        "dot_t": dot_t,
        "dot_n": dot_n,
        "velocidad_jammer": jammer.v,
        "delta_s": delta_s
    }

    