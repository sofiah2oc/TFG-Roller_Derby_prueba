class Pack:
    def __init__(self, frenet, s_inicial=50.0, longitud=7.0, velocidad=3):
        self.track_length = frenet.longitud_pista
        self.s = s_inicial
        self.L = longitud
        self.v = velocidad

    def actualizar(self, dt):
        self.s = (self.s + self.v * dt) % self.track_length
        
    def estado_jammer(self, jammer):
        L = self.track_length

        s_j = jammer.s % L
        s_pack = self.s % L

        # distancia SIGNADA (clave)
        dist = (s_j - s_pack + L/2) % L - L/2

        # dentro del pack
        if abs(dist) <= self.L / 2:
            return "dentro"
        
        # delante o detrás
        if dist > 0:
            return "delante"
        else:
            return "detras"

    def en_zona_contacto(self, bloqueadora, margen=6.0):
        L = self.track_length

        s_b = bloqueadora.s % L
        s_pack = self.s % L

        dist = (s_b - s_pack + L/2) % L - L/2

        return abs(dist) <= (self.L / 2 + margen)