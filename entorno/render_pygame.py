import pygame


class RenderizadorPista:
    def __init__(self, window_size=(1100, 650)):
        self.W, self.H = window_size
        self.pantalla = None
        self.reloj = None
        self.fuente = None

    def iniciar(self, titulo="Pista"):
        if self.pantalla is None:
            pygame.init()
            pygame.display.set_caption(titulo)
            self.pantalla = pygame.display.set_mode((self.W, self.H))
            self.reloj = pygame.time.Clock()
            self.fuente = pygame.font.Font(None, 24)

    def mundo_a_px(self, x_m, y_m, mundo_x, mundo_y):
        x0, x1 = mundo_x
        y0, y1 = mundo_y
        px = int((x_m - x0) / (x1 - x0) * self.W)
        py = int((y1 - y_m) / (y1 - y0) * self.H)
        return px, py

    def dibujar_polilinea(self, puntos_mundo, color, grosor, mundo_x, mundo_y):
        pts_px = [self.mundo_a_px(x, y, mundo_x, mundo_y) for x, y in puntos_mundo]
        pygame.draw.lines(self.pantalla, color, False, pts_px, grosor)

    def dibujar_segmento(self, p0, p1, color, grosor, mundo_x, mundo_y):
        pygame.draw.line(
            self.pantalla,
            color,
            self.mundo_a_px(*p0, mundo_x, mundo_y),
            self.mundo_a_px(*p1, mundo_x, mundo_y),
            grosor,
        )

    def cerrar(self):
        if self.pantalla is not None:
            pygame.quit()
            self.pantalla = None
            self.reloj = None
            self.fuente = None