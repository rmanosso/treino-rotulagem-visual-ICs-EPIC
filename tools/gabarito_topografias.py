"""Folha A4 (paisagem) para colorir: padrões esquemáticos de topografia de ICs.
Página 1: contornos tracejados + sinais (+/−) para pintar. Página 2: referência colorida.
Padrões idealizados, baseados nas descrições de Chaumon et al. (2015) e da literatura de EEG."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Polygon, Ellipse, FancyBboxPatch, Rectangle

# Sistema 10-20 (19 canais), projeção azimutal: nariz para cima, raio 0.5 = borda (Fp, T, O)
EL = {
    "Fp1": (-0.155, 0.476), "Fp2": (0.155, 0.476),
    "F7": (-0.405, 0.294), "F3": (-0.20, 0.25), "Fz": (0.0, 0.25), "F4": (0.20, 0.25), "F8": (0.405, 0.294),
    "T3": (-0.5, 0.0), "C3": (-0.25, 0.0), "Cz": (0.0, 0.0), "C4": (0.25, 0.0), "T4": (0.5, 0.0),
    "T5": (-0.405, -0.294), "P3": (-0.20, -0.25), "Pz": (0.0, -0.25), "P4": (0.20, -0.25), "T6": (0.405, -0.294),
    "O1": (-0.155, -0.476), "O2": (0.155, -0.476),
}
R_HEAD = 0.56

C, A = "cerebro", "artefato"
# (título, classe, fontes [(x, y, sigma, amplitude)], linhas de texto)
PADROES = [
    ("Alfa posterior", C, [(0, -0.36, 0.22, 1)],
     ["Topo: mancha suave em Pz/O1/O2,", "degradê até o centro", "PSD: pico α 8–13 Hz", "Série: oscilação contínua"]),
    ("Rolândico (mu/β)", C, [(-0.25, 0.0, 0.17, 1)],
     ["Topo: mancha suave em C3 (ou C4)", "", "PSD: picos ~10 e ~20 Hz", "Série: oscilação contínua"]),
    ("Teta frontal medial", C, [(0, 0.17, 0.19, 1)],
     ["Topo: mancha suave em Fz/Cz", "", "PSD: pico θ 5–7 Hz", "Série: oscilação contínua"]),
    ("Dipolo tangencial", C, [(-0.16, 0.18, 0.2, 1), (0.16, -0.18, 0.2, -1)],
     ["Topo: dois polos opostos,", "transição suave entre eles", "PSD: 1/f, pico α ou β", "Série: oscilação contínua"]),
    ("Par simétrico bilateral", C, [(-0.3, -0.2, 0.15, 1), (0.3, -0.2, 0.15, 1)],
     ["Topo: duas manchas iguais,", "uma em cada hemisfério", "PSD: 1/f, pico α", "Série: oscilação contínua"]),

    ("Piscada", A, [(0, 0.64, 0.21, 1)],
     ["Topo: frontal bilateral (Fp1/Fp2),", "some para trás", "PSD: < 5 Hz, sem α", "Série: picos de 200–400 ms, raros"]),
    ("Sacada horizontal", A, [(-0.44, 0.42, 0.16, 1), (0.44, 0.42, 0.16, -1)],
     ["Topo: F7 × F8 com polos opostos", "", "PSD: baixa frequência", "Série: degraus (vai e fica)"]),
    ("Coração (ECG)", A, [(-0.65, -0.55, 0.45, 1), (0.65, 0.55, 0.45, -1)],
     ["Topo: gradiente amplo, diagonal", "", "PSD: ~1 Hz e harmônicos", "Série: picos QRS regulares (~1/s)"]),
    ("Canal ruim / pop", A, [(*EL["T5"], 0.045, 1)],
     ["Topo: um único eletrodo", "(qualquer posição)", "PSD: variável, sem α", "Série: saltos e degraus"]),
    ("Epileptiforme temporal", C, [(-0.42, 0.1, 0.16, 1)],
     ["CUIDADO: focal, mas suave e", "pega vizinhos (F7, T3, T5)", "PSD: componentes rápidas", "Série: ponta-onda → manter"]),

    ("Músculo temporal", A, [(-0.53, 0.03, 0.08, 1), (-0.46, -0.17, 0.07, -0.6)],
     ["Topo: focal na borda (T3/T4),", "não dipolar", "PSD: plana ou subindo > 20 Hz", "Série: rajadas rápidas"]),
    ("Músculo bilateral", A, [(-0.52, 0.12, 0.08, 1), (0.52, 0.12, 0.08, 1)],
     ["Topo: bordas temporais dos", "dois lados (mastigar, falar)", "PSD: plana ou subindo > 20 Hz", "Série: rajadas rápidas"]),
    ("Músculo do pescoço", A, [(-0.2, -0.57, 0.09, 1), (0.2, -0.57, 0.09, 1)],
     ["Topo: borda posterior baixa", "(O1, O2, T5, T6)", "PSD: plana ou subindo > 20 Hz", "Série: ruído contínuo"]),
    ("Minhas anotações", None, [], ["", "", "", ""]),
    ("Minhas anotações", None, [], ["", "", "", ""]),
]

def campo(fontes, n=161):
    g = np.linspace(-R_HEAD, R_HEAD, n)
    X, Y = np.meshgrid(g, g)
    Z = np.zeros_like(X)
    for x, y, s, a in fontes:
        Z += a * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * s ** 2))
    fora = X ** 2 + Y ** 2 > (R_HEAD - 0.005) ** 2
    return X, Y, np.ma.array(Z, mask=fora)

def cabeca(ax, lw=1.2):
    ax.add_patch(Circle((0, 0), R_HEAD, fill=False, lw=lw, color="k"))
    ax.add_patch(Polygon([[-0.07, R_HEAD - 0.005], [0, R_HEAD + 0.08], [0.07, R_HEAD - 0.005]],
                         closed=False, fill=False, lw=lw, color="k"))
    for sx in (-1, 1):
        ax.add_patch(Ellipse((sx * (R_HEAD + 0.03), 0), 0.06, 0.2, fill=False, lw=lw, color="k"))
    ax.set_xlim(-0.66, 0.66); ax.set_ylim(-0.62, 0.70)
    ax.set_aspect("equal"); ax.set_axis_off()

def eletrodos(ax, cor="0.25"):
    for nome, (x, y) in EL.items():
        ax.plot(x, y, "o", ms=1.6, color=cor)
        if y < -0.4:
            ax.text(x, y + 0.04, nome, fontsize=4.2, ha="center", va="bottom", color=cor)
        else:
            ax.text(x, y - 0.045, nome, fontsize=4.2, ha="center", va="top", color=cor)

COR_CLASSE = {C: ("#dcf1dc", "#1b6e1b", "CÉREBRO"), A: ("#f8d7d5", "#a8231b", "ARTEFATO")}

def quadro(fig, pos, padrao, colorido):
    titulo, classe, fontes, linhas = padrao
    x0, y0, w, h = pos
    # moldura
    fig.add_artist(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.006",
                                  transform=fig.transFigure, fill=False, lw=0.8, ec="0.55"))
    # título + caixinha da classe
    fig.text(x0 + 0.008, y0 + h - 0.02, titulo, fontsize=8.2, fontweight="bold", va="center")
    if classe:
        fundo, cor, nome = COR_CLASSE[classe]
        bx, by, bw, bh = x0 + w - 0.062, y0 + h - 0.031, 0.056, 0.022
        fig.add_artist(Rectangle((bx, by), bw, bh, transform=fig.transFigure,
                                 fc=fundo if colorido else "white", ec=cor, lw=0.9))
        fig.text(bx + bw / 2, by + bh / 2, nome, fontsize=5.6, ha="center", va="center",
                 color=cor, fontweight="bold")
    # cabeça
    ax = fig.add_axes([x0 + 0.01, y0 + 0.075, w - 0.02, h - 0.11])
    cabeca(ax)
    if fontes:
        X, Y, Z = campo(fontes)
        vmax = np.abs(Z).max()
        if colorido:
            ax.imshow(Z, extent=(-R_HEAD, R_HEAD, -R_HEAD, R_HEAD), origin="lower",
                      cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="bilinear")
        else:
            for nivel in (0.5, 0.15):
                ls = "--" if nivel == 0.5 else ":"
                if Z.max() > nivel * vmax:
                    ax.contour(X, Y, Z, levels=[nivel * vmax], colors="#c0392b", linestyles=ls, linewidths=0.8)
                if Z.min() < -nivel * vmax:
                    ax.contour(X, Y, Z, levels=[-nivel * vmax], colors="#2459a8", linestyles=ls, linewidths=0.8)
            for x, y, s, a in fontes:
                rr = np.hypot(x, y)
                xx, yy = (x * 0.42 / rr, y * 0.42 / rr) if rr > 0.42 else (x, y)
                ax.text(xx, yy, "+" if a > 0 else "−", fontsize=11, ha="center", va="center",
                        color="#c0392b" if a > 0 else "#2459a8", fontweight="bold")
    eletrodos(ax)
    # texto
    for i, l in enumerate(linhas):
        fig.text(x0 + 0.008, y0 + 0.062 - i * 0.0145, l, fontsize=5.9, va="center",
                 color="0.15" if i < 2 else "0.35")
    if classe is None:
        for i in range(4):
            fig.add_artist(plt.Line2D([x0 + 0.008, x0 + w - 0.008], [y0 + 0.062 - i * 0.0145 - 0.006] * 2,
                                      transform=fig.transFigure, lw=0.4, color="0.7"))

def pagina(colorido):
    fig = plt.figure(figsize=(11.69, 8.27))
    titulo = ("Topografias de ICs — referência colorida (esquemática)" if colorido
              else "Topografias de ICs — gabarito para colorir")
    fig.text(0.02, 0.965, titulo, fontsize=15, fontweight="bold", va="center")
    if colorido:
        leg = ("Vermelho e azul = polos opostos (o sinal de uma IC é arbitrário: vale o padrão, não a cor). "
               "Quadrinho do título: verde = cérebro, vermelho = artefato.")
    else:
        leg = ("Pinte de VERMELHO as regiões com +, de AZUL as com −: forte dentro do tracejado (– – 50% do pico), "
               "clareando até o pontilhado (···) e quase branco fora. Quadrinho do título: verde = cérebro, vermelho = artefato.")
    fig.text(0.02, 0.93, leg, fontsize=7.6, va="center", color="0.25")
    ncol, nrow = 5, 3
    left, right, top, bottom, gx, gy = 0.02, 0.98, 0.905, 0.045, 0.008, 0.012
    w = (right - left - gx * (ncol - 1)) / ncol
    h = (top - bottom - gy * (nrow - 1)) / nrow
    for k, p in enumerate(PADROES):
        r, c = divmod(k, ncol)
        quadro(fig, (left + c * (w + gx), top - (r + 1) * h - r * gy, w, h), p, colorido)
    fig.text(0.02, 0.028, "Linha 1: ICs cerebrais típicas · Linha 2: olhos, coração, canal ruim e o caso epileptiforme · "
             "Linha 3: músculo. Nariz para cima; sistema 10–20 com 19 canais.", fontsize=6.4, color="0.4", va="center")
    fig.text(0.02, 0.014, "Padrões idealizados para estudo, baseados em Chaumon, Bishop & Busch (2015), J Neurosci Methods 250:47–63, "
             "e na convenção do EPIC (Lopes et al., 2022). Não são ICs reais.", fontsize=6.4, color="0.4", va="center")
    return fig

import sys
out = sys.argv[1] if len(sys.argv) > 1 else "gabarito_topografias_colorir.pdf"
with PdfPages(out) as pdf:
    for col in (False, True):
        f = pagina(col); pdf.savefig(f); plt.close(f)
print(out)
