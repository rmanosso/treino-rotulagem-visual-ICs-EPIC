import nbformat as nbf
import sys

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# EPIC — cards de estudo das ICs (resposta visível)

Etapa de **estudo**, anterior aos testes às cegas do notebook `EPIC_rotulagem_cega.ipynb`.
Cada card mostra **um segmento** do conjunto de teste com **todas as suas ICs** (~18), e o fundo de cada IC traz o gabarito dos especialistas:

- **verde** = cérebro (`Not Artifact`)
- **vermelho** = artefato (`Artifact`)

O EPIC só registra essa decisão binária: não há tipo de artefato no gabarito.

Cada IC do card mostra a topografia, a PSD e a série temporal (dois formatos, ver seção 4). As ICs vêm ordenadas pela amplitude relativa, da maior para a menor, como o EEGLAB faz com a variância.

**Fluxo**
1. Configuração e índice
2. Funções de leitura e desenho
3. Card de um segmento no notebook
4. Comparação dos dois formatos de card
5. Geração de um lote em PDF (A4 paisagem: uma página de legenda + um card por página)

Cada lote é registrado em `cards_lotes.csv` (lote, data, segmentos, arquivo). Lotes novos não repetem segmentos já usados.
""")

md("## 1. Configuração")
code(r'''
import os, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle, Polygon, Ellipse
from matplotlib.backends.backend_pdf import PdfPages

# --- Ajuste aqui -------------------------------------------------------------
ROOT = Path(os.environ.get("EPIC_ROOT", r"C:\Datasets\EPIC\Test Dataset"))
RESULTS_DIR = Path(os.environ.get("EPIC_RESULTS", "resultados_rotulagem"))

N_SEGMENTOS = 10      # segmentos por lote
MIN_ARTEFATOS = 2     # só sorteia segmentos com pelo menos esse número de artefatos
SEED = None           # None = sorteio novo a cada lote; um número = lote reprodutível
LAYOUT = "completo"   # "completo" (envelope + pico) ou "pico" (só a janela do pico)
JANELA_PICO_S = 3     # duração da janela em torno do maior pico (s)
# -----------------------------------------------------------------------------

FS = 256
CARDS_DIR = RESULTS_DIR / "cards"
LOTES_CSV = RESULTS_DIR / "cards_lotes.csv"
INDEX_CSV = RESULTS_DIR / "indice_teste.csv"   # o mesmo índice do notebook de rotulagem
CARDS_DIR.mkdir(parents=True, exist_ok=True)
assert ROOT.exists(), f"Pasta não encontrada: {ROOT}"
print("ROOT:", ROOT)
print("Cards em:", CARDS_DIR.resolve())
''')

code(r'''
PASTAS = {"Not Artifact": "cerebro", "Artifact": "ruido"}
PAT = re.compile(r"segment_(\d+)_component_(\d+)_psd\.txt$")

def construir_indice(root=ROOT):
    linhas = []
    for pasta, rotulo in PASTAS.items():
        d = root / pasta
        if not d.exists():
            continue
        with os.scandir(d) as it:
            for e in it:
                m = PAT.match(e.name)
                if m:
                    linhas.append((int(m[1]), int(m[2]), rotulo, pasta))
    df = pd.DataFrame(linhas, columns=["segmento", "componente", "gabarito", "pasta"])
    return df.sort_values(["segmento", "componente"]).reset_index(drop=True)

if INDEX_CSV.exists():
    idx = pd.read_csv(INDEX_CSV)
else:
    idx = construir_indice()
    idx.to_csv(INDEX_CSV, index=False)

resumo_seg = idx.groupby("segmento").gabarito.agg(n_ics="size", n_artefatos=lambda s: int((s == "ruido").sum()))
print(f"{len(idx)} ICs em {len(resumo_seg)} segmentos")
print("Artefatos por segmento:", resumo_seg.n_artefatos.describe()[["min", "50%", "max"]].to_dict())
print(f"Segmentos com pelo menos {MIN_ARTEFATOS} artefatos: {(resumo_seg.n_artefatos >= MIN_ARTEFATOS).sum()}")
''')

md("## 2. Leitura e desenho")
code(r'''
COR_FUNDO = {"cerebro": "#dcf1dc", "ruido": "#f8d7d5"}
COR_TEXTO = {"cerebro": "#1b6e1b", "ruido": "#a8231b"}
NOME = {"cerebro": "CÉREBRO", "ruido": "ARTEFATO"}

def ler_vetor(p):
    return np.fromfile(p, sep=" ")

def _arq(r, tipo):
    return ROOT / r["pasta"] / f"segment_{int(r['segmento'])}_component_{int(r['componente'])}_{tipo}.txt"

def carregar_segmento(seg):
    """Todas as ICs de um segmento, ordenadas pela amplitude relativa (maior primeiro)."""
    ics = []
    for _, r in idx[idx.segmento == seg].sort_values("componente").iterrows():
        topo = ler_vetor(_arq(r, "topoplot")).reshape(67, 67)
        fundo = topo[0, 0]
        ics.append(dict(componente=int(r.componente), gabarito=r.gabarito,
                        psd=ler_vetor(_arq(r, "psd")),
                        ts=np.trim_zeros(ler_vetor(_arq(r, "timeseries"))),
                        topo=topo, fundo=fundo, mascara=np.isclose(topo, fundo)))
    sds = np.array([np.std(d["ts"]) for d in ics])
    for d, s in zip(ics, sds):
        d["amp"] = s / np.median(sds)
    ics.sort(key=lambda d: -d["amp"])
    return ics

def _cabeca(ax, mascara, lw=1.0):
    ys, xs = np.where(~mascara)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    r = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 0.5
    ax.add_patch(Circle((cx, cy), r, fill=False, lw=lw, color="k"))
    ax.add_patch(Polygon([[cx - r*0.12, cy - r*0.99], [cx, cy - r*1.12], [cx + r*0.12, cy - r*0.99]],
                         closed=False, fill=False, lw=lw, color="k"))
    for sx in (-1, 1):
        ax.add_patch(Ellipse((cx + sx*r*1.04, cy), r*0.1, r*0.3, fill=False, lw=lw, color="k"))
    ax.set_xlim(cx - r*1.2, cx + r*1.2); ax.set_ylim(cy + r*1.2, cy - r*1.25)

def _topo(ax, d):
    m = np.ma.array(d["topo"], mask=d["mascara"])
    vc = d["fundo"]
    norm = TwoSlopeNorm(vcenter=vc, vmin=min(m.min(), vc - 1e-6), vmax=max(m.max(), vc + 1e-6))
    ax.imshow(m, cmap="RdBu_r", norm=norm, interpolation="bilinear")
    _cabeca(ax, d["mascara"])
    ax.set_axis_off()

def _psd(ax, d):
    ax.axvspan(8, 13, color="#e3efe3", zorder=0)
    ax.plot(np.arange(1, len(d["psd"]) + 1), d["psd"], color="k", lw=0.7)
    ax.set_xlim(1, 90); ax.set_ylim(-0.03, 1.08)
    ax.set_xticks([1, 10, 30, 60, 90]); ax.set_yticks([])
    ax.tick_params(labelsize=5, length=2, pad=1)

def _envelope(ax, d, nbins=300):
    ts = d["ts"]
    n = len(ts) // nbins * nbins
    if n >= nbins:
        b = ts[:n].reshape(nbins, -1)
        ax.fill_between(np.arange(nbins), b.min(1), b.max(1), color="0.3", lw=0)
        ax.set_xlim(0, nbins - 1)
    else:
        ax.plot(ts, color="0.3", lw=0.5)
    ax.set_xticks([]); ax.set_yticks([])

def _pico(ax, d, janela_s):
    ts, w = d["ts"], int(janela_s * FS)
    p = int(np.argmax(np.abs(ts)))
    a = int(np.clip(p - w // 2, 0, max(0, len(ts) - w)))
    seg = ts[a:a + w]
    ax.plot(np.arange(len(seg)) / FS, seg, color="#1f4e9c", lw=0.5)
    ax.set_xlim(0, janela_s); ax.set_xticks([]); ax.set_yticks([])

# (bloco, fração da altura útil, espaço livre abaixo do bloco), de cima para baixo
LAYOUTS = {
    "completo": [("titulo", 0.09, 0.0), ("topo", 0.35, 0.01), ("psd", 0.20, 0.06),
                 ("envelope", 0.09, 0.02), ("pico", 0.18, 0.0)],
    "pico":     [("titulo", 0.09, 0.0), ("topo", 0.39, 0.01), ("psd", 0.23, 0.06),
                 ("pico", 0.22, 0.0)],
}
ROTULO_BLOCO = {"psd": "PSD 1–90 Hz", "envelope": "série inteira", "pico": "pico ({} s)"}

def desenhar_tile(fig, bbox, d, layout, janela_s):
    """Um IC dentro do retângulo bbox (coordenadas da figura)."""
    x0, y0, w, h = bbox.x0, bbox.y0, bbox.width, bbox.height
    bg = fig.add_axes([x0, y0, w, h])
    bg.set_facecolor(COR_FUNDO[d["gabarito"]]); bg.set_xticks([]); bg.set_yticks([])
    for s in bg.spines.values():
        s.set_edgecolor(COR_TEXTO[d["gabarito"]]); s.set_linewidth(1.0)
    mx, my = 0.06 * w, 0.03 * h
    usable = h - 2 * my
    y = y0 + h - my
    for nome, frac, gap in LAYOUTS[layout]:
        hh = frac * usable
        y -= hh
        if nome == "titulo":
            bg.text(0.5, (y + hh / 2 - y0) / h,
                    f"IC {d['componente']} · {d['amp']:.1f}×   {NOME[d['gabarito']]}",
                    transform=bg.transAxes, ha="center", va="center", fontsize=6.5,
                    fontweight="bold", color=COR_TEXTO[d["gabarito"]])
        else:
            ax = fig.add_axes([x0 + mx, y, w - 2 * mx, hh])
            if nome == "topo":
                _topo(ax, d)
            else:
                ax.set_facecolor("white")
                {"psd": lambda: _psd(ax, d), "envelope": lambda: _envelope(ax, d),
                 "pico": lambda: _pico(ax, d, janela_s)}[nome]()
                xr = 0.985 if nome == "psd" else 0.015
                ax.text(xr, 0.95, ROTULO_BLOCO[nome].format(janela_s), transform=ax.transAxes,
                        ha="right" if nome == "psd" else "left", va="top", fontsize=4.6, color="0.3",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.4))
        y -= gap * usable

def desenhar_card(seg, ics=None, layout=LAYOUT, janela_s=JANELA_PICO_S, ncol=6):
    """Card A4 paisagem com todas as ICs do segmento."""
    ics = ics if ics is not None else carregar_segmento(seg)
    n = len(ics)
    nrow = int(np.ceil(n / ncol))
    dur = max(len(d["ts"]) for d in ics) / FS
    k = sum(d["gabarito"] == "ruido" for d in ics)
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.015, 0.975, f"Segmento {seg}", fontsize=15, fontweight="bold", va="center")
    fig.text(0.16, 0.975, f"{dur / 60:.1f} min  ·  {n} ICs  ·  {k} artefatos  ·  {n - k} cerebrais",
             fontsize=10.5, va="center")
    fig.text(0.985, 0.975, "EPIC test set · fundo = gabarito dos especialistas", fontsize=7.5,
             va="center", ha="right", color="0.4")
    gs = fig.add_gridspec(nrow, ncol, left=0.015, right=0.985, top=0.95, bottom=0.015, wspace=0.06, hspace=0.06)
    for i, d in enumerate(ics):
        desenhar_tile(fig, gs[i // ncol, i % ncol].get_position(fig), d, layout, janela_s)
    return fig

def pagina_legenda(layout=LAYOUT, janela_s=JANELA_PICO_S):
    """Primeira página do PDF: como ler os cards e lembrete dos critérios."""
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.93, "Como ler os cards", fontsize=18, fontweight="bold")
    linhas = [
        "Cada página é um segmento de EEG do conjunto de teste do EPIC, já decomposto por ICA. Cada quadro é uma IC.",
        "Fundo verde = CÉREBRO; fundo vermelho = ARTEFATO (decisão binária dos especialistas, com consenso).",
        "Título do quadro: número da IC no segmento · amplitude relativa à mediana do segmento.",
        "As ICs estão ordenadas da maior para a menor amplitude.",
        "",
        "Em cada quadro, de cima para baixo:",
        "  • topografia — como a IC se projeta nos 19 eletrodos (nariz para cima; o sinal da cor é arbitrário)",
        "  • PSD 1–90 Hz — forma do espectro da IC no segmento inteiro (faixa verde = alfa 8–13 Hz; vale em 50 Hz = filtro notch)",
    ]
    if layout == "completo":
        linhas.append("  • série inteira — envelope da ativação da IC ao longo do segmento (eventos raros × ruído contínuo)")
    linhas.append(f"  • pico ({janela_s} s) — trecho em torno do maior valor da série (forma do evento: piscada, pop, rajada)")
    for i, l in enumerate(linhas):
        fig.text(0.05, 0.86 - i * 0.035, l, fontsize=10.5)
    tab = [
        ("Classe", "Topografia", "PSD", "Série temporal"),
        ("Cérebro", "dipolar e suave", "1/f, pico α ou β", "oscilação contínua"),
        ("Piscada", "frontal bilateral (Fp1/Fp2)", "abaixo de 5 Hz, sem α", "deflexões de 200–400 ms, esporádicas"),
        ("Sacada", "frontal, polos opostos (F7 × F8)", "baixa frequência", "degraus"),
        ("Músculo", "focal, periférica ou temporal", "plana ou subindo > 20 Hz", "rajadas de alta frequência"),
        ("Coração", "gradiente amplo, diagonal", "≈1 Hz e harmônicos", "QRS regulares"),
        ("Canal / pop", "um único eletrodo", "variável", "saltos e degraus"),
    ]
    y0 = 0.86 - len(linhas) * 0.035 - 0.05
    fig.text(0.05, y0, "Lembrete de critérios", fontsize=13, fontweight="bold")
    xs = [0.05, 0.18, 0.43, 0.63]
    for j, row in enumerate(tab):
        for x, cel in zip(xs, row):
            fig.text(x, y0 - 0.045 - j * 0.04, cel, fontsize=10, fontweight="bold" if j == 0 else "normal")
    fig.text(0.05, 0.05, "Convenção do EPIC: ICs mistas (cérebro + ruído) foram rotuladas como cérebro. "
             "Cuidado com pontas focais temporais (possível atividade epileptiforme) e atividade lenta difusa (sono).",
             fontsize=9, color="0.3")
    return fig
''')

md("## 3. Card de um segmento\nUse para olhar um segmento específico pelo número (rastreabilidade).")
code(r'''
SEGMENTO = 0
fig = desenhar_card(SEGMENTO)
plt.show()
''')

md(r"""
## 4. Comparação dos dois formatos

- **completo**: topografia, PSD, envelope da série inteira e janela do pico. O envelope mostra se o evento é raro (piscada, pop) ou contínuo (músculo).
- **pico**: topografia, PSD e janela do pico, maior. Card mais limpo, mas sem a visão da série inteira.

Depois de escolher, ajuste `LAYOUT` na configuração.
""")
code(r'''
ics_exemplo = carregar_segmento(SEGMENTO)
for lay in ("completo", "pico"):
    fig = desenhar_card(SEGMENTO, ics_exemplo, layout=lay)
    fig.text(0.62, 0.975, f"formato: {lay}", fontsize=10, va="center", color="#1f4e9c", fontweight="bold")
    plt.show()
''')

md(r"""
## 5. Gerar um lote em PDF
Sorteia `N_SEGMENTOS` segmentos ainda não usados (com pelo menos `MIN_ARTEFATOS` artefatos) e grava um PDF A4 paisagem:
página 1 = legenda; depois, um card por página, em ordem crescente de segmento.
Para gerar um lote com segmentos escolhidos, preencha `SEGMENTOS_FIXOS`.
""")
code(r'''
SEGMENTOS_FIXOS = None   # ex.: [0, 12, 345] para escolher os segmentos; None = sorteio

def lotes_anteriores():
    return pd.read_csv(LOTES_CSV) if LOTES_CSV.exists() else pd.DataFrame(columns=["lote", "segmento"])

def sortear_segmentos(n=N_SEGMENTOS, min_art=MIN_ARTEFATOS, seed=SEED):
    usados = set(lotes_anteriores().segmento.astype(int))
    elegiveis = resumo_seg[(resumo_seg.n_artefatos >= min_art) & (~resumo_seg.index.isin(usados))].index
    if len(elegiveis) == 0:
        raise RuntimeError("Não há segmentos novos que atendam ao critério.")
    rng = np.random.default_rng(seed)
    return sorted(int(s) for s in rng.choice(elegiveis, size=min(n, len(elegiveis)), replace=False))

def gerar_lote(segmentos=None, layout=LAYOUT, janela_s=JANELA_PICO_S):
    ant = lotes_anteriores()
    lote = int(ant.lote.max()) + 1 if len(ant) else 1
    segmentos = list(segmentos) if segmentos is not None else sortear_segmentos()
    data = pd.Timestamp.now().strftime("%Y-%m-%d")
    arquivo = CARDS_DIR / f"cards_lote{lote:02d}_{data}.pdf"
    linhas = []
    with PdfPages(arquivo) as pdf:
        fig = pagina_legenda(layout, janela_s); pdf.savefig(fig); plt.close(fig)
        for s in segmentos:
            ics = carregar_segmento(s)
            fig = desenhar_card(s, ics, layout, janela_s); pdf.savefig(fig); plt.close(fig)
            linhas.append(dict(lote=lote, data=data, segmento=s, n_ics=len(ics),
                               n_artefatos=sum(d["gabarito"] == "ruido" for d in ics),
                               layout=layout, arquivo=arquivo.name))
            print(f"  segmento {s}: {len(ics)} ICs")
        info = pdf.infodict()
        info["Title"] = f"EPIC — cards de estudo, lote {lote}"
        info["Keywords"] = "segmentos: " + ", ".join(map(str, segmentos))
    pd.DataFrame(linhas).to_csv(LOTES_CSV, mode="a", header=not LOTES_CSV.exists(), index=False)
    print(f"Lote {lote}: {len(segmentos)} cards em {arquivo}")
    return arquivo

arquivo_lote = gerar_lote(SEGMENTOS_FIXOS)
''')

md("### Lotes já gerados")
code(r'''
lt = lotes_anteriores()
if len(lt):
    display(lt.groupby(["lote", "data", "arquivo", "layout"]).agg(
        segmentos=("segmento", lambda s: ", ".join(map(str, s))),
        artefatos=("n_artefatos", "sum"), ics=("n_ics", "sum")))
else:
    print("Nenhum lote gerado ainda.")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = sys.argv[1] if len(sys.argv) > 1 else "EPIC_cards_estudo_gerado.ipynb"
nbf.write(nb, out)
print("ok", out)
