"""Append section 8 (analysis by segment) to the Portuguese notebook.
Usage: python add_segment_section.py <notebook.ipynb>
Idempotent: removes previously added cells (tagged 'secao-segmento') before appending."""
import sys
import nbformat as nbf

path = sys.argv[1]
nb = nbf.read(path, 4)
TAG = "secao-segmento"
nb.cells = [c for c in nb.cells if TAG not in c.get("metadata", {}).get("tags", [])]

def md(s):
    c = nbf.v4.new_markdown_cell(s.strip("\n")); c.metadata["tags"] = [TAG]; nb.cells.append(c)
def code(s):
    c = nbf.v4.new_code_cell(s.strip("\n")); c.metadata["tags"] = [TAG]; nb.cells.append(c)

md(r"""
## 8. Análise por segmento (fluxo real)

As seções anteriores sorteiam ICs avulsas, de segmentos diferentes. No fluxo real, o especialista recebe **todas as ICs de um mesmo registro** e decide uma por uma, comparando-as entre si:

```
EEG do segmento (19 canais)  →  ICA  →  ~18 ICs  →  decisão humana em cada uma  →  EEG reconstruído sem os artefatos
```

O EPIC já fez as duas primeiras etapas: o que temos são as ~18 ICs de cada segmento (série, PSD e topografia de cada uma). Esta seção reproduz a terceira:

1. um segmento é escolhido (ou sorteado entre os que você ainda não analisou);
2. aparece a grade com a topografia e a PSD de todas as ICs dele, e a amplitude de cada uma relativa à mediana do segmento;
3. você pode abrir qualquer IC em detalhe (a mesma figura das seções anteriores);
4. marca **C** (cérebro) ou **A** (artefato) em todas e clica em *Finalizar*;
5. só então aparecem os rótulos dos especialistas: a grade é redesenhada com acertos em verde e erros em vermelho.

As respostas ficam em `respostas_segmentos.csv`, separadas das respostas do modo avulso.

Observação: no EEGLAB as ICs costumam vir ordenadas pela variância que explicam. Aqui a ordem é a numeração dos arquivos do EPIC; use a amplitude relativa no título de cada IC para comparar.
""")

code(r'''
import ipywidgets as W
from IPython.display import display, clear_output
from matplotlib.colors import TwoSlopeNorm

SEGMENTO = None   # número do segmento (ex.: 0), ou None para sortear um ainda não analisado
RESP_SEG_CSV = RESULTS_DIR / "respostas_segmentos.csv"
NOME = {"cerebro": "cérebro", "ruido": "artefato"}

def segmentos_feitos():
    if RESP_SEG_CSV.exists():
        return set(pd.read_csv(RESP_SEG_CSV)["segmento"].astype(int))
    return set()

def escolher_segmento(seg=None):
    if seg is not None:
        return int(seg)
    livres = sorted(set(idx.segmento.astype(int)) - segmentos_feitos())
    if not livres:
        raise RuntimeError("Todos os segmentos já foram analisados.")
    return int(np.random.default_rng().choice(livres))

def plotar_grade(seg, dados, amp, revelar=None, ncol=6):
    """Topografia + PSD em miniatura de todas as ICs do segmento.
    revelar = {componente: (resposta, gabarito)} para colorir acertos e erros."""
    comps = sorted(dados)
    nrow = int(np.ceil(len(comps) / ncol))
    altura = 2.9 * nrow + 0.7
    fig = plt.figure(figsize=(2.3 * ncol, altura))
    gs = fig.add_gridspec(nrow * 2, ncol, height_ratios=[1.6, 1] * nrow, hspace=0.45, wspace=0.25,
                          top=1 - 0.95 / altura, bottom=0.25 / altura, left=0.02, right=0.98)
    for k, c in enumerate(comps):
        d = dados[c]
        r, col = divmod(k, ncol)
        ax = fig.add_subplot(gs[2 * r, col])
        m = np.ma.array(d["topo"], mask=d["mascara"])
        vc = d["fundo"]
        norm = TwoSlopeNorm(vcenter=vc, vmin=min(m.min(), vc - 1e-6), vmax=max(m.max(), vc + 1e-6))
        ax.imshow(m, cmap="RdBu_r", norm=norm, interpolation="bilinear")
        _cabeca(ax, d["mascara"])
        ax.set_axis_off()
        titulo, cor = f"IC {c} · {amp[c]:.1f}×", "k"
        if revelar is not None:
            resp, gab = revelar[c]
            ok = resp == gab
            cor = "green" if ok else "crimson"
            titulo += f"\nespecialistas: {NOME[gab]}" + ("" if ok else f"\n(você: {NOME[resp]})")
        ax.set_title(titulo, fontsize=8.5, color=cor)
        ax2 = fig.add_subplot(gs[2 * r + 1, col])
        ax2.axvspan(8, 13, color="#e6f0e6", zorder=0)
        ax2.plot(np.arange(1, len(d["psd"]) + 1), d["psd"], color=cor if revelar else "k", lw=0.9)
        ax2.set_xlim(1, 90); ax2.set_ylim(-0.02, 1.05)
        ax2.set_xticks([1, 10, 30, 60, 90]); ax2.set_yticks([]); ax2.tick_params(labelsize=7)
    fig.suptitle(f"Segmento {seg}: {len(comps)} ICs (topografia e PSD; faixa verde = alfa 8–13 Hz)", fontsize=12, y=1 - 0.2 / altura)
    plt.show()
''')

code(r'''
class SessaoSegmento:
    def __init__(self, seg=None):
        self.seg = escolher_segmento(seg)
        self.linhas = idx[idx.segmento == self.seg].sort_values("componente")
        self.dados = {int(r.componente): carregar_ic(r) for _, r in self.linhas.iterrows()}
        sds = {c: np.std(d["ts"]) for c, d in self.dados.items()}
        med = np.median(list(sds.values()))
        self.amp = {c: sds[c] / med for c in sds}
        self.t0 = time.time()

        self.out_grade, self.out_det, self.out_res = W.Output(), W.Output(), W.Output()
        self.escolhas = {
            c: W.ToggleButtons(options=[("C", "cerebro"), ("A", "ruido")], value=None,
                               description=f"IC {c}",
                               style={"button_width": "36px", "description_width": "42px"})
            for c in self.dados}
        grade_botoes = W.GridBox(list(self.escolhas.values()),
                                 layout=W.Layout(grid_template_columns="repeat(6, 150px)"))
        self.sel_det = W.Dropdown(options=[(f"IC {c}", c) for c in self.dados], description="Detalhar:")
        b_det = W.Button(description="Mostrar IC")
        b_det.on_click(lambda _: self.detalhar())
        self.b_fim = W.Button(description="Finalizar e comparar", button_style="primary",
                              layout=W.Layout(width="220px", height="40px"))
        self.b_fim.on_click(lambda _: self.finalizar())
        self.ui = W.VBox([
            W.HTML(f"<h3>Segmento {self.seg} · {len(self.dados)} ICs</h3>"
                   "<p>Marque <b>C</b> (cérebro) ou <b>A</b> (artefato) em todas. Abra em detalhe as que precisar.</p>"),
            self.out_grade, grade_botoes, W.HBox([self.sel_det, b_det]), self.out_det,
            self.b_fim, self.out_res])

    def mostrar(self):
        display(self.ui)
        with self.out_grade:
            clear_output(wait=True)
            plotar_grade(self.seg, self.dados, self.amp)

    def detalhar(self):
        c = self.sel_det.value
        row = self.linhas[self.linhas.componente == c].iloc[0]
        with self.out_det:
            clear_output(wait=True)
            plotar_ic(row, d=self.dados[c], titulo=f"Segmento {self.seg} · IC {c} (às cegas)")

    def finalizar(self):
        faltam = [c for c, w in self.escolhas.items() if w.value is None]
        if faltam:
            with self.out_res:
                clear_output()
                print("Faltam marcar:", ", ".join(f"IC {c}" for c in faltam))
            return
        tempo = round(time.time() - self.t0, 1)
        linhas, revelar = [], {}
        for _, r in self.linhas.iterrows():
            c = int(r.componente)
            resp = self.escolhas[c].value
            revelar[c] = (resp, r.gabarito)
            linhas.append(dict(timestamp=pd.Timestamp.now().isoformat(timespec="seconds"),
                               segmento=self.seg, componente=c, resposta=resp, gabarito=r.gabarito,
                               acerto=int(resp == r.gabarito), amp_relativa=round(self.amp[c], 2),
                               tempo_segmento_s=tempo))
        df = pd.DataFrame(linhas)
        df.to_csv(RESP_SEG_CSV, mode="a", header=not RESP_SEG_CSV.exists(), index=False)
        for w in self.escolhas.values():
            w.disabled = True
        self.b_fim.disabled = True

        art = df[df.gabarito == "ruido"]; cer = df[df.gabarito == "cerebro"]
        with self.out_grade:
            clear_output(wait=True)
            plotar_grade(self.seg, self.dados, self.amp, revelar=revelar)
        with self.out_res:
            clear_output()
            print(f"Acertos: {df.acerto.sum()}/{len(df)} ICs em {tempo:.0f} s")
            print(f"Artefatos encontrados: {(art.resposta == 'ruido').sum()}/{len(art)} | "
                  f"ICs cerebrais mantidas: {(cer.resposta == 'cerebro').sum()}/{len(cer)}")
            erros = df[df.acerto == 0]
            if len(erros):
                print("\nErros (abra em 'Detalhar' para rever com o gabarito em mente):")
                display(erros[["componente", "resposta", "gabarito", "amp_relativa"]]
                        .replace(NOME).set_index("componente"))

sessao_seg = SessaoSegmento(SEGMENTO)
sessao_seg.mostrar()
''')

md("### Desempenho no modo por segmento\nMesma convenção: artefato = classe positiva.")
code(r'''
if not RESP_SEG_CSV.exists():
    print("Nenhum segmento analisado ainda.")
else:
    rs = pd.read_csv(RESP_SEG_CSV)
    y = (rs.gabarito == "ruido"); p = (rs.resposta == "ruido")
    vp, fn = int((y & p).sum()), int((y & ~p).sum())
    vn, fp = int((~y & ~p).sum()), int((~y & p).sum())
    display(pd.DataFrame([[vn, fp], [fn, vp]], index=["gabarito: cérebro", "gabarito: artefato"],
                         columns=["você: cérebro", "você: artefato"]))
    print(f"{rs.segmento.nunique()} segmentos · {len(rs)} ICs | acurácia = {(vp + vn) / len(rs):.3f} | "
          f"sensibilidade = {vp / max(vp + fn, 1):.3f} | especificidade = {vn / max(vn + fp, 1):.3f}")
    display(rs.groupby("segmento").agg(ICs=("acerto", "size"), acertos=("acerto", "sum"),
                                       tempo_s=("tempo_segmento_s", "first")))
''')

nbf.write(nb, path)
print("ok:", path, len(nb.cells), "células")
