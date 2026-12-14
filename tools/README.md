# tools

Scripts que geraram partes deste projeto. Ficam aqui para registro e reprodução.

| Script | O que gera | Uso |
| --- | --- | --- |
| `gabarito_topografias.py` | folha A4 para colorir com 13 topografias esquemáticas + página colorida de referência | `python tools/gabarito_topografias.py [saida.pdf]` |
| `build_cards_nb.py` | a versão inicial do notebook `EPIC_cards_estudo.ipynb` | `python tools/build_cards_nb.py [saida.ipynb]` |
| `add_segment_section.py` | a seção 8 (análise por segmento) do `EPIC_rotulagem_cega.ipynb` | `python tools/add_segment_section.py EPIC_rotulagem_cega.ipynb` |

**Atenção:** os notebooks foram editados depois de gerados (por exemplo, a leitura do `config.json`).
Não rode `build_cards_nb.py` por cima do notebook atual: por padrão ele grava em `EPIC_cards_estudo_gerado.ipynb`.
O `add_segment_section.py` substitui só as células marcadas com a tag `secao-segmento`.
