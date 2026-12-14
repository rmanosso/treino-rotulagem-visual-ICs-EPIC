# Treino de rotulagem visual de ICs (EPIC)

Notebook para treinar a classificação visual **cérebro × artefato** de componentes independentes (ICs) de EEG, às cegas.
O gabarito são os rótulos de especialistas do conjunto de teste do EPIC (Lopes et al., 2022).

## Instalação

```powershell
python -m venv .venv            # ou: uv venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt # ou: uv pip install -r requirements.txt
```

No VS Code, abra `EPIC_rotulagem_cega.ipynb` e escolha o kernel do `.venv`.

## Dados

Os dados **não fazem parte deste repositório**. Baixe o EPIC na fonte original (Lopes et al., 2022) <(https://zenodo.org/records/6620655?preview_file=undefined)>.
O notebook usa a pasta `Test Dataset`, que deve conter:

```
Test Dataset/
├── Artifact/
├── Not Artifact/
└── ICA Weights/
```

Indique onde essa pasta está de uma destas formas. O notebook tenta nesta ordem:

1. **Variável de ambiente** `EPIC_ROOT`, por exemplo `$env:EPIC_ROOT = "D:\EPIC\Test Dataset"` antes de abrir o VS Code;
2. **Arquivo `config.json`**: copie `config.exemplo.json` para `config.json` e edite `epic_root` (pasta dos dados) e, se quiser, `results_dir` (onde salvar resultados; sem ela, usa `resultados_rotulagem/`). Esse arquivo é local e fica fora do Git;
3. **Pasta padrão**: coloque os dados em `dados/Test Dataset/` dentro do projeto (também fora do Git).

Na primeira execução o notebook varre os arquivos (≈49 mil) e gera `indice_teste.csv` na pasta de resultados.
As respostas e os cards ficam na pasta de resultados (`results_dir` do `config.json`, ou `resultados_rotulagem/`, que não é versionada).

## Referência

Lopes, F. et al. (2022). EPIC: annotated epileptic EEG independent components for artifact reduction. *Scientific Data*. <!-- TODO: conferir referência completa -->
