"""
07_generate_report.py
Monta o relatorio interativo (HTML autonomo) com:
 - mapa do Brasil (GeoJSON) com toggle coropletico / pontos
 - graficos de distribuicao, importancia de atributos e serie temporal
 - comparacao Random Forest x MLP-sklearn x MLP-Keras
 - experimento de hiperparametros do MLP (taxa de aprendizado / momentum / arquitetura)
 - curvas de treino/validacao do MLP-Keras (loss e acuracia por epoca)
Roda por ultimo, depois de 01, 02, 03, 05 e 06.
Saida: ../saida/relatorio_queimadas.html
"""
import json
from pathlib import Path

import pandas as pd
from shapely.geometry import box, shape
from shapely.ops import unary_union

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "saida"
DADOS = RAIZ / "data"

# ---------- carrega tudo que os scripts anteriores geraram ----------
geojson = json.loads((DADOS / "brasil_amazonia_legal.geojson").read_text(encoding="utf-8"))

df = pd.read_csv(SAIDA / "dataset_processado.csv", parse_dates=["data"])
pontos = df[["latitude", "longitude", "uf_original", "bioma_original", "label_risco_queimada",
             "n_focos", "area_queimada_ha", "data"]].copy()
pontos["data"] = pontos["data"].dt.strftime("%Y-%m-%d")
pontos.columns = ["lat", "lon", "uf", "bioma", "risco", "n_focos", "area_ha", "data"]

por_uf = pd.read_csv(SAIDA / "eda" / "estatisticas_por_uf.csv")
serie_mensal = pd.read_csv(SAIDA / "eda" / "serie_mensal.csv")
importancias = pd.read_csv(SAIDA / "importancia_atributos.csv").head(10)

# grade de densidade (celulas de 1.25 grau) para a view "mapa combinado" -
# agrega os focos por lat/lon em celulas, sem depender de plugin externo de heatmap
uniao_estados = unary_union([shape(f["geometry"]).buffer(0) for f in geojson["features"]])

CELULA = 0.6
grade = df.copy()
grade["lat_cel"] = (grade["latitude"] // CELULA) * CELULA
grade["lon_cel"] = (grade["longitude"] // CELULA) * CELULA
grade_agg = (
    grade.groupby(["lat_cel", "lon_cel"])
    .agg(n=("label_risco_queimada", "size"), risco_medio=("label_risco_queimada", "mean"))
    .reset_index()
)
grade_agg["lat_min"] = grade_agg["lat_cel"]
grade_agg["lat_max"] = grade_agg["lat_cel"] + CELULA
grade_agg["lon_min"] = grade_agg["lon_cel"]
grade_agg["lon_max"] = grade_agg["lon_cel"] + CELULA

# so mantem celulas que realmente cruzam o territorio dos 9 estados
# (evita quadrados "flutuando" fora do contorno do Brasil no mapa)
mascara = grade_agg.apply(
    lambda r: box(r["lon_min"], r["lat_min"], r["lon_max"], r["lat_max"]).intersects(uniao_estados),
    axis=1,
)
grade_agg = grade_agg[mascara]

grade_densidade = grade_agg[["lat_min", "lat_max", "lon_min", "lon_max", "n", "risco_medio"]].round(3).to_dict(orient="records")

metricas_rf = json.loads((SAIDA / "metricas_modelo.json").read_text(encoding="utf-8"))
metricas_rf["modelo"] = "Random Forest"

# detecta se estamos rodando em cima do dataset real (08/09/10) ou do
# sintetico (00) - usado para adaptar os textos do relatorio automaticamente
dado_real = bool((df["uso_solo_original"] == "Nao_classificado").all())

modelos = [metricas_rf]
experimento_mlp = None
historico_keras = None

caminho_mlp = SAIDA / "metricas_mlp.json"
if caminho_mlp.exists():
    modelos.append(json.loads(caminho_mlp.read_text(encoding="utf-8")))
    experimento_mlp = pd.read_csv(SAIDA / "experimento_mlp.csv").to_dict(orient="records")

caminho_keras = SAIDA / "metricas_mlp_keras.json"
if caminho_keras.exists():
    modelos.append(json.loads(caminho_keras.read_text(encoding="utf-8")))
    historico_keras = json.loads((SAIDA / "historico_treino_keras.json").read_text(encoding="utf-8"))

variantes_keras = None
caminho_variantes = SAIDA / "metricas_mlp_keras_variantes.json"
if caminho_variantes.exists():
    variantes_keras = json.loads(caminho_variantes.read_text(encoding="utf-8"))

# so mostra o aviso de "rotulo heuristico" quando o fallback de tercis foi
# realmente usado (nao quando o rotulo oficial do INPE esta disponivel)
rotulo_heuristico = False
caminho_rotulo_fonte = SAIDA / "rotulo_fonte.json"
if caminho_rotulo_fonte.exists():
    rotulo_heuristico = json.loads(caminho_rotulo_fonte.read_text(encoding="utf-8"))["fonte"] == "heuristica_tercis"

DADOS_JS = {
    "geojson": geojson,
    "pontos": pontos.to_dict(orient="records"),
    "por_uf": por_uf.to_dict(orient="records"),
    "serie_mensal": serie_mensal.to_dict(orient="records"),
    "modelos": modelos,
    "importancias": importancias.to_dict(orient="records"),
    "experimento_mlp": experimento_mlp,
    "historico_keras": historico_keras,
    "variantes_keras": variantes_keras,
    "grade_densidade": grade_densidade,
    "dado_real": dado_real,
    "rotulo_heuristico": rotulo_heuristico,
}

# ---------- HTML ----------
HTML = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Risco de Queimadas na Amaz\u00f4nia Legal &mdash; Relat\u00f3rio Interativo</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css"/>
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0E1811;
    --bg-panel:#1B2E22;
    --bg-panel-hover:#22392B;
    --line:#3A4F41;
    --line-soft:#263A2D;
    --text:#F3F0E7;
    --text-dim:#AEBCAE;
    --ember:#D4550F;
    --ember-soft:#7A3018;
    --ochre:#E0AC43;
    --teal:#4CA495;
    --baixo:#4F8F6B;
    --medio:#D3A03C;
    --alto:#C1440E;
    --m-rf:#4CA495;
    --m-mlp:#E0AC43;
    --m-keras:#D4550F;
  }
  *{box-sizing:border-box; margin:0; padding:0;}
  body{
    background:var(--bg);
    color:var(--text);
    font-family:'IBM Plex Sans', sans-serif;
    line-height:1.5;
  }
  ::selection{background:var(--ember); color:#fff;}
  a{color:var(--ochre);}

  header.hero{
    padding:5rem 6vw 4rem;
    border-bottom:1px solid var(--line);
    background:
      radial-gradient(ellipse at 85% -10%, rgba(193,68,14,0.18), transparent 55%),
      radial-gradient(ellipse at 10% 110%, rgba(62,142,130,0.12), transparent 50%);
  }
  .eyebrow{
    font-family:'IBM Plex Mono', monospace;
    font-size:.75rem; letter-spacing:.14em; text-transform:uppercase;
    color:var(--ochre); margin-bottom:1.2rem;
  }
  h1{
    font-family:'Fraunces', serif; font-weight:600;
    font-size:clamp(2.2rem, 4.2vw, 3.6rem);
    max-width:18ch; line-height:1.05; letter-spacing:-.01em;
  }
  .hero-sub{max-width:60ch; color:var(--text-dim); margin-top:1.3rem; font-size:1.05rem;}
  .hero-stats{display:flex; gap:3rem; margin-top:3rem; flex-wrap:wrap;}
  .stat .n{font-family:'Fraunces', serif; font-size:2.6rem; font-weight:600; color:var(--ember);}
  .stat .n.ochre{color:var(--ochre);} .stat .n.teal{color:var(--teal);}
  .stat .label{font-size:.82rem; color:var(--text-dim); max-width:20ch; margin-top:.2rem;}

  main{padding:0 6vw;}
  section{padding:4rem 0; border-bottom:1px solid var(--line);}
  section:last-child{border-bottom:none;}
  .section-head{display:flex; justify-content:space-between; align-items:baseline; gap:1rem; margin-bottom:1.8rem; flex-wrap:wrap;}
  h2{font-family:'Fraunces', serif; font-weight:600; font-size:1.7rem;}
  .section-note{font-size:.88rem; color:var(--text-dim); max-width:42ch;}

  /* mapa */
  .map-wrap{background:var(--bg-panel); border:1px solid var(--line); border-radius:6px; overflow:hidden;}
  .map-controls{display:flex; gap:.5rem; padding:1rem 1.2rem; border-bottom:1px solid var(--line); flex-wrap:wrap; align-items:center;}
  .toggle-btn{
    font-family:'IBM Plex Mono', monospace; font-size:.78rem; letter-spacing:.03em;
    background:transparent; color:var(--text-dim); border:1px solid var(--line);
    padding:.5rem 1rem; border-radius:4px; cursor:pointer; transition:.15s;
  }
  .toggle-btn:hover{border-color:var(--ochre); color:var(--text);}
  .toggle-btn.active{background:var(--ember-soft); border-color:var(--ember); color:var(--text);}
  .map-controls .spacer{flex:1;}
  .legend{display:flex; gap:1.1rem; font-size:.78rem; color:var(--text-dim); font-family:'IBM Plex Mono',monospace;}
  .legend span{display:inline-flex; align-items:center; gap:.4rem;}
  .swatch{width:10px; height:10px; border-radius:2px; display:inline-block;}
  #mapa{height:min(82vh, 820px); min-height:520px; width:100%; background:#0B140E;}

  .grid2{display:grid; grid-template-columns:1.1fr .9fr; gap:1.6rem;}
  .grid3{display:grid; grid-template-columns:repeat(3,1fr); gap:1.2rem;}
  @media(max-width:900px){.grid2,.grid3{grid-template-columns:1fr;}}
  .card{background:var(--bg-panel); border:1px solid var(--line); border-radius:6px; padding:1.4rem 1.5rem;}
  .card h3{font-family:'IBM Plex Mono',monospace; font-size:.78rem; letter-spacing:.05em; text-transform:uppercase; color:var(--text-dim); font-weight:500; margin-bottom:1rem;}
  canvas{max-height:280px;}
  .card-caveat{
    margin-top:.8rem; padding:.6rem .8rem; border-radius:4px;
    background:rgba(211,160,60,0.1); border:1px solid rgba(211,160,60,0.35);
    font-size:.76rem; color:var(--ochre); line-height:1.4;
  }

  .metric-row{display:flex; gap:1rem; margin-bottom:1.4rem; flex-wrap:wrap;}
  .metric-pill{font-family:'IBM Plex Mono',monospace; background:var(--bg); border:1px solid var(--line); border-radius:4px; padding:.7rem 1rem; font-size:.85rem;}
  .metric-pill b{color:var(--ochre); font-size:1.1rem; display:block;}
  table{width:100%; border-collapse:collapse; font-size:.83rem;}
  th,td{text-align:left; padding:.5rem .6rem; border-bottom:1px solid var(--line);}
  th{color:var(--text-dim); font-weight:500; font-family:'IBM Plex Mono',monospace; font-size:.7rem; text-transform:uppercase; letter-spacing:.04em;}
  .conf-cell{font-family:'IBM Plex Mono',monospace; text-align:center;}
  .tabela-scroll{overflow-x:auto;}

  .model-tabs{display:flex; gap:.4rem; margin-bottom:1.2rem; flex-wrap:wrap;}
  .model-tab{
    font-family:'IBM Plex Mono',monospace; font-size:.76rem; background:transparent;
    border:1px solid var(--line); color:var(--text-dim); padding:.45rem .85rem; border-radius:4px; cursor:pointer;
  }
  .model-tab.active{border-color:var(--ochre); color:var(--text);}

  footer{padding:3rem 6vw 4rem; color:var(--text-dim); font-size:.82rem;}
  footer a{color:var(--text-dim); text-decoration:underline;}

  /* navegacao fixa de secoes */
  nav.indice{
    position:sticky; top:0; z-index:20;
    background:rgba(14,24,17,0.92); backdrop-filter:blur(6px);
    border-bottom:1px solid var(--line);
    padding:.85rem 6vw; display:flex; gap:1.6rem; overflow-x:auto;
  }
  nav.indice a{
    font-family:'IBM Plex Mono', monospace; font-size:.74rem; letter-spacing:.03em;
    color:var(--text-dim); text-decoration:none; white-space:nowrap;
    display:flex; align-items:center; gap:.4rem; padding:.2rem 0;
    border-bottom:2px solid transparent; transition:.15s;
  }
  nav.indice a:hover{color:var(--text); border-bottom-color:var(--ochre);}
  nav.indice a .num{color:var(--ember); font-weight:600;}

  .section-num{
    font-family:'IBM Plex Mono', monospace; font-size:.78rem; color:var(--ember);
    font-weight:600; margin-right:.6rem;
  }
</style>
</head>
<body>

<header class="hero">
  <div class="eyebrow">Inicia\u00e7\u00e3o Cient\u00edfica &middot; Classifica\u00e7\u00e3o de Risco de Queimada &middot; Amaz\u00f4nia Legal</div>
  <h1>Onde o fogo j\u00e1 deixou pistas de onde vai voltar</h1>
  <p class="hero-sub" id="hero-descricao">Etapa 1 do projeto &mdash; classifica\u00e7\u00e3o supervisionada, comparando Random Forest, perceptron multicamada
  (scikit-learn) e a mesma rede em Keras/TensorFlow.</p>
  <div class="hero-stats" id="hero-stats"></div>
</header>

<nav class="indice" id="indice-secoes">
  <a href="#mapa-secao"><span class="num">01</span>Mapa</a>
  <a href="#panorama-secao"><span class="num">02</span>Panorama</a>
  <a href="#modelos-secao"><span class="num">03</span>Modelos</a>
  <a href="#secao-experimento" id="nav-experimento" style="display:none;"><span class="num">04</span>Hiperpar\u00e2metros</a>
  <a href="#secao-curvas" id="nav-curvas" style="display:none;"><span class="num">05</span>Curvas</a>
  <a href="#atributos-secao"><span class="num">06</span>Atributos</a>
  <a href="#proximos-secao"><span class="num">07</span>Pr\u00f3ximos passos</a>
</nav>

<main>

  <section id="mapa-secao">
    <div class="section-head">
      <h2><span class="section-num">01</span>Distribui\u00e7\u00e3o espacial</h2>
      <div class="section-note">Alterne entre o agregado por estado e os registros individuais de focos de queimada.</div>
    </div>
    <div class="map-wrap">
      <div class="map-controls">
        <button class="toggle-btn active" data-layer="coropletico">Coropl\u00e9tico por UF</button>
        <button class="toggle-btn" data-layer="pontos">Focos individuais</button>
        <button class="toggle-btn" data-layer="combinado">Mapa combinado</button>
        <div class="spacer"></div>
        <div class="legend" id="legenda"></div>
      </div>
      <div id="mapa"></div>
    </div>
  </section>

  <section id="panorama-secao">
    <div class="section-head">
      <h2><span class="section-num">02</span>Panorama dos dados</h2>
      <div class="section-note" id="panorama-nota">carregando...</div>
    </div>
    <div class="grid3">
      <div class="card">
        <h3>Risco por classe</h3>
        <canvas id="chart-risco"></canvas>
        <div class="card-caveat" id="aviso-label" style="display:none;"></div>
      </div>
      <div class="card"><h3>\u00c1rea queimada m\u00e9dia por bioma (ha)</h3><canvas id="chart-bioma"></canvas></div>
      <div class="card"><h3>N\u00b0 de focos &mdash; s\u00e9rie mensal</h3><canvas id="chart-serie"></canvas></div>
    </div>
  </section>

  <section id="modelos-secao">
    <div class="section-head">
      <h2><span class="section-num">03</span>Compara\u00e7\u00e3o de modelos</h2>
      <div class="section-note">Random Forest (baseline) vs. perceptron multicamada em duas implementa\u00e7\u00f5es, mesmo split treino/teste.</div>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>Acur\u00e1cia e F1-macro por modelo</h3>
        <canvas id="chart-comparacao" style="max-height:320px;"></canvas>
      </div>
      <div class="card">
        <h3>Detalhe por modelo</h3>
        <div class="model-tabs" id="model-tabs"></div>
        <div class="metric-row" id="metric-pills"></div>
        <table id="tabela-confusao"></table>
      </div>
    </div>
  </section>

  <section id="secao-experimento" style="display:none;">
    <div class="section-head">
      <h2><span class="section-num">04</span>Experimento de hiperpar\u00e2metros (MLP)</h2>
      <div class="section-note">Varia\u00e7\u00e3o de taxa de aprendizado, momentum, n\u00famero de camadas e neur\u00f4nios &mdash; objetivo espec\u00edfico do projeto.</div>
    </div>
    <div class="card tabela-scroll">
      <table id="tabela-experimento"></table>
    </div>
  </section>

  <section id="secao-curvas" style="display:none;">
    <div class="section-head">
      <h2><span class="section-num">05</span>Curvas de treinamento (MLP-Keras)</h2>
      <div class="section-note">Loss e acur\u00e1cia por \u00e9poca, treino vs. valida\u00e7\u00e3o &mdash; indicam se o modelo generaliza ou decora os dados.</div>
    </div>
    <div class="grid2">
      <div class="card"><h3>Loss</h3><canvas id="chart-loss"></canvas></div>
      <div class="card"><h3>Acur\u00e1cia</h3><canvas id="chart-acc"></canvas></div>
    </div>
    <div class="card tabela-scroll" id="card-variantes-keras" style="margin-top:1.2rem; display:none;">
      <h3>Sem peso de classe x com peso de classe (balanced)</h3>
      <table id="tabela-variantes-keras"></table>
      <div class="card-caveat" style="margin-top:1rem;">
        O peso por classe aumenta o recall da classe "m\u00e9dio" mas piora a acur\u00e1cia geral e o
        F1-macro fica praticamente igual &mdash; evid\u00eancia de que essa classe se sobrep\u00f5e \u00e0s
        vizinhas no espa\u00e7o de atributos, n\u00e3o de um problema de t\u00e9cnica de balanceamento.
      </div>
    </div>
  </section>

  <section id="atributos-secao">
    <div class="section-head"><h2><span class="section-num">06</span>Import\u00e2ncia dos atributos (Random Forest)</h2></div>
    <div class="card"><canvas id="chart-importancia" style="max-height:380px;"></canvas></div>
  </section>

  <section id="proximos-secao">
    <div class="section-head"><h2><span class="section-num">07</span>Pr\u00f3ximos passos do projeto</h2></div>
    <div class="section-note" style="max-width:70ch; font-size:.95rem; line-height:1.7;">
      Esta etapa cobre a <b>Etapa 1</b> do projeto de IC (classifica\u00e7\u00e3o supervisionada com Random Forest e MLP,
      incluindo o estudo de backpropagation e momentum pedido nos objetivos espec\u00edficos).
      A <b>Etapa 2</b> avan\u00e7a para predi\u00e7\u00e3o de s\u00e9ries temporais com RNN/LSTM &mdash; a s\u00e9rie mensal j\u00e1 extra\u00edda
      acima (<code>serie_mensal.csv</code>) \u00e9 o ponto de partida natural, reaproveitando o mesmo pipeline
      Keras/TensorFlow. <span id="nota-base-dados">carregando...</span>
    </div>
  </section>

</main>

<footer>
  <span id="footer-fonte">Relat\u00f3rio gerado localmente.</span>
  Nenhum dado \u00e9 enviado para servidores externos &mdash; mapas e gr\u00e1ficos rodam inteiramente no navegador.
</footer>

<script>
const DADOS = __DADOS_JSON__;
const CORES_MODELO = {'Random Forest':'#4CA495', 'MLP (scikit-learn)':'#E0AC43', 'MLP (Keras/TensorFlow)':'#D4550F'};

// ---------- hero stats ----------
const totalRegistros = DADOS.pontos.length;
const pctAlto = (100 * DADOS.pontos.filter(p => p.risco === 2).length / totalRegistros).toFixed(1);
const melhorModelo = DADOS.modelos.reduce((a,b) => b.f1_macro > a.f1_macro ? b : a);
document.getElementById('hero-stats').innerHTML = `
  <div class="stat"><div class="n">${totalRegistros.toLocaleString('pt-BR')}</div><div class="label">registros analisados</div></div>
  <div class="stat"><div class="n ochre">${pctAlto}%</div><div class="label">classificados como risco alto</div></div>
  <div class="stat"><div class="n teal">${(melhorModelo.acuracia*100).toFixed(1)}%</div><div class="label">acur\u00e1cia do melhor modelo (${melhorModelo.modelo})</div></div>
`;

// ---------- textos dinamicos (contagens, periodo, tipo de base) ----------
const datasOrdenadas = DADOS.pontos.map(p => p.data).sort();
const periodoIni = datasOrdenadas[0], periodoFim = datasOrdenadas[datasOrdenadas.length - 1];
const nBiomas = new Set(DADOS.pontos.map(p => p.bioma)).size;
const nUFs = new Set(DADOS.pontos.map(p => p.uf)).size;
const fonteTexto = DADOS.dado_real
  ? 'dados reais (NASA FIRMS + Open-Meteo)'
  : 'dataset sint\u00e9tico';

document.getElementById('hero-descricao').textContent =
  `Etapa 1 do projeto \u2014 classifica\u00e7\u00e3o supervisionada a partir de ${totalRegistros.toLocaleString('pt-BR')} registros `
  + `(${fonteTexto}) distribu\u00eddos por ${nUFs} estados da Amaz\u00f4nia Legal, comparando Random Forest, `
  + `perceptron multicamada (scikit-learn) e a mesma rede em Keras/TensorFlow.`;

document.getElementById('panorama-nota').textContent =
  `${totalRegistros.toLocaleString('pt-BR')} registros, ${periodoIni} a ${periodoFim}, ${nBiomas} biomas, ${nUFs} UFs da Amaz\u00f4nia Legal.`;

document.getElementById('nota-base-dados').textContent = DADOS.dado_real
  ? 'A base atual j\u00e1 \u00e9 dado real (NASA FIRMS + Open-Meteo). Falta integrar desmatamento (DETER) e uso do solo (MapBiomas), hoje aproximados.'
  : `A base atual \u00e9 sint\u00e9tica (${totalRegistros.toLocaleString('pt-BR')} registros); o passo seguinte planejado \u00e9 substitu\u00ed-la por dados reais via MapBiomas/PRODES/NASA FIRMS.`;

document.getElementById('footer-fonte').textContent = DADOS.dado_real
  ? 'Relat\u00f3rio gerado localmente a partir de dados reais (NASA FIRMS + Open-Meteo + INPE) e do GeoJSON dos estados da Amaz\u00f4nia Legal.'
  : 'Relat\u00f3rio gerado localmente a partir do dataset sint\u00e9tico e do GeoJSON dos estados da Amaz\u00f4nia Legal.';

if (DADOS.rotulo_heuristico) {
  const el = document.getElementById('aviso-label');
  el.style.display = '';
  el.textContent = '\u26a0 Risco derivado por tercis (heur\u00edstica sobre FRP + dias sem chuva) - as 3 classes saem balanceadas por constru\u00e7\u00e3o, n\u00e3o refletem a frequ\u00eancia real de cada n\u00edvel de risco. Isso s\u00f3 acontece quando o \u00edndice oficial do INPE n\u00e3o estava dispon\u00edvel (rode 11_baixar_risco_inpe.py).';
}

// ---------- cores por risco ----------
const CORES_RISCO = {0:'#4F8F6B', 1:'#D3A03C', 2:'#C1440E'};
const NOMES_RISCO = {0:'Baixo', 1:'M\u00e9dio', 2:'Alto'};

// ---------- mapa ----------
const mapa = L.map('mapa', {scrollWheelZoom:true}).setView([-6.5, -60], 5);
L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
  attribution:'&copy; OpenStreetMap &copy; CARTO', subdomains:'abcd', maxZoom:14, minZoom:4
}).addTo(mapa);

const ufStats = {};
DADOS.por_uf.forEach(r => ufStats[r.uf] = r);

function corChoropleth(riscoMedio){
  if(riscoMedio === undefined) return '#2B3A30';
  if(riscoMedio < 1.0) return '#4F8F6B';
  if(riscoMedio < 1.6) return '#D3A03C';
  return '#C1440E';
}

function estiloUF(feature){
  const stats = ufStats[feature.properties.sigla];
  return { fillColor: corChoropleth(stats ? stats.risco_medio : undefined), weight:1, color:'#101C15', fillOpacity:0.78 };
}

const camadaChoropleth = L.geoJSON(DADOS.geojson, {
  style: estiloUF,
  onEachFeature: (feature, layer) => {
    const s = ufStats[feature.properties.sigla];
    const txt = s
      ? `<b>${feature.properties.name} (${feature.properties.sigla})</b><br/>Risco m\u00e9dio: ${s.risco_medio.toFixed(2)}<br/>Focos totais: ${s.n_focos_total}<br/>\u00c1rea queimada (ha): ${s.area_queimada_ha_total.toLocaleString('pt-BR')}<br/>% risco alto: ${s.pct_risco_alto.toFixed(1)}%`
      : `<b>${feature.properties.name}</b><br/>sem dados no dataset`;
    layer.bindTooltip(txt, {sticky:true});
  }
}).addTo(mapa);
mapa.fitBounds(camadaChoropleth.getBounds(), {padding:[16,16]});

const camadaPontos = L.layerGroup(
  DADOS.pontos.map(p => L.circleMarker([p.lat, p.lon], {
    radius: 2 + Math.min(p.n_focos/12, 3), fillColor: CORES_RISCO[p.risco], color: CORES_RISCO[p.risco], weight:0.4, fillOpacity:0.6
  }).bindTooltip(`<b>${p.uf} &middot; ${p.bioma}</b><br/>${p.data}<br/>Risco: ${NOMES_RISCO[p.risco]}<br/>Focos: ${p.n_focos}<br/>\u00c1rea queimada: ${p.area_ha.toFixed(1)} ha`))
);

// camada combinada: grade de densidade (celulas geograficas, sem depender de
// plugin externo de heatmap) - cor = risco medio da celula, opacidade = quantidade de focos
const maxCel = Math.max(...DADOS.grade_densidade.map(c => c.n));
const camadaGrade = L.layerGroup(
  DADOS.grade_densidade.map(c => L.rectangle(
    [[c.lat_min, c.lon_min], [c.lat_max, c.lon_max]],
    {
      color: 'transparent', weight: 0,
      fillColor: corChoropleth(c.risco_medio),
      fillOpacity: 0.18 + 0.55 * (c.n / maxCel),
    }
  ).bindTooltip(`<b>${c.n} foco(s) nesta regi\u00e3o</b><br/>Risco m\u00e9dio: ${c.risco_medio.toFixed(2)}`))
);

function setLegenda(tipo){
  const el = document.getElementById('legenda');
  const legUF = `<span><span class="swatch" style="background:#4F8F6B"></span>UF: baixo</span><span><span class="swatch" style="background:#D3A03C"></span>UF: m\u00e9dio</span><span><span class="swatch" style="background:#C1440E"></span>UF: alto</span>`;
  const legPontos = `<span><span class="swatch" style="background:#4F8F6B; border-radius:50%"></span>foco: baixo</span><span><span class="swatch" style="background:#D3A03C; border-radius:50%"></span>foco: m\u00e9dio</span><span><span class="swatch" style="background:#C1440E; border-radius:50%"></span>foco: alto</span>`;
  const legGrade = `<span>cor = risco m\u00e9dio da regi\u00e3o &middot; opacidade = concentra\u00e7\u00e3o de focos</span>`;
  if(tipo === 'coropletico') el.innerHTML = legUF;
  else if(tipo === 'pontos') el.innerHTML = legPontos;
  else el.innerHTML = legUF + legGrade;
}
setLegenda('coropletico');

document.querySelectorAll('.toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const layer = btn.dataset.layer;
    setLegenda(layer);
    mapa.removeLayer(camadaChoropleth);
    mapa.removeLayer(camadaPontos);
    mapa.removeLayer(camadaGrade);
    if(layer === 'coropletico'){
      camadaChoropleth.setStyle({fillOpacity:0.78});
      mapa.addLayer(camadaChoropleth);
    } else if(layer === 'pontos'){
      mapa.addLayer(camadaPontos);
    } else {
      camadaChoropleth.setStyle({fillOpacity:0.4});
      mapa.addLayer(camadaChoropleth);
      mapa.addLayer(camadaGrade);
    }
  });
});

// ---------- Chart.js defaults ----------
Chart.defaults.color = '#9FAB9F';
Chart.defaults.font.family = "'IBM Plex Sans', sans-serif";
Chart.defaults.borderColor = '#2B3A30';

const contagemRisco = [0,1,2].map(r => DADOS.pontos.filter(p => p.risco === r).length);
new Chart(document.getElementById('chart-risco'), {
  type:'doughnut',
  data:{labels:['Baixo','M\u00e9dio','Alto'], datasets:[{data:contagemRisco, backgroundColor:['#4F8F6B','#D3A03C','#C1440E'], borderWidth:0}]},
  options:{plugins:{legend:{position:'bottom', labels:{boxWidth:10, padding:14, font:{size:11}}}}}
});

const biomaAgg = {};
DADOS.pontos.forEach(p => { if(!biomaAgg[p.bioma]) biomaAgg[p.bioma] = {soma:0, n:0}; biomaAgg[p.bioma].soma += p.area_ha; biomaAgg[p.bioma].n += 1; });
const biomasOrdenados = Object.entries(biomaAgg).map(([k,v]) => [k, v.soma/v.n]).sort((a,b)=>b[1]-a[1]);
new Chart(document.getElementById('chart-bioma'), {
  type:'bar',
  data:{labels:biomasOrdenados.map(b=>b[0]), datasets:[{data:biomasOrdenados.map(b=>b[1].toFixed(0)), backgroundColor:'#E0AC43', borderRadius:3}]},
  options:{indexAxis:'y', plugins:{legend:{display:false}}, scales:{x:{grid:{color:'#2B3A30'}}, y:{grid:{display:false}}}}
});

new Chart(document.getElementById('chart-serie'), {
  type:'line',
  data:{labels: DADOS.serie_mensal.map(r => r.data.slice(0,7)), datasets:[{data: DADOS.serie_mensal.map(r => r.n_focos), borderColor:'#4CA495', backgroundColor:'rgba(76,164,149,0.15)', fill:true, tension:.3, pointRadius:0, borderWidth:2}]},
  options:{plugins:{legend:{display:false}}, scales:{x:{ticks:{maxTicksLimit:6, font:{size:9}}, grid:{display:false}}, y:{grid:{color:'#2B3A30'}}}}
});

new Chart(document.getElementById('chart-importancia'), {
  type:'bar',
  data:{labels: DADOS.importancias.map(r=>r.atributo), datasets:[{data: DADOS.importancias.map(r=>r.importancia), backgroundColor:'#D4550F', borderRadius:3}]},
  options:{indexAxis:'y', plugins:{legend:{display:false}}, scales:{x:{grid:{color:'#2B3A30'}}, y:{grid:{display:false}, ticks:{font:{size:10}}}}}
});

// ---------- comparacao de modelos ----------
new Chart(document.getElementById('chart-comparacao'), {
  type:'bar',
  data:{
    labels:['Acur\u00e1cia','F1-macro'],
    datasets: DADOS.modelos.map(m => ({
      label: m.modelo, backgroundColor: CORES_MODELO[m.modelo],
      data:[m.acuracia*100, m.f1_macro*100], borderRadius:3
    }))
  },
  options:{plugins:{legend:{position:'bottom', labels:{boxWidth:10, font:{size:11}}}}, scales:{y:{min:0, max:100, grid:{color:'#2B3A30'}, ticks:{callback:v=>v+'%'}}, x:{grid:{display:false}}}}
});

// ---------- tabs de modelo (metricas + matriz de confusao) ----------
const tabsEl = document.getElementById('model-tabs');
DADOS.modelos.forEach((m, i) => {
  const btn = document.createElement('button');
  btn.className = 'model-tab' + (i===0 ? ' active' : '');
  btn.textContent = m.modelo;
  btn.onclick = () => {
    document.querySelectorAll('.model-tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    mostrarModelo(m);
  };
  tabsEl.appendChild(btn);
});

function mostrarModelo(m){
  document.getElementById('metric-pills').innerHTML = `
    <div class="metric-pill">Acur\u00e1cia<b>${(m.acuracia*100).toFixed(1)}%</b></div>
    <div class="metric-pill">F1-macro<b>${(m.f1_macro*100).toFixed(1)}%</b></div>
    <div class="metric-pill">Treino / Teste<b>${m.n_treino} / ${m.n_teste}</b></div>
  `;
  const classes = m.classes;
  let thead = '<tr><th></th>' + classes.map(c=>`<th>prev. ${c}</th>`).join('') + '</tr>';
  let rows = m.matriz_confusao.map((row,i) => `<tr><th>real ${classes[i]}</th>` + row.map((v,j)=>`<td class="conf-cell" style="${i===j?'color:#E0AC43;font-weight:600':''}">${v}</td>`).join('') + '</tr>').join('');
  document.getElementById('tabela-confusao').innerHTML = thead + rows;
}
mostrarModelo(DADOS.modelos[0]);

// ---------- experimento de hiperparametros ----------
if(DADOS.experimento_mlp){
  document.getElementById('secao-experimento').style.display = '';
  document.getElementById('nav-experimento').style.display = '';
  const linhas = DADOS.experimento_mlp;
  const colunas = Object.keys(linhas[0]);
  let thead = '<tr>' + colunas.map(c=>`<th>${c}</th>`).join('') + '</tr>';
  let rows = linhas
    .sort((a,b)=>b.f1_macro-a.f1_macro)
    .map((r,i) => '<tr>' + colunas.map(c=>`<td class="conf-cell" style="${i===0?'color:#E0AC43;font-weight:600':''}">${r[c]}</td>`).join('') + '</tr>')
    .join('');
  document.getElementById('tabela-experimento').innerHTML = thead + rows;
}

// ---------- curvas de treino keras ----------
if(DADOS.historico_keras){
  document.getElementById('secao-curvas').style.display = '';
  document.getElementById('nav-curvas').style.display = '';
  const h = DADOS.historico_keras;
  const epocas = h.loss.map((_,i)=>i+1);
  new Chart(document.getElementById('chart-loss'), {
    type:'line',
    data:{labels:epocas, datasets:[
      {label:'treino', data:h.loss, borderColor:'#4CA495', pointRadius:0, borderWidth:2},
      {label:'valida\u00e7\u00e3o', data:h.val_loss, borderColor:'#D4550F', pointRadius:0, borderWidth:2}
    ]},
    options:{plugins:{legend:{position:'bottom', labels:{boxWidth:10, font:{size:11}}}}, scales:{x:{grid:{display:false}, ticks:{maxTicksLimit:8}}, y:{grid:{color:'#2B3A30'}}}}
  });
  new Chart(document.getElementById('chart-acc'), {
    type:'line',
    data:{labels:epocas, datasets:[
      {label:'treino', data:h.accuracy, borderColor:'#4CA495', pointRadius:0, borderWidth:2},
      {label:'valida\u00e7\u00e3o', data:h.val_accuracy, borderColor:'#D4550F', pointRadius:0, borderWidth:2}
    ]},
    options:{plugins:{legend:{position:'bottom', labels:{boxWidth:10, font:{size:11}}}}, scales:{x:{grid:{display:false}, ticks:{maxTicksLimit:8}}, y:{min:0, max:1, grid:{color:'#2B3A30'}}}}
  });
}

// ---------- variantes do Keras: sem peso x com peso ----------
if(DADOS.variantes_keras){
  const el = document.getElementById('card-variantes-keras');
  el.style.display = '';
  const v = DADOS.variantes_keras;
  const linhas = [
    {rotulo: 'Acur\u00e1cia geral', semPeso: (v.sem_peso.acuracia*100).toFixed(1)+'%', comPeso: (v.com_peso.acuracia*100).toFixed(1)+'%'},
    {rotulo: 'F1-macro', semPeso: v.sem_peso.f1_macro.toFixed(3), comPeso: v.com_peso.f1_macro.toFixed(3)},
    {rotulo: 'Recall "m\u00e9dio"', semPeso: v.sem_peso.classification_report.medio.recall.toFixed(2), comPeso: v.com_peso.classification_report.medio.recall.toFixed(2)},
    {rotulo: 'Precis\u00e3o "m\u00e9dio"', semPeso: v.sem_peso.classification_report.medio.precision.toFixed(2), comPeso: v.com_peso.classification_report.medio.precision.toFixed(2)},
  ];
  let theadV = '<tr><th></th><th>Sem peso de classe</th><th>Com peso (balanced)</th></tr>';
  let rowsV = linhas.map(l => `<tr><th>${l.rotulo}</th><td class="conf-cell">${l.semPeso}</td><td class="conf-cell">${l.comPeso}</td></tr>`).join('');
  document.getElementById('tabela-variantes-keras').innerHTML = theadV + rowsV;
}
</script>
</body>
</html>
"""

html_final = HTML.replace("__DADOS_JSON__", json.dumps(DADOS_JS, ensure_ascii=False))

destino = SAIDA / "relatorio_queimadas.html"
destino.write_text(html_final, encoding="utf-8")
print(f"Relatorio gerado em: {destino}  ({destino.stat().st_size/1e6:.2f} MB)")
