"""
04_generate_report.py
Monta o relatorio interativo (HTML autonomo) com:
 - mapa do Brasil (GeoJSON) com toggle coropletico / pontos
 - graficos de distribuicao, importancia de atributos e serie temporal
 - matriz de confusao e metricas do modelo
Roda por ultimo, depois de 01, 02 e 03.
Saida: ../saida/relatorio_queimadas.html
"""
import json
from pathlib import Path

import pandas as pd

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
metricas = json.loads((SAIDA / "metricas_modelo.json").read_text(encoding="utf-8"))
importancias = pd.read_csv(SAIDA / "importancia_atributos.csv").head(10)
predicoes_teste = pd.read_csv(SAIDA / "predicoes_teste.csv")

DADOS_JS = {
    "geojson": geojson,
    "pontos": pontos.to_dict(orient="records"),
    "por_uf": por_uf.to_dict(orient="records"),
    "serie_mensal": serie_mensal.to_dict(orient="records"),
    "metricas": metricas,
    "importancias": importancias.to_dict(orient="records"),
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
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.4/chart.umd.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#101C15;
    --bg-panel:#16241C;
    --line:#2B3A30;
    --text:#EDE8DD;
    --text-dim:#9FAB9F;
    --ember:#C1440E;
    --ember-soft:#7A3018;
    --ochre:#D3A03C;
    --teal:#3E8E82;
    --baixo:#4F8F6B;
    --medio:#D3A03C;
    --alto:#C1440E;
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
    max-width:16ch; line-height:1.05; letter-spacing:-.01em;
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
  .map-wrap{
    background:var(--bg-panel); border:1px solid var(--line); border-radius:6px;
    overflow:hidden;
  }
  .map-controls{
    display:flex; gap:.5rem; padding:1rem 1.2rem; border-bottom:1px solid var(--line);
    flex-wrap:wrap; align-items:center;
  }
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
  #mapa{height:560px; width:100%;}

  /* grid de graficos */
  .grid2{display:grid; grid-template-columns:1.1fr .9fr; gap:1.6rem;}
  .grid3{display:grid; grid-template-columns:repeat(3,1fr); gap:1.2rem;}
  @media(max-width:900px){.grid2,.grid3{grid-template-columns:1fr;}}
  .card{background:var(--bg-panel); border:1px solid var(--line); border-radius:6px; padding:1.4rem 1.5rem;}
  .card h3{font-family:'IBM Plex Mono',monospace; font-size:.78rem; letter-spacing:.05em; text-transform:uppercase; color:var(--text-dim); font-weight:500; margin-bottom:1rem;}
  canvas{max-height:280px;}

  /* metricas do modelo */
  .metric-row{display:flex; gap:1rem; margin-bottom:1.4rem; flex-wrap:wrap;}
  .metric-pill{
    font-family:'IBM Plex Mono',monospace; background:var(--bg); border:1px solid var(--line);
    border-radius:4px; padding:.7rem 1rem; font-size:.85rem;
  }
  .metric-pill b{color:var(--ochre); font-size:1.1rem; display:block;}
  table{width:100%; border-collapse:collapse; font-size:.85rem;}
  th,td{text-align:left; padding:.5rem .6rem; border-bottom:1px solid var(--line);}
  th{color:var(--text-dim); font-weight:500; font-family:'IBM Plex Mono',monospace; font-size:.72rem; text-transform:uppercase; letter-spacing:.04em;}
  .conf-cell{font-family:'IBM Plex Mono',monospace; text-align:center;}

  footer{padding:3rem 6vw 4rem; color:var(--text-dim); font-size:.82rem;}
  footer a{color:var(--text-dim); text-decoration:underline;}

  .risco-dot{display:inline-block; width:9px; height:9px; border-radius:50%;}
</style>
</head>
<body>

<header class="hero">
  <div class="eyebrow">Inicia\u00e7\u00e3o Cient\u00edfica &middot; Classifica\u00e7\u00e3o de Risco de Queimada &middot; Amaz\u00f4nia Legal</div>
  <h1>Onde o fogo j\u00e1 deixou pistas de onde vai voltar</h1>
  <p class="hero-sub">Etapa 1 do projeto &mdash; classifica\u00e7\u00e3o supervisionada (Random Forest) de risco de queimada
  a partir de 1.000 registros distribu\u00eddos pelos 9 estados da Amaz\u00f4nia Legal, cruzando clima, uso do solo e hist\u00f3rico de focos.</p>
  <div class="hero-stats" id="hero-stats"></div>
</header>

<main>

  <section id="mapa-secao">
    <div class="section-head">
      <h2>Distribui\u00e7\u00e3o espacial</h2>
      <div class="section-note">Alterne entre o agregado por estado e os registros individuais de focos de queimada.</div>
    </div>
    <div class="map-wrap">
      <div class="map-controls">
        <button class="toggle-btn active" data-layer="coropletico">Coropl\u00e9tico por UF</button>
        <button class="toggle-btn" data-layer="pontos">Focos individuais</button>
        <div class="spacer"></div>
        <div class="legend" id="legenda"></div>
      </div>
      <div id="mapa"></div>
    </div>
  </section>

  <section>
    <div class="section-head">
      <h2>Panorama dos dados</h2>
      <div class="section-note">1.000 registros, jan/2020 a jan/2026, 6 biomas, 9 UFs da Amaz\u00f4nia Legal.</div>
    </div>
    <div class="grid3">
      <div class="card"><h3>Risco por classe</h3><canvas id="chart-risco"></canvas></div>
      <div class="card"><h3>\u00c1rea queimada m\u00e9dia por bioma (ha)</h3><canvas id="chart-bioma"></canvas></div>
      <div class="card"><h3>N\u00b0 de focos &mdash; s\u00e9rie mensal</h3><canvas id="chart-serie"></canvas></div>
    </div>
  </section>

  <section>
    <div class="section-head">
      <h2>Desempenho do modelo</h2>
      <div class="section-note">Random Forest (300 \u00e1rvores), 80/20 treino-teste estratificado, classes balanceadas.</div>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>M\u00e9tricas</h3>
        <div class="metric-row" id="metric-pills"></div>
        <h3 style="margin-top:1.5rem;">Matriz de confus\u00e3o (teste)</h3>
        <table id="tabela-confusao"></table>
      </div>
      <div class="card">
        <h3>Import\u00e2ncia dos atributos</h3>
        <canvas id="chart-importancia" style="max-height:420px;"></canvas>
      </div>
    </div>
  </section>

  <section>
    <div class="section-head">
      <h2>Pr\u00f3ximos passos do projeto</h2>
    </div>
    <div class="section-note" style="max-width:70ch; font-size:.95rem; line-height:1.7;">
      Esta etapa cobre a <b>Etapa 1</b> do projeto de IC (classifica\u00e7\u00e3o supervisionada com Random Forest).
      A <b>Etapa 2</b>, prevista no plano de pesquisa, avan\u00e7a para predi\u00e7\u00e3o de s\u00e9ries temporais com RNN/LSTM
      &mdash; a s\u00e9rie mensal j\u00e1 extra\u00edda acima (<code>serie_mensal.csv</code>) \u00e9 o ponto de partida natural para
      essa etapa, junto com a explora\u00e7\u00e3o de backpropagation through time e compara\u00e7\u00e3o com arquiteturas CNN/Transformer,
      conforme a metodologia do projeto.
    </div>
  </section>

</main>

<footer>
  Relat\u00f3rio gerado localmente a partir de <code>dataset_queimadas_1000_registros.xlsx</code> e do GeoJSON dos estados da Amaz\u00f4nia Legal.
  Nenhum dado \u00e9 enviado para servidores externos &mdash; mapas e gr\u00e1ficos rodam inteiramente no navegador.
</footer>

<script>
const DADOS = __DADOS_JSON__;

// ---------- hero stats ----------
const m = DADOS.metricas;
const totalRegistros = DADOS.pontos.length;
const pctAlto = (100 * DADOS.pontos.filter(p => p.risco === 2).length / totalRegistros).toFixed(1);
document.getElementById('hero-stats').innerHTML = `
  <div class="stat"><div class="n">${totalRegistros}</div><div class="label">registros analisados</div></div>
  <div class="stat"><div class="n ochre">${pctAlto}%</div><div class="label">classificados como risco alto</div></div>
  <div class="stat"><div class="n teal">${(m.acuracia*100).toFixed(1)}%</div><div class="label">acur\u00e1cia do modelo no teste</div></div>
`;

// ---------- cores por risco ----------
const CORES_RISCO = {0:'#4F8F6B', 1:'#D3A03C', 2:'#C1440E'};
const NOMES_RISCO = {0:'Baixo', 1:'M\u00e9dio', 2:'Alto'};

// ---------- mapa ----------
const mapa = L.map('mapa', {scrollWheelZoom:false}).setView([-6.5, -60], 4.4);
L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_nomatch/{z}/{x}/{y}{r}.png', {
  attribution:'&copy; OpenStreetMap &copy; CARTO', subdomains:'abcd', maxZoom:9
}).addTo(mapa);

const ufStats = {};
DADOS.por_uf.forEach(r => ufStats[r.uf] = r);

function corChoropleth(riscoMedio){
  if(riscoMedio === undefined) return '#2B3A30';
  if(riscoMedio < 1.0) return '#4F8F6B';
  if(riscoMedio < 1.6) return '#D3A03C';
  return '#C1440E';
}

let camadaChoropleth, camadaPontos;

function estiloUF(feature){
  const stats = ufStats[feature.properties.sigla];
  return {
    fillColor: corChoropleth(stats ? stats.risco_medio : undefined),
    weight:1, color:'#101C15', fillOpacity:0.78
  };
}

camadaChoropleth = L.geoJSON(DADOS.geojson, {
  style: estiloUF,
  onEachFeature: (feature, layer) => {
    const s = ufStats[feature.properties.sigla];
    const txt = s
      ? `<b>${feature.properties.name} (${feature.properties.sigla})</b><br/>
         Risco m\u00e9dio: ${s.risco_medio.toFixed(2)}<br/>
         Focos totais: ${s.n_focos_total}<br/>
         \u00c1rea queimada (ha): ${s.area_queimada_ha_total.toLocaleString('pt-BR')}<br/>
         % risco alto: ${s.pct_risco_alto.toFixed(1)}%`
      : `<b>${feature.properties.name}</b><br/>sem dados no dataset`;
    layer.bindTooltip(txt, {sticky:true});
  }
}).addTo(mapa);

camadaPontos = L.layerGroup(
  DADOS.pontos.map(p => L.circleMarker([p.lat, p.lon], {
    radius: 3 + Math.min(p.n_focos/6, 6),
    fillColor: CORES_RISCO[p.risco],
    color: CORES_RISCO[p.risco],
    weight:0.5, fillOpacity:0.65
  }).bindTooltip(
    `<b>${p.uf} &middot; ${p.bioma}</b><br/>${p.data}<br/>
     Risco: ${NOMES_RISCO[p.risco]}<br/>Focos: ${p.n_focos}<br/>\u00c1rea queimada: ${p.area_ha.toFixed(1)} ha`
  ))
);

function setLegenda(tipo){
  const el = document.getElementById('legenda');
  if(tipo === 'coropletico'){
    el.innerHTML = `<span><span class="swatch" style="background:#4F8F6B"></span>risco m\u00e9dio baixo</span>
      <span><span class="swatch" style="background:#D3A03C"></span>m\u00e9dio</span>
      <span><span class="swatch" style="background:#C1440E"></span>alto</span>`;
  } else {
    el.innerHTML = `<span><span class="swatch" style="background:#4F8F6B; border-radius:50%"></span>baixo</span>
      <span><span class="swatch" style="background:#D3A03C; border-radius:50%"></span>m\u00e9dio</span>
      <span><span class="swatch" style="background:#C1440E; border-radius:50%"></span>alto</span>`;
  }
}
setLegenda('coropletico');

document.querySelectorAll('.toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const layer = btn.dataset.layer;
    setLegenda(layer);
    if(layer === 'coropletico'){ mapa.removeLayer(camadaPontos); mapa.addLayer(camadaChoropleth); }
    else { mapa.removeLayer(camadaChoropleth); mapa.addLayer(camadaPontos); }
  });
});

// ---------- Chart.js defaults ----------
Chart.defaults.color = '#9FAB9F';
Chart.defaults.font.family = "'IBM Plex Sans', sans-serif";
Chart.defaults.borderColor = '#2B3A30';

// risco por classe
const contagemRisco = [0,1,2].map(r => DADOS.pontos.filter(p => p.risco === r).length);
new Chart(document.getElementById('chart-risco'), {
  type:'doughnut',
  data:{labels:['Baixo','M\u00e9dio','Alto'], datasets:[{data:contagemRisco, backgroundColor:['#4F8F6B','#D3A03C','#C1440E'], borderWidth:0}]},
  options:{plugins:{legend:{position:'bottom', labels:{boxWidth:10, padding:14, font:{size:11}}}}}
});

// area queimada media por bioma
const biomaAgg = {};
DADOS.pontos.forEach(p => {
  if(!biomaAgg[p.bioma]) biomaAgg[p.bioma] = {soma:0, n:0};
  biomaAgg[p.bioma].soma += p.area_ha; biomaAgg[p.bioma].n += 1;
});
const biomasOrdenados = Object.entries(biomaAgg).map(([k,v]) => [k, v.soma/v.n]).sort((a,b)=>b[1]-a[1]);
new Chart(document.getElementById('chart-bioma'), {
  type:'bar',
  data:{labels:biomasOrdenados.map(b=>b[0]), datasets:[{data:biomasOrdenados.map(b=>b[1].toFixed(0)), backgroundColor:'#D3A03C', borderRadius:3}]},
  options:{indexAxis:'y', plugins:{legend:{display:false}}, scales:{x:{grid:{color:'#2B3A30'}}, y:{grid:{display:false}}}}
});

// serie mensal
new Chart(document.getElementById('chart-serie'), {
  type:'line',
  data:{
    labels: DADOS.serie_mensal.map(r => r.data.slice(0,7)),
    datasets:[{data: DADOS.serie_mensal.map(r => r.n_focos), borderColor:'#3E8E82', backgroundColor:'rgba(62,142,130,0.15)', fill:true, tension:.3, pointRadius:0, borderWidth:2}]
  },
  options:{plugins:{legend:{display:false}}, scales:{x:{ticks:{maxTicksLimit:6, font:{size:9}}, grid:{display:false}}, y:{grid:{color:'#2B3A30'}}}}
});

// importancia de atributos
new Chart(document.getElementById('chart-importancia'), {
  type:'bar',
  data:{
    labels: DADOS.importancias.map(r=>r.atributo),
    datasets:[{data: DADOS.importancias.map(r=>r.importancia), backgroundColor:'#C1440E', borderRadius:3}]
  },
  options:{indexAxis:'y', plugins:{legend:{display:false}}, scales:{x:{grid:{color:'#2B3A30'}}, y:{grid:{display:false}, ticks:{font:{size:10}}}}}
});

// pills de metricas
document.getElementById('metric-pills').innerHTML = `
  <div class="metric-pill">Acur\u00e1cia<b>${(m.acuracia*100).toFixed(1)}%</b></div>
  <div class="metric-pill">F1-macro<b>${(m.f1_macro*100).toFixed(1)}%</b></div>
  <div class="metric-pill">Treino / Teste<b>${m.n_treino} / ${m.n_teste}</b></div>
`;

// tabela de confusao
const classes = m.classes;
let thead = '<tr><th></th>' + classes.map(c=>`<th>prev. ${c}</th>`).join('') + '</tr>';
let rows = m.matriz_confusao.map((row,i) =>
  `<tr><th>real ${classes[i]}</th>` + row.map((v,j)=>`<td class="conf-cell" style="${i===j?'color:#D3A03C;font-weight:600':''}">${v}</td>`).join('') + '</tr>'
).join('');
document.getElementById('tabela-confusao').innerHTML = thead + rows;
</script>
</body>
</html>
"""

html_final = HTML.replace("__DADOS_JSON__", json.dumps(DADOS_JS, ensure_ascii=False))

destino = SAIDA / "relatorio_queimadas.html"
destino.write_text(html_final, encoding="utf-8")
print(f"Relatorio gerado em: {destino}  ({destino.stat().st_size/1e6:.2f} MB)")
