// Charts of the embedding adapter report (embedding.html), drawn with Chart.js (assets/chart.umd.min.js).
// The numbers in D are the report's results; colours come from the page's CSS variables so the charts follow the theme.
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const D = {
  round: [["Stage 2 alone",0.6006],["Stage 1",0.6026],["0.75 · S1 + 0.25 · S2",0.6037],["0.7 · S1 + 0.3 · continued",0.6074],["Released merge",0.6098]],
  avg: [["bge-large-en-v1.5",0.688],["bge-base-en-v1.5",0.678],["arctic-embed-m-v1.5",0.674],["e5-large-v2",0.665],["e5-base-v2",0.651],["Thelivu-750M-Embedding",0.610],["all-MiniLM-L6-v2",0.589],["sentence-t5-large",0.542],["Thelivu-750M, no adapter",0.04]],
  tasks: ["scifact","nfcorpus","arguana","fiqa","scidocs","trec-covid","quora","nq","hotpotqa","msmarco"],
  s1:   [0.618,0.330,0.466,0.383,0.158,0.644,0.946,0.816,0.861,0.804],
  best: [0.661,0.334,0.467,0.387,0.178,0.646,0.946,0.818,0.863,0.798],
  dims: ["1,024","512","256","128"],
  withM: [0.6027,0.5999,0.5846,0.5504],
  noM:   [0.6037,0.5841,0.5481,0.4622],
  one: [["bge-m3 (8k)",0.644],["arctic-embed-l-v2.0 (8k)",0.632],["jina-embeddings-v3 (8k)",0.566],["Thelivu-750M-Embedding",0.494],["arctic-embed-m-v1.5",0.472],["e5-base-v2",0.462],["bge-base-en-v1.5",0.421],["all-MiniLM-L6-v2",0.355],["nomic-embed-text-v1.5 (8k)",0.270]],
  chunks: [["bge-m3 (8k)",0.843],["arctic-embed-l-v2.0 (8k)",0.842],["e5-base-v2",0.831],["arctic-embed-m-v1.5",0.828],["nomic-embed-text-v1.5 (8k)",0.810],["jina-embeddings-v3 (8k)",0.810],["Thelivu-750M-Embedding",0.790],["bge-base-en-v1.5",0.789],["all-MiniLM-L6-v2",0.758]],
  lengths: ["256","1,024","2,048","4,096","8,192","16,384","32,768"],
  needleLate:  [0.80,0.92,0.88,0.88,0.80,0.82,0.76],
  needlePlain: [0.80,0.86,0.72,0.64,0.52,0.54,0.60],
  needleBgeM3: [0.86,0.86,0.90,0.80,0.74,0.80,0.88],
  needleBgeM3Late: [0.84,0.46,0.26,0.14,0.14,0.10,0.06]
};
let charts=[];
function draw(){
  charts.forEach(c=>c.destroy()); charts=[];
  const ink=css('--ink'), muted=css('--muted'), rule=css('--rule'), r2=css('--rule-2'), A=css('--accent'), A2=css('--accent-2'), A3=css('--accent-3');
  Chart.defaults.font.family=css('--sans'); Chart.defaults.font.size=12; Chart.defaults.color=muted; Chart.defaults.borderColor=rule;
  Chart.defaults.plugins.legend.labels.boxWidth=10; Chart.defaults.plugins.legend.labels.boxHeight=10; Chart.defaults.animation=false;
  const mk=(id,cfg)=>charts.push(new Chart(document.getElementById(id),cfg));
  const us=l=>/^(Thelivu-750M-Embedding|Released merge)$/.test(l);
  const hbar=(id,rows,min,max)=>mk(id,{type:'bar',data:{labels:rows.map(r=>r[0]),datasets:[{data:rows.map(r=>r[1]),backgroundColor:rows.map(r=>us(r[0])?A:rule),barThickness:14}]},
    options:{indexAxis:'y',maintainAspectRatio:false,plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>c.raw.toFixed(3)}}},
      scales:{x:{min,max,grid:{color:r2},title:{display:true,text:'nDCG@10'}},y:{grid:{display:false},ticks:{color:ink}}}}});
  hbar('cRound',D.round,0.595,0.612);
  hbar('cAvg',D.avg,0,0.7);
  hbar('cOne',D.one,0,0.7);
  hbar('cChunks',D.chunks,0.7,0.86);
  mk('cSci',{type:'bar',data:{labels:D.tasks,datasets:[{label:'Stage 1',data:D.s1,backgroundColor:rule},{label:'Released merge',data:D.best,backgroundColor:A}]},
    options:{maintainAspectRatio:false,scales:{y:{min:0,max:1,grid:{color:r2},title:{display:true,text:'nDCG@10'}},x:{grid:{display:false}}}}});
  const line=(label,data,color,o={})=>Object.assign({label,data,borderColor:color,backgroundColor:color,pointRadius:3,borderWidth:2,tension:0.2},o);
  mk('cDims',{type:'line',data:{labels:D.dims,datasets:[line('With Matryoshka loss',D.withM,A),line('Control without it',D.noM,A2,{borderDash:[5,4]})]},
    options:{maintainAspectRatio:false,scales:{y:{min:0.44,max:0.62,grid:{color:r2},title:{display:true,text:'average nDCG@10'}},x:{grid:{display:false},title:{display:true,text:'dimensions'}}}}});
  mk('cNeedle',{type:'line',data:{labels:D.lengths,datasets:[line('Thelivu, late chunking',D.needleLate,A,{borderWidth:2.5}),line('Thelivu, plain chunks',D.needlePlain,muted,{borderDash:[5,4]}),line('bge-m3, plain chunks (best other)',D.needleBgeM3,A3),line('bge-m3, late chunking',D.needleBgeM3Late,A2,{borderDash:[2,3]})]},
    options:{maintainAspectRatio:false,scales:{y:{min:0,max:1,grid:{color:r2},title:{display:true,text:'accuracy@1'}},x:{grid:{display:false},title:{display:true,text:'document length (tokens)'}}}}});
}
draw();
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
new MutationObserver(draw).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
