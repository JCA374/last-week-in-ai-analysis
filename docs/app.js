// Shared: navigation, status strip, data loading. Every number comes from data/*.json (site/build.py).
const PAGES=[["index.html","Overview"],["trend.html","The finding"],["method.html","Method"],["safety.html","Safety & risk"],["log.html","Log"],["timeline.html","Timeline"],["data.html","The data"],["podcast/index.html","Podcast"]];
const BASE=location.pathname.includes("/podcast/")?"../":"";
async function J(n){const r=await fetch(BASE+"data/"+n+".json?"+Date.now());return r.json()}
function esc(s){return String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function pct(x,d=0){return x==null?"–":(x*100).toFixed(d)+"%"}
function ago(iso){const m=Math.round((Date.now()-new Date(iso))/60000);return m<1?"just now":m<60?m+" min ago":Math.round(m/60)+" h ago"}
async function frame(){
  const here=location.pathname.split("/").slice(-2).join("/");
  const cur=PAGES.find(p=>here.endsWith(p[0]))?.[0]||"index.html";
  const s=await J("status");
  const t=s.transcription;
  document.querySelector("header").innerHTML=`<div class="wrap"><div class="brand">Last Week in AI, analysed</div>
  <nav>${PAGES.map(([h,l])=>`<a href="${BASE}${h}" class="${h==cur?"on":""}">${l}</a>`).join("")}</nav>
  <div class="strip"><span>Transcribed <b>${t.episodes_done}/${t.episodes_total}</b></span>
  <span>Labelled <b>${s.labelling.episodes_labelled}</b></span>
  <span>Quarter summaries <b>${s.quarters_with_summary}/${s.quarters_total}</b></span>
  ${t.eta_hours!=null?`<span>Whisper ETA <b>${t.eta_hours<48?t.eta_hours.toFixed(0)+" h":(t.eta_hours/24).toFixed(1)+" days"}</b></span>`:""}
  <span>Updated <b>${ago(s.updated)}</b></span></div></div>`;
  if(t.episodes_done<t.episodes_total&&(Date.now()-new Date(s.updated))/60000>60){const d=document.createElement("div");d.className="stale";
    d.textContent="This site has not updated for over an hour: the publish loop may have stopped.";document.body.prepend(d)}
  return s;
}
