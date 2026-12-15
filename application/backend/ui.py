"""Static HTML for the SilentVoice local app (monochrome NeuroTwin header, no
sidebar). Loopback only; the camera/microphone are never exposed to the network.
Pure vanilla JS polling -- no build step, no external assets."""

CSS = """
*{box-sizing:border-box}body{margin:0;background:#0b0e11;color:#e7ecef;
font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:14px}
header{border-bottom:1px solid #2a3139;padding:16px 24px;display:flex;
align-items:baseline;gap:16px}
header h1{font-size:16px;letter-spacing:3px;margin:0;color:#f2f5f7;font-weight:600}
header .sub{color:#8a97a0;font-size:12px}
a{color:#cfd8dd;text-decoration:none}a:hover{color:#fff}
.wrap{padding:24px;max-width:1040px}
.banner{background:#15191e;border:1px solid #2a3139;border-radius:8px;
padding:10px 14px;color:#9fb0ba;font-size:12px;margin-bottom:20px}
.cards{display:flex;gap:16px;flex-wrap:wrap}
.card{background:#12161b;border:1px solid #2a3139;border-radius:10px;padding:18px;
min-width:260px;flex:1}
.card h2{font-size:14px;margin:0 0 8px;letter-spacing:1px}
.k{color:#8a97a0;font-size:12px}.v{font-size:14px}
.a{color:#cfe8da}.u{color:#e8c9c9}.al{color:#f0b67f;font-weight:600}
button,select,input{background:#1b2127;color:#e7ecef;border:1px solid #38424c;
border-radius:6px;padding:7px 12px;font-family:inherit;font-size:13px;cursor:pointer}
button:hover{background:#232b32}label{color:#8a97a0;font-size:12px;margin-right:6px}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:10px 0}
svg{background:#0e1216;border:1px solid #2a3139;border-radius:6px}
pre{background:#0e1216;border:1px solid #2a3139;border-radius:6px;padding:10px;
overflow:auto;color:#aeb9c0;font-size:12px}
.pill{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;
border:1px solid #38424c}
"""

HEADER = """<header><h1>NEUROTWIN</h1><span class=sub>SilentVoice &middot; research
prototype &middot; not a medical device</span>
<span class=sub style="margin-left:auto"><a href="/">home</a> &middot;
<a href="/live">live</a> &middot; <a href="/replay">replay</a></span></header>"""

BANNER = ("<div class=banner>Research prototype. No pain induction. No clinical "
          "diagnosis. <b>Normal = no active alert, not pain-free.</b> Missing "
          "evidence = unavailable, not a negative finding. Loopback only.</div>")


def page(title, body):
    return (f"<!doctype html><html><head><meta charset=utf-8><title>{title}</title>"
            f"<style>{CSS}</style></head><body>{HEADER}<div class=wrap>{BANNER}{body}"
            f"</div></body></html>")


INDEX = page("SilentVoice", """
<div class=cards>
  <div class=card><h2>A &middot; LIVE CAMERA + MIC</h2>
    <p class=k>One camera (face + abdomen) and one microphone. Measured signals and
    per-modality model status. No spinal. No saving by default.</p>
    <a href="/live"><button>Open live check &rarr;</button></a></div>
  <div class=card><h2>B &middot; NEUROTWIN SPINAL REPLAY</h2>
    <p class=k>Virtual hammer &rarr; simulated/recorded ESG window &rarr; amplifier/ADC
    &rarr; NSTF-Net (or unavailable) &rarr; demo monitor + voice. Separate from live.</p>
    <a href="/replay"><button>Open spinal replay &rarr;</button></a></div>
</div>""")


LIVE = page("SilentVoice &middot; live", """
<h2 style="letter-spacing:1px">LIVE CAMERA + MICROPHONE CHECK</h2>
<div class=row>
  <label>camera index</label><input id=dev value="0" size=3>
  <button onclick="start()">Start</button><button onclick="stop()">Stop</button>
  <span id=devnote class=k></span>
</div>
<div class=cards id=mods></div>
<p class=k id=note></p>
<div class=banner id=manual>Headless/server note: this agent cannot open a physical
camera/microphone. To test on your machine, run the integrated preview
(<code>python -P -B -m multimodal.server</code>) with a consenting volunteer, or press
Start here if this host has devices. Device test is marked <b>pending</b> until run on
real hardware.</div>
<script>
async function start(){let d=document.getElementById('dev').value;
 let r=await fetch('/api/live/start?device='+encodeURIComponent(d));
 document.getElementById('devnote').textContent=(await r.json()).message||'';}
async function stop(){await fetch('/api/live/stop');}
async function tick(){let s=await (await fetch('/api/live/state')).json();
 let m=document.getElementById('mods');m.innerHTML='';
 for(const k of ['face','body','sound']){let x=(s.modalities||{})[k]||{};
  let cls=(x.status=='available'&&x.fresh)?'a':'u';
  m.innerHTML+=`<div class=card><h2>${k.toUpperCase()}</h2>
   <div class="v ${cls}">${x.status||'unavailable'}${x.stale?' (stale)':''}</div>
   <div class=k>quality ${x.quality==null?'--':x.quality} &middot; src ${x.source||'--'}</div></div>`;}
 m.innerHTML+=`<div class=card><h2>FUSION</h2>
  <div class="v ${s.fusion_status=='available'?'a':'u'}">${s.fusion_status||'unavailable'}</div>
  <div class=k>trained fusion needs synchronized shared labels</div></div>`;
 document.getElementById('note').textContent=(s.note||'')+' | '+(s.provenance||'');}
setInterval(tick,700);tick();
</script>""")


REPLAY = page("SilentVoice &middot; replay", """
<h2 style="letter-spacing:1px">NEUROTWIN SPINAL REPLAY (simulation)</h2>
<div class=row>
  <label>condition</label>
  <select id=cond><option>evoked</option><option>control</option></select>
  <label>source</label>
  <select id=src><option>simulated</option><option>recorded</option></select>
  <label><input type=checkbox id=corrupt style="cursor:pointer"> corrupted input</label>
  <button onclick="strike()">&#9874; Virtual hammer strike</button>
  <button onclick="baseline()">Deterministic baseline</button>
</div>
<div class=cards>
  <div class=card style="min-width:420px"><h2>SIGNAL &rarr; ADC &rarr; TENSOR</h2>
    <div id=meta class=k></div>
    <svg id=wf width=380 height=120 viewBox="0 0 380 120"></svg>
    <div class=k>raw &micro;V (grey) &middot; reconstructed &micro;V (green). Amplified/ADC stages below.</div>
    <pre id=stages></pre></div>
  <div class=card><h2>NSTF-NET</h2>
    <div id=model></div><pre id=record></pre></div>
  <div class=card><h2>MONITOR</h2>
    <div id=mon></div>
    <button onclick="ack()" id=ackbtn style="display:none">Acknowledge</button>
    <div class=k id=voice></div></div>
</div>
<script>
let lastAlert=null;
function spark(id,series){let el=document.getElementById(id);let W=380,H=120,P=8;
 function path(a,col){if(!a||!a.length)return '';let mn=Math.min(...a),mx=Math.max(...a);
  let r=(mx-mn)||1;let step=(W-2*P)/(a.length-1);
  let d=a.map((v,i)=>`${i?'L':'M'}${(P+i*step).toFixed(1)},${(H-P-(v-mn)/r*(H-2*P)).toFixed(1)}`).join(' ');
  return `<path d="${d}" fill=none stroke="${col}" stroke-width=1.2/>`;}
 el.innerHTML=path(series.raw_uv,'#6b7a84')+path(series.recon_uv,'#8fd3b6');}
async function strike(){let q=new URLSearchParams({condition:document.getElementById('cond').value,
  source:document.getElementById('src').value,corrupt:document.getElementById('corrupt').checked?'1':'0'});
 let s=await (await fetch('/api/replay/step?'+q)).json();render(s);}
async function baseline(){let s=await (await fetch('/api/replay/step?condition=control&source=simulated')).json();render(s);}
function render(s){document.getElementById('meta').innerHTML=
  `event <b>${s.event_id}</b> &middot; trial ${s.trial} &middot; shape ${JSON.stringify(s.shape)}
   &middot; region ${s.scenario.region_label}`;
 spark('wf',s.waveform);
 document.getElementById('stages').textContent=JSON.stringify(s.adc_stages,null,1);
 let rec=s.record;let pred=rec.prediction?JSON.stringify(rec.prediction.value):'null';
 document.getElementById('model').innerHTML=`<div class=k>state</div>
  <div class="v ${rec.status=='available'?'a':(rec.status=='error'?'u':'')}">${s.model_state}</div>
  <div class=k>record.status <b>${rec.status}</b> &middot; score ${pred}</div>
  ${rec.note?`<div class="k al">${rec.note}</div>`:''}`;
 document.getElementById('record').textContent=JSON.stringify(
   {status:rec.status,source:rec.source,quality:rec.quality,features:rec.features,
    prediction:rec.prediction,error:rec.error},null,1);
 let mon=s.monitor;let cls=mon.status=='alert'?'al':(mon.status=='normal'?'a':'u');
 let cap={normal:'no active alert (not pain-free)',
   alert:'active simulation alert — acknowledge to clear',
   unavailable:'insufficient / stale evidence (not a negative finding)'}[mon.status]||'';
 document.getElementById('mon').innerHTML=`<div class="v ${cls}">${mon.status.toUpperCase()}</div>
  <div class=k>${cap}</div>
  ${mon.active_alert?`<div class="k al">${mon.active_alert.message}</div>`:''}`;
 let ab=document.getElementById('ackbtn');
 if(mon.active_alert){lastAlert=mon.active_alert.alert_id;ab.style.display='inline-block';
   let ex=mon.explanation;
   let exHtml=ex?`<div class=k style="margin-top:6px">EXPLANATION (${ex.engine}): ${ex.suggested_assessment}</div>
     <div class=k>uncertainty: ${ex.uncertainty}</div>`:'';
   document.getElementById('voice').innerHTML='VOICE ('+(mon.voice?mon.voice.mode:'')+'): '+(mon.voice?mon.voice.text:'')+exHtml
     +`<div class=k>alert_state: ${mon.alert_state}</div>`;}
 else{ab.style.display='none';
   document.getElementById('voice').innerHTML=`<div class=k>alert_state: ${mon.alert_state||'MONITORING'}</div>`;}}
async function ack(){if(!lastAlert)return;
 await fetch('/api/alerts/acknowledge',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({alert_id:lastAlert})});strike();}
</script>""")
