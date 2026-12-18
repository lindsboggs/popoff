// Logs every real click/change on [data-id] elements to the bench server (click ground truth for Lane B).
(function(){
  const page=location.pathname.replace(/^\//,'');
  window.__fixtureLog=function(ev){
    ev.page=page; ev.t=Date.now();
    fetch('/log',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(ev)}).catch(()=>{});
  };
  document.addEventListener('click',e=>{
    const el=e.target.closest('[data-id]'); if(!el||el.tagName==='CANVAS')return;
    if(el.tagName==='A')e.preventDefault();
    window.__fixtureLog({id:el.dataset.id,kind:'click',trusted:e.isTrusted,x:e.clientX,y:e.clientY});
  },true);
  document.addEventListener('change',e=>{
    const el=e.target.closest('[data-id]'); if(!el)return;
    window.__fixtureLog({id:el.dataset.id,kind:'change',value:(el.type==='checkbox'||el.type==='radio')?el.checked:el.value});
  },true);
  // canvas geometry for ground truth (CSS px == logical px at scale 1)
  window.addEventListener('load',()=>{const c=document.querySelector('canvas');
    if(c){const r=c.getBoundingClientRect();window.__fixtureLog({id:"canvas-geometry",kind:"meta",left:r.left,top:r.top,dpr:window.devicePixelRatio,
      tools:window.__TOOLS||[]});}});
})();
