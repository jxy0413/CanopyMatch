(() => {
  const root = new URL('../../', document.currentScript.src);
  const explorer = location.pathname.includes('/dataset/');
  const local = explorer ? '../' : './';
  const prefix = explorer ? '../index.html' : '';
  const paths = {
    arrow:'M5 19 19 5M6 5h13v13', menu:'M3 6h18M3 12h18M3 18h18',
    close:'m6 6 12 12M6 18 18 6', back:'M20 12H4m7 7-7-7 7-7',
    paper:'M6 3h8l5 5v13H5V3h1zm8 0v6h5M9 13h6M9 17h5',
    code:'m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16',
    data:'M4 5.5C4 1 20 1 20 5.5S4 10 4 5.5ZM4 5.5v13c0 4.5 16 4.5 16 0v-13M4 12c0 4.5 16 4.5 16 0',
    cite:'M9 4H7a2 2 0 0 0-2 2v3q0 3-3 3 3 0 3 3v3a2 2 0 0 0 2 2h2M15 4h2a2 2 0 0 1 2 2v3q0 3 3 3-3 0-3 3v3a2 2 0 0 1-2 2h-2',
    pin:'M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0Zm-5 0a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
    school:'m2 9 10-6 10 6zM5 12v6m5-6v6m4-6v6m5-6v6M2 21h20',
    plus:'M4 12h16M12 4v16',minus:'M4 12h16',expand:'M9 3H3v6M3 15v6h6m6-18h6v6m0 6v6h-6',
    fit:'M5 5h14v14H5ZM2 12h3m14 0h3M12 2v3m0 14v3',
    reset:'M5 10a8 8 0 1 1 1 7M4 4v6h6', next:'m9 5 7 7-7 7',prev:'m15 5-7 7 7 7',
    down:'m6 9 6 6 6-6',slider:'m9 7-5 5 5 5m6-10 5 5-5 5',
    download:'M12 3v12m-5-5 5 5 5-5M3 15v5h18v-5',right:'M4 12h16m-6-6 6 6-6 6',
    copy:'M9 8h11v13H9zM5 16H3V3h11v2',check:'m4 12 5 5L20 6',
    layers:'m2 8 10-5 10 5-10 5L2 8Zm0 5 10 5 10-5M2 17l10 5 10-5',
    sort:'m7 20V4L3 8m4-4 4 4m6-4v16l4-4m-4 4-4-4',
    zoom:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5M7 10.5h7M10.5 7v7'
  };
  const icon = (k,d=18)=>`<svg width="${d}" height="${d}" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[k]}"/></svg>`;
  window.cmIcon=icon;
  const links = [['overview','Overview'],['dataset','Dataset'],['method','Method'],['results','Results'],['citation','Citation']];
  const el = document.querySelector('#site-header');
  el.innerHTML=`<div class="wrap cm-row">
   <a class="cm-brand" href="${local}index.html" aria-label="CanopyMatch home"><img src="${local}assets/mark.svg" alt="">CanopyMatch</a>
   <nav class="cm-links" id="cm-links" aria-label="Main navigation">${links.map(([k,t])=>`<a href="${prefix}#${k}" data-key="${k}">${t}</a>`).join('')}</nav>
   <a class="cm-act" href="${explorer?'../index.html':'dataset/index.html'}">${explorer?icon('back')+'Project home':'Explore dataset'+icon('arrow')}</a>
   <button class="cm-navbtn" aria-controls="cm-links" aria-label="Toggle menu" aria-expanded="false">${icon('menu',22)}</button></div>`;
  const btn=el.querySelector('button'), nav=el.querySelector('nav');
  function menu(open){nav.classList.toggle('cm-open',open);btn.setAttribute('aria-expanded',open);btn.innerHTML=icon(open?'close':'menu',22)}
  btn.onclick=()=>menu(!nav.classList.contains('cm-open'));
  document.addEventListener('click',e=>{if(nav.classList.contains('cm-open')&&!e.composedPath().includes(btn))menu(false)});
  document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
  function current(){
    const key=explorer?'dataset':location.hash.slice(1)||'overview';
    nav.querySelectorAll('a').forEach(a=>{if(a.dataset.key===key)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current')});
  }
  current();addEventListener('hashchange',current);
  if(!document.querySelector('link[rel=icon]')){let link=document.createElement('link');link.rel='icon';link.href=new URL('assets/mark.svg',root);document.head.append(link)}
  document.querySelectorAll('[data-cm-icon]').forEach(i=>i.outerHTML=icon(i.dataset.cmIcon,Number(i.dataset.size||18)));
})();
